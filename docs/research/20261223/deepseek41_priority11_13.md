# DeepSeek-V4.1-Flash-1214 優先度11〜13 採否判断と研究記録

- 実施日: 2026-12-23
- 基準コミット: `4a054877`（`feat/deepseek41`）
- 測定記録: [deepseek41-priority11-13.md](../../perf/deepseek41-priority11-13.md)

## 1. 採否サマリ

| 優先度 | 施策 / フラグ | 判定 | 既定値 | 主な根拠 |
|---|---|---|---|---|
| 11B | `--gpu-moe-small-mode 1` | オプトイン | `0` | `mxfp4_gate_up_swiglu_quant_grouped_kernel` の `528 B/lane` スクラッチスピルを `0 B/lane` に解消。`peer` 待ち `234.0 → 168.2 ms` |
| 11B | `--gpu-moe-small-mode 2` | **オプトイン推奨** | `0` | `tok_cnt` バケット化（`1/2/3..4/5..8`）により `w2` 単価 `54.3 → 50.6 ms/r`、`ja` `38.01 → 42.25 tok/s`、`--no-dynamic-cache` で `base` と 128/128 完全一致 |
| 12 | `--verify-async-d2h 1` | **不採用** | `0` | 小バッチ（2〜8 tok）では `d2h_stream_` イベント費用が上回り、`router` 待ち `75.7 → 84.9 ms`、`en` `31.41 → 30.60 tok/s` |
| 12 | `--peer-sync-mode 1` | 保留 | `0` | `done_ev` + pipeline merge 単独では `B` での効果はばらつき内（`cpp` 中央値低下） |
| 12 | `--peer-sync-mode 2` | **条件付きオプトイン** | `0` | 投機生成 `B` では `sm=2` と併用して `ja=40.77 / cpp=45.67 / en=31.34`、`--no-dynamic-cache` で 128/128 完全一致。一方、通常 Decode `C`（`--profile` なし）では `28.29/29.81/26.99 → 27.95/24.55*/26.17` と微減速するため既定化見送り |
| 13B | `--gpu-moe-highprec 1` | **実験用オプトイン** | `0` | `x`（BF16）と `mid`（FP32）の両方の FP8 E4M3 量子化を除去し、配置差 `B - A` を **`+0.001632 → +0.000504`（-69.1%）**、絶対 NLL も `A: 0.690916 → 0.689654`、`B: 0.692548 → 0.690158` と両構成改善。1ルート逐次試作で `33.40 tok/s`（`-12.1%`） |

## 2. 優先度11（Verify 小バッチ）の知見

- `Verify` の実行幅は `w2 / w3 / w4` が支配的であり、GPU MoE は `grouped` が `5,562〜6,322` 回に対し `wmma` は `118〜325` 回。グループ内トークン数は `1 tok`（約60%）と `2 tok`（約25%）に極端に偏っている。
- 旧 `mxfp4_gate_up_swiglu_quant_grouped_kernel` は `a0_m[8], a1_m[8], sa_m[8], g[8][4], u[8][4]` を動的添字 `m` で参照していたため、AMD LLVM バックエンドがレジスタ割当を諦めて **`ScratchSize = 528 B/lane` のローカルメモリスピル**を発生させていた。
- `MaxT ∈ {1,2,4,8}` テンプレート特殊化＋`#pragma unroll` により、全特殊化で `ScratchSize = 0 B/lane` を達成し、主力の `MaxT=1`（66 VGPRs）と `MaxT=2`（87 VGPRs）では Occupancy `16 waves/SIMD` を維持した。

## 3. 優先度12（同期・転送）の知見と制約

- `--profile` 計測時は各層末尾の `hipStreamSynchronize(stream0_)` が存在するため、`c_ja_pm2` で `peer` 待ちが `454.4 → 357.5 ms`（`-21.3%`）減ったように見えた。
- しかし、`--profile` なしの実速度（`reg_C_pm0` vs `reg_C_pm2`）では `tokens=1` の通常 Decode において、`peer_prelaunched` に伴う `hipSetDevice` ループ 2 周と空 peer 時の同期・イベント管理コストが勝ち、わずかに減速した。
- **教訓**: 同期最適化は必ず `--profile` なしの実速度で評価し、通常 Decode（`C`）と投機 Verify（`B`）を分けて採否判断する。
- **バッファ寿命安全性**: `peer_sync_mode=2` では `router_done_ev_` 待ち完了後に `h_moe_in_bf16_` が確定した状態で `ps.x_bf16` H2D を先出しし、万一 `dev_routes_[d]` と `dev_has_stream[d]` がともに空の場合は `hipStreamSynchronize(ps.stream)` で `h_moe_in_bf16_` 再利用前に完了保証する。加算順は `cpu + peer1 + peer2` の固定順を維持している。

## 4. 優先度13（CPU/GPU 数値差）の結論

- **原因の切り分け**: `--stream-prefill 0 --no-dynamic-cache` 下で繰り返し差・`gpu-argmax`・`engram-scale-cache=ram`・DSpark 配置順はすべて **`0.000000`**。`+0.001632`（`0.690916 → 0.692548`）は **GPU2 の 192 個の本体 Expert が GPU から CPU へ移動した際の演算方式差**である。
- **段階別誤差**:
  - `s2`（E8M0 スケール解釈）と `s4`（SwiGLU+clamp+BF16丸め）は CPU/GPU 間で一致。
  - **CPU**: `INT8 Q=85 + FP32 block-32 scale`
  - **GPU**: `FP8 E4M3 (仮数3bit) + E8M0 2^k ceil scale`
  - `s1`（入力 `x`）で GPU の `rel_l2` が CPU の **2.1×**、`s5`（中間 `mid`）では **19.7×**（`0.00249` vs `0.04897`）、`s6`（Down）で **19.4×**。
- **実モデル検証**:
  - `s1` のみ除去（`hp=2`）や `s5` のみ除去（`hp=3`）では 24 ピース全体の配置差・RMS 差は十分に縮小しなかった。
  - **両方除去した `hp=1` でのみ**、`B - A` が `+0.001632 → +0.000504`（**-69.1%**）に縮小し、かつ `A`（`-0.001262`）と `B`（`-0.002390`）の**双方で絶対 NLL が改善**した。
  - CPU 側の精度を FP8 E4M3 に落とす方向ではなく、GPU 側の高精度化が妥当であることが実証された。

## 5. 次段階の最適化候補

1. **`gpu_moe_highprec=1` の高速化**: 1ルート逐次試作ですでに `33.40 tok/s`（`-12.1%`）が出ているため、BF16/FP32 を維持したまま `grouped` / `WMMA` 化すれば、速度低下を最小化しつつ NLL と配置間一貫性の両方を改善できる見込みが高い。
2. **GPU/CPU 間の `INT8 Q=85 + FP32 scale` 統一の検討**: `sdot4` 等の整数ドット積で `hp=1` 相当の低誤差を高速に実現できる可能性がある。
3. **`peer_sync_mode=2` の Verify 限定化**: 通常 Decode `C` での減速を避けるため、`tokens >= 2u` の Verify 経路のみ `peer_prelaunched` を適用する案を再評価する価値がある。
4. **EOS 早期終了時のベンチマーク安定化**: `gen_cpp.ids` は `B` の一部実行で 1 トークン（EOS）終了を起こすため、将来評価では固定長強制または別プロンプトの併用が望ましい。
