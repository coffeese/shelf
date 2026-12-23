# DeepSeek-V4.1-Flash-1214 優先度14〜16 採否判断と推奨構成

- 実施日: 2026-12-23
- 基準コミット: `53c43efc`（`feat/deepseek41`）
- 測定記録: [deepseek41-priority14-16.md](../../perf/deepseek41-priority14-16.md)

## 1. 結論・推奨構成

| 用途 | 推奨設定（現行 `shelf-compute`） | 特徴と制約 |
|---|---|---|
| **速度・一貫性重視（Decode/Verify 主体）** | `--gpu-moe-highprec 5 --peer-sync-mode 3` | GPU に CPU と同一の `INT8 Q=85 + FP32 scale` (`v_dot4_i32_iu8`) を適用。128 tok（`pm=0`）`41.90/41.85/33.51`、512 tok（`pm=3`）**`38.29/48.12/29.16 tok/s`**。CPU 一致度 `rel_l2=7.79e-08`、24ピース NLL の `piece_RMS`・`tok_med`・`tok_mean`・`tok_max` 全4指標最小。**制約**: 長文 Prefill（4K/17K）が `141/150 tok/s` へ低下するため、`tokens <= 8u` 限定モード化前は短文・Decode 主体用途に限定する |
| **精度重視（FP32 参照値忠実度）** | `--gpu-moe-highprec 4 --peer-sync-mode 0` | 非量子化 BF16/FP32 グループ化版。逐次 `hp=1` と **ビット完全一致（`max_abs=0`）** かつ 24×480 NLL 全桁一致（`0.689654 / 0.690158`、`B-A=+0.000504`）。`hp=1` 比 `+4.4%〜+18.2%` 高速化。`FP32 ref` に対し `rel_l2=0.00194`（FP8 比 43.3×高精度）。**制約**: 長文 Prefill が `245/250 tok/s` へ低下 |
| **長文 Prefill（4K/17K）重視 / 運用既定** | `--gpu-moe-small-mode 2 --peer-sync-mode 3`（`hp=0`） | 4K/17K Prefill **`899.7 / 780.5 tok/s`** を維持しつつ、128 tok `40.90/40.70/32.83`、通常 Decode `C` でも `pm=3` が従来経路（`peer_pre=0, peer_ev=0, peer_pipe=0`）を維持 |

※ 既定値はすべて `0` のまま維持する。

## 2. 優先度別の採否根拠

### 優先度14（`--gpu-moe-highprec 4`）: 精度重視オプトイン採用

- `hp=1` と同一演算・同一加算順（ルート別一時出力 `tmp_route_out` から `(token, local_expert)` 昇順で加算、`atomicAdd` ゼロ）を実装。
- `highprec_grouped_t_kernel<8>` のみ `ScratchSize=272 B/lane` だったため、最大グループ幅を `4` に制限し全実行カーネル `ScratchSize=0 B/lane` を達成。
- 実モデル 24×480（11,496 tok）で `hp=1` と全桁完全一致しつつ、128 tok 速度が `36.02/34.62/30.35 → 39.52/40.91/31.68 tok/s`（`+9.7% / +18.2% / +4.4%`）へ改善。

### 優先度15（`--gpu-moe-highprec 5`, GPU `Q=85`）: 速度・一貫性重視オプトイン採用

- `gfx1201` で `__builtin_amdgcn_sdot4` は未対応だが、`__builtin_amdgcn_sudot4`（**`v_dot4_i32_iu8`**）がネイティブ対応していることを ISA で確認（1,200 命令生成）。
- 量子化コード・FP32 スケール・`neg_ma12` が CPU と **完全一致（`q_mismatch=0, sc_max_err=0, neg_mismatch=0`）** し、エンドツーエンドでも CPU との誤差が `rel_l2=7.79e-08`（現行 FP8 の `0.1137` 比 **146万倍** 一致）。
- **重要な統計的知見**: 24×480 NLL の平均差 `B - A` は `hp=5` が `+0.004004`、`hp=4` が `+0.000504` だが、符号分布は `hp=4` が `10正 / 14負`（相殺が大きい）であるのに対し、`hp=5` は `16正 / 8負`。**`piece_RMS`（`0.00998` vs `0.01084`）・`tok_med`（`0.00017` vs `0.00021`）・`tok_mean`（`0.07036` vs `0.07454`）・`tok_max`（`2.58` vs `3.70`）の全4指標で `hp=5` が `hp=4` を上回った**。
- 一方、外れ値を含むブロック（`row 3`: `50.0` と `0.25` 混在）では `Q=85` 量子化により `FP32 ref` 誤差が `rel_l2=0.0752`（`hp=4` は `0.00194`）となるため、**FP32 参照値への忠実度は `hp=4` が圧倒的に優位**。

### 優先度16（`--peer-sync-mode 3`）: 安全化オプトイン採用

- `MoePhase::Verify` かつ 2〜8行・複数GPU・`!async_x_d2h` のときのみ `mode 2` 相当へ切替。
- `--profile` カウンタ検証で、1行 Decode `C` と5行短 Prefill の両方で **`peer_pre=0, peer_ev=0, peer_pipe=0`** を直接確認し、通常 Decode `C` の実速度も `28.90/30.05/27.71 → 29.20/29.78/28.12 tok/s` と回帰なし。
- 512 tok 長文での `hp=5 + pm=3` は `38.29 / 48.12 / 29.16 tok/s`（従来 FP8 `sm=2` の `34.39` に対し `cpp +39.9%`）。

## 3. 残課題・次段階の優先事項

1. **`hp=4/5` の `tokens <= 8u` 限定モード（または Prefill `WMMA` 対応）**: 現行 `hp=4/5` は大バッチ Prefill で `WMMA` をバイパスして `3.6〜6.4×` 低速化する。まず `tokens <= 8u` 限定で `hp=5` を適用すれば、**Prefill `899.7 / 780.5 tok/s` を一切落とさずに Decode/Verify の高速化と CPU 完全一致を両立**できる。
2. **`hp=5` の既定化検討**: 上記 `tokens <= 8u` 限定化＋長文 Prefill 回帰確認の完了後、実効速度・精度・一貫性のすべてで現行 FP8 を上回るか再評価し、既定化を判断する。
3. **残余 `B-A` の分析**: `hp=5` で CPU/GPU の量子化差は消えたが、24×480 NLL で `tok_max=2.58`（`piece 10, tok 178`）が残る。40層の `exp_f32_avx2` vs `expf`・`fmaf` 縮約順・Shared Expert の FP8 差が Top-8 境界フリップを引き起こしている可能性がある。
