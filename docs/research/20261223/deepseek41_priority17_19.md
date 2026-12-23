# DeepSeek-V4.1-Flash-1214 優先度17〜19 採否判断と調査記録

- 実施日: 2026-12-23
- 比較基準: `3b1277466d3943e65c43a06a37168a8f8f84ceb5`（`feat/deepseek41`）
- 実測詳細: [deepseek41-priority17-19.md](../../perf/deepseek41-priority17-19.md)

## 引き渡し総合表

| 条件 | 4K / 17K Prefill tok/s | ja / cpp / en 確定 tok/s (128 / 512) | C tok/s (`ja/cpp/en`) | A/B NLL・`piece_RMS` | 固定列の差 (`p=10`) | VRAM・常駐数 | 判定 |
|---|---|---|---|---|---|---|---|
| 変更前 FP8 (`3b127746`) | `888.6 / 782.7` (r2) | `38.49 / 40.85 / 32.47` / — | — | `0.690916 / 0.692548`・`0.00919` | `decode m0`: `0.972005` | `31.78/31.63/31.64 GiB` (`1275/1779/1599+192`) | 基準 |
| 17 生成のみ `hp=4` (`d=4,v=4`) | `950.9 / 811.0` (r2) | `34.51 / 34.49 / 30.65` / `37.76 / 37.30 / 29.28` | `27.57 / 26.94 / 26.61` | (Prefill は FP8) | `decode m4 vs m0`: `0.14404 / 1.63829` | 同上（追加 0 B） | オプトイン（低速） |
| **17 生成のみ `hp=5` (`d=5,v=5`)** | **`953.2 / 816.3` (r2)** | **`38.68 / 42.22 / 31.74`** / `38.33 / 37.61 / 28.56` | `27.74 / 28.49 / 27.06` | (Prefill は FP8) | `decode m5 vs m0`: `0.15214 / 1.66226` | 同上（追加 0 B） | **実運用推奨オプトイン** |
| 18 全体 Q85 旧 (`q=0`) | `164.1 / 164.6` | — | — | `0.687724 / 0.691728`・`0.00998` | `A vs B`: `0.165687 / 2.57993` | 同上（追加 0 B） | 基準（fb=240） |
| 18 全体 Q85 タイル (`q=1`) | `574.3 / 633.9` | — | — | `q1 vs q0 = 0.000000` | 完全一致 | 同上（追加 0 B） | **研究用採用（compute限定）** |
| **18 全体 Q85 WMMA (`q=2`)** | **`929.5 / 824.3` (r2)** | — | — | `0.693821 / 0.691375`・`0.01151` | `q2 vs q0`: `0.1487 / 1.8585` | 同上（追加 0 B） | **研究用採用（compute限定）** |
| 19 修正候補（`std::exp` 置換） | 未測定（不採用） | 未測定（不採用） | 未測定 | 未測定 | `q0_ex A vs B`: `0.1677 / 1.9044` | — | **不採用** |
| **採用候補の組み合わせ** | **`953.2 / 816.3` (r2)** | **`38.68 / 42.22 / 31.74`** / `38.33 / 37.61 / 28.56` | `27.74 / 28.49 / 27.06` | `prefix_nll=2.646363` 完全一致 | `verify m5`: `0.979349` | 同上（追加 0 B） | **`d=5,v=5,pm=3` 推奨** |

## 各優先度の採否判断と理由

### 優先度17：フェーズ別 MoE 選択（**採用・既定値維持**）

- `run_layer_moe_body` で `MoePhase` ごとに `eff_moe_mode` を一度決定し、GPU0 と全 peer に同一値を渡す実装を完了。Prefill は `highprec=0` 時に常に FP8 自動選択を維持し、`decode` / `verify` のみ `0|4|5` を上書き可能にした。
- `--profile` の `phase_moe:` で全3GPU とも `pf(hp4=0, hp5=0, fb=0)` かつ対象 Decode/Verify で意図通りの経路・フォールバック 0 を確認。
- 4K/4097/17K Prefill は FP8 比で回帰ゼロ（`pf_d5_v5` r2: `953.2 / 924.5 / 816.3 tok/s`）。128 tok 生成でも `(5,5)` が `ja=38.68, cpp=42.22, en=31.74 tok/s` と FP8 `(0,0)` と同等以上、`peer` 待ち時間も `95.7 ms`（`(4,4)` は `135.6 ms`、`(5,4)` は `176.9 ms`）。
- 2GPU (`--device 0,1`)、温度 `0.7`、Prefix 復元 (`cached=4096, prefill=44.8 ms`)、実 `shelf-server` の HTTP 起動・キャンセル後の再要求をすべて確認済み。
- **既定値**: 依頼方針に従い `--gpu-moe-decode` / `--gpu-moe-verify` の既定は未指定（`highprec` 継承 = `0`）のまま維持。

### 優先度18：大バッチ Q85 タイル化・INT8 WMMA（**研究スイッチとして採用**）

- 旧 `hp=5` の Prefill 低速（`164.1 / 164.6 tok/s`）の主因は、`launch_gpu_moe_routes` で `gate_bytes` (`8.4 MB`) が `x_total` (`18.3 MB`) を下回り `max_batch_routes == 0` となって逐次 `hp=1` へ全量フォールバック（`fb=240`）していた点であった。
- 追加 VRAM 0 B で既存 `x_fp8` / `mid_fp8` / `mid_bf16` を再利用するバッファ拡張版（`q85_prefill=1`）は、`q=0` と**ビット完全一致（`0.000000`）**のまま `574.3 / 633.9 tok/s`（**3.5〜3.9倍高速化**）を達成。
- `gfx1201` ネイティブ `v_wmma_i32_16x16x16_iu8`（`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`）による `q85_prefill=2` は、レジスタスピル 0・追加 VRAM 0 B・`L00 t=178` の `moe rel=1.52e-07` で **`765.0 tok/s`（`--profile`, FP8 `761.9 tok/s` と同等）・`p4k r2 = 929.5`・`p17k r2 = 824.3 tok/s`**（旧 `hp=5` 比 **5.0〜5.7倍**）を達成。
- 一方、全 24×480 NLL では `hp5_q2` も `hp4` / `hp5_q0` と同等の配置間ノイズ床（`piece_RMS=0.01151`, `tok_med=0.000180`）に収束する。`shelf_server.py` には公開せず `shelf-compute` 限定の実験スイッチ（既定 `0`）とし、実運用は優先度17の FP8 Prefill + `(decode=5, verify=5)` を推奨する。

### 優先度19：配置 A/B の残存誤差追跡（**原因特定・コード変更なし**）

- `p=10` の反復再現性は `A1 vs A2 = 0.000000`, `B1 vs B2 = 0.000000` で完全決定的。
- 層別トレースの結果、**`L00` では** `q0_A vs q0_B`（`set_flips=0, ord=0, max_dm=8.89e-07`）、`q0_A vs q2_A`（`t=178 moe rel=1.52e-07, hout=0`）とも FP32 丸め精度で一致し、実装バグは認められなかった。
- しかし、`L00` の先行トークンにおける `~1e-7`〜`1e-6` の丸め差が `L01` 以降の Attention と本体 **top-6 Router**（`min_mar` 〜 `5.5e-05`）で境界反転を引き起こし、`L02`（`set_flips=17`）→ `L03`（`set_flips=39`）→ `L24`（`set_flips=102`, `t=178` 反転）を経て `L39 hout rel ≈ 0.10` に飽和する。
- 単一要因介入として CPU の `exp_f32_avx2` を `std::exp` に置換しても、`q0_A vs q0_A_ex` (`mean_abs=0.164, max_abs=2.059`)、`q0_ex A vs B` (`mean_abs=0.168, max_abs=1.904`) と同規模に飽和した。`hp4_A vs hp4_B`、`q0_A vs q2_A` も含め全比較で `piece_RMS ≈ 0.009〜0.014`・`tok_med ≈ 0.00017〜0.00021`・`tok_mean ≈ 0.070〜0.078` に揃い、`B-A` の符号は `q0 (+0.004004)` と `q2 (-0.002446)` で反転する（`SE ≈ 0.010 / sqrt(24) ≈ 0.0020`）。
- 以上から、`exp_f32_avx2` の置換等の小手先修正は採用せず、一時トレース用フックを除去したクリーンな状態を最終版とした。

## 起動例

### 実運用向け（`shelf-server` / `start_deepseek41_server.sh` 公開引数のみ）

```bash
./start_deepseek41_server.sh \
  --dspark-gpu-experts 64 \
  --gpu-argmax 1 \
  --engram-scale-cache ram \
  --dspark-expert-profile shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json \
  --gpu-moe-small-mode 2 \
  --peer-sync-mode 3 \
  --gpu-moe-decode 5 \
  --gpu-moe-verify 5
```

- 速度と Prefill 性能（FP8 維持）および Q85 の数値一貫性を両立。
- 厳密な BF16/FP32 演算を優先したい場合のみ `--gpu-moe-decode 4 --gpu-moe-verify 4` を指定（Decode/Verify は若干低速化）。

### 研究用（`shelf-compute` 限定の実験設定）

```bash
shelf/build/shelf-compute deepseek41 generate \
  --model-dir DeepSeek-V4.1-Flash-1214 \
  --engram-token-map engram_token_map.bin \
  --expert-profile shelf/tools/deepseek41/deepseek41-1214-expert-profile.json \
  --device 0,1,2 --cpu-threads 32 --max-seq-len 131072 \
  --kv-cache-dtype v41 --prefill-chunk 2048 --prefix-cache 0 --lm-head-int8 1 \
  --gpu-moe-highprec 5 --gpu-moe-q85-prefill 2 \
  --input-ids-file <IDS> --max-new-tokens 128
```

- `--gpu-moe-q85-prefill 1`: 旧 `hp=5` とビット完全一致のバッファ拡張タイル版。
- `--gpu-moe-q85-prefill 2`: `gfx1201` INT8 WMMA 版（FP8 同等の Prefill 速度）。

## 制約・未検証事項

- `q85_prefill=2` の `128/512 tok` 生成・`2GPU`・`shelf-server` 経由動作は未検証（研究用スイッチのため）。
- 優先度17の混合モード `(4,5)` / `(5,4)` の 512 tok 固定長および固定列品質検証は未実施（128 tok と `--profile` を実施済み）。
- `p17k` の1回目はディスク/昇格状態の影響で `pf_d0_v0` 等にばらつき（`536.2〜769.2 tok/s`）が出たため、2回目値（`811.0〜824.3 tok/s`）と各回値を併記して比較した。
- Router 候補削減や重み変更、および浮動小数点完全決定論化（全デバイス合算順固定・Attention 完全決定論化）は対象外。
