# DeepSeek-V4.1-Flash-1214 優先度5〜7 実装・採否記録

- 日付: 2026-12-23
- ブランチ / ベース HEAD: `feat/deepseek41` / `3b57435e`
- 対象: R9700 32 GiB × 3、EPYC 7532、128K `v41` KV 環境
- 数値正本: [../../perf/deepseek41-priority5-7.md](../../perf/deepseek41-priority5-7.md)

## 実験一覧と採否判断

### EXP-P5: DSpark 常駐数スイープと処理時間分解

- 実装:
  - `Checkpoint::device_dspark_expert_count` を追加し、ロード時に各 GPU の本体・DSpark 常駐数と `hipMemGetInfo` 使用/空き VRAM を表示。
  - `GenerationStats` / `Executor` に `dspark_proposed`, `dspark_accepted`, `dspark_conf_stops`, `dspark_gpu_routes`, `dspark_cpu_routes`, `verify_rows`, `committed_tokens`, `logits_d2h_bytes`, `logits_d2h_syncs`, `prof_verify_ms`, `prof_commit_ms` を追加（通常経路に同期を追加しない）。
- 結論: **ACCEPT（診断機能） / 既定値維持（`DSPARK_GPU_EXPERTS=0`）**
- 根拠:
  - 優先度6の固定値には 3言語幾何平均最良（`1.378x`）かつ `17K Prefill` 代償が `-2.4%` に収まる **`N=96`** を選定。
  - `N=128` は DSpark CPU fallback 0% を達成するが、`17K Prefill` 代償が `-3.2%` と大きく、後段の `recol_a05` 下では本体常駐枠削減の代償が上回った。
  - 測定の過程で、`gen_ja` の `conf_stops=56/57`、`logits_d2h_bytes=163〜183 MB/128tok`、`syncs=187〜234` がボトルネック候補として定量化された。

### EXP-P6A / P6B: Greedy の GPU Argmax とデバイス側直前 ID gather

- 実装:
  - `ops.h` / `ops.hip` に `launch_argmax_rows_f32`（有限値のみ、同値最小 ID、全非有限時 ID 0、`float4` 高速パス＋非アライン/端数フォールバック）と `launch_gather_bf16_row_from_ptr` を追加。
  - `ExecutorOptions::gpu_argmax_mode`（CLI `--gpu-argmax 0|1|2`、既定 `0`）を実装。
    - `0`: 旧 CPU `argmax_f32` 経路（全行 Logits D2H）
    - `1`: 6A 検証 GPU Argmax + 6B 行ごと同期 GPU Argmax
    - `2`: 6A 検証 GPU Argmax + 6B デバイス上直前 ID gather 一括同期 GPU Argmax
  - 単体テスト `test_gpu_argmax_and_gather_from_ptr` を追加（`±Inf`, `NaN`, `sNaN`, `±0.0`, 負値のみ, 語彙末尾, 端数, 非アライン, `gather_from_ptr`）。
- 結論: **ACCEPT（オプトイン `--gpu-argmax 1`） / 既定化は保留（既定 `0` 維持）**
- 根拠:
  - `--stream-prefill 0 --no-dynamic-cache` 下で 3言語 × 128 tok が `m0 == m0b == m1 == m2` で完全一致。
  - `--stream-prefill 1` の初回比較で見えた `gen_ja` の差分は、GPU Argmax 呼び出し前の **tok 0** での分岐（`26399` vs `27216`）であり、適応割当揺らぎに起因することを確認した。
  - `edge_conf99` で `m0 == m1` は一致、`m0 == m2` は `stream_prefill` 揺らぎで 27 トークン目が分岐した。
  - `mode 1` は `draft_ms` が全3言語で `-5.4〜-5.7%` 短縮し、`logits_d2h_bytes` も `-98〜-99.4%` 削減。
  - 一方 `mode 2` は同期回数を半減させたものの、早期打ち切りがほぼ全ラウンドで発生するため（`ja: 52/55`, `cpp: 34/42`, `en: 60/61`）、余分に実行した `markov_head` matvec と `argmax` のコストが上回り `draft_ms` が `mode 1` より悪化した。
  - 全体の確定 tok/s は `verify_ms` 側のばらつきと重なるため、`gpu_argmax_mode=0` を既定のまま維持する。

### EXP-P7A: 本体 Expert 集計の `MoePhase` 明示化

- 実装:
  - `run_layer_moe_body` の `pos_ == 0u` 判定を廃止し、`MoePhase::{Prefill, Decode, Verify}` を呼び出し元（`forward`, `eval_logprobs`, `generate` の Prefill/Decode/Verify 各経路、HIP Graph 経路含む）から明示的に渡すよう修正。
  - `shelf-expert-stats/1` 形式を維持し、`decode` には `Decode + Verify`（棄却行含む）を合算した上で、`decode_only` / `verify` の内訳キーを追加。
- 結論: **ACCEPT（バグ修正のため常に有効）**
- 根拠:
  - 4097 tok（チャンク 2048）で `prefill=4097, decode=0`、全40層 `24,582 = 4097 × 6`。
  - Prefix 復元（1024 tok 復元後の 4096 tok 入力）で再計上なし、`prefill=4096, decode=0`、全40層 `24,576 = 4096 × 6`。
  - 再収集データでも `decode == decode_only + verify` および全層ルート総数が完全一致。

### EXP-P7B: Decode 重み α による 3GPU 配置比較

- 実装:
  - `load_expert_priors` に `decode_weight`（CLI `--expert-profile-alpha F`、既定 `-1.0` で既存生カウント合算互換）を追加。片方空なら他方のみ、両方空なら一様分布、負値・非有限・範囲外は `invalid_argument` で拒否。
  - `--profile` 時に GPU 別ルート数 (`gpu0/gpu1/gpu2/cpu`) を出力。
  - 単体テスト `test_expert_profile_alpha_and_validation` を追加。
- 結論: **ACCEPT（オプトイン `--expert-profile-alpha`） / 既定プロファイル維持・追加の負荷予測割当は REJECT（不要）**
- 根拠:
  - 収集用と完全分離した評価入力上で、`recol_a05`（α=0.5）が `default_prof` 比で `eval_long_4069` **`+8.3%`**（654.3 → 708.7 tok/s）、生成も3言語すべて改善（`ja +8.5%`, `cpp +20.7%`, `en +2.6%`）。`recol_a05 × N=0` では `4K=935.1 / 17K=835.3 tok/s` を記録。
  - ただし公式 24×480 NLL が `0.689163`（既定）から `0.691037`（`recol_a05`, `N=96`, `argmax=1`）へ **`+0.001874`** 変化した。`eval_logprobs` 経路は GPU Argmax を通らないため、GPU/CPU 配置差による FP8-WMMA と AVX2 MXFP4 の数値差が原因と判断できるが、規約に従い既定プロファイルの差し替えは保留する。
  - GPU 別ルート比率が容量比率（`28.0% : 39.0% : 33.0%`）に対し ±2pt 以内で既に均衡しているため、選択済み Expert 集合に対する追加の負荷予測割当アルゴリズムは実装せず複雑化を避けた。

## 変更ファイル（既存プロファイル・起動スクリプト・モデル重みは無変更）

- `include/shelf/models/deepseek41/checkpoint.h`
- `include/shelf/models/deepseek41/executor.h`
- `include/shelf/models/deepseek41/ops.h`
- `src/apps/compute/deepseek41_compute.cpp`
- `src/shelf/models/deepseek41/checkpoint.cpp`
- `src/shelf/models/deepseek41/executor.cpp`
- `src/shelf/models/deepseek41/ops.hip`
- `tests/unit/test_deepseek41.cpp`
