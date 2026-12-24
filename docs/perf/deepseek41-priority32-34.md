# DeepSeek-V4.1-Flash-1214 優先度32〜34 性能・精度・長コンテキスト測定記録

- 実施日: 2026-12-24
- 比較基準: `64ac5d9b`（`feat/deepseek41`、優先度1〜31を含む）
- 別管理ファイル: ワークスペース直下の `start_deepseek41_server.sh` および `README.md` は `shelf` Git 管理外（配布時は個別反映が必要）。
- 既定値維持: `--preset` 未指定時は従来動作、`--policy-coordination 0`、`--expert-vram-margin-mib 0`、`--expert-cache-policy legacy`、`--spec-policy fixed`。

## 優先度32：起動プリセット（`--preset auto|balanced|long-context`, `--dry-run`）

- 単一情報源: `shelf/src/apps/server/shelf_server.py` の `_DEEPSEEK41_PRESETS` / `detect_hip_devices()` / `apply_deepseek41_preset()`。
- 優先順位: **明示 CLI 引数 > 明示環境変数 > `--preset` / `PRESET` > 従来の既定値**。
- 検証済み動作:
  - `start_deepseek41_server.sh --preset auto --dry-run`: `rocm-smi` で `AMD Radeon AI PRO R9700 31.86 GiB × 3` を自動検出し、`balanced` (3GPU) へ展開。`--preset` / `--dry-run` は子プロセスへ転送しない。
  - `DEVICES=0,1 CPU_THREADS=24 ./start_deepseek41_server.sh --preset balanced --dry-run`: `overrides: {"--cpu-threads": "explicit(24)"}`、`--hip-graph-ext 1`、`--expert-cache-policy cost`、`--spec-policy fixed`、`--expert-vram-margin-mib 256`、`--no-ngram`。
  - `test_server_deepseek41.py`: **13/13 OK**（`--flag=value`、`--gpu-experts` 明示時の暗黙 margin 抑制、`--no-hip-graph` 整合、モック異種GPU・1GPU・検出失敗拒否、他モデル拒否を網羅）。
  - 実 HTTP 確認（`./start_deepseek41_server.sh --preset balanced --device 0,1,2 --port 18099`）:
    - 非ストリーミング `POST /v1/chat/completions`: `200`, `"OK"`
    - ストリーミング（`max_tokens=64`, thinking 有効）: `200`（`delta.content` 到達前に budget 消費のため `chunks=0`）
    - 続行ストリーミング再要求: `200`, `chunks=1`, `"RETRY_OK"`

| 項目 | `balanced` 2GPU | `balanced` 3GPU | `long-context` 2GPU | `long-context` 3GPU |
|---|---|---|---|---|
| `--max-seq-len` | `131072` | `131072` | **`262144` (256K)** | **`524288` (512K)** |
| CPU・L3・THP | `28 / l3 / 1` | `28 / l3 / 1` | `28 / l3 / 1` | `28 / l3 / 1` |
| `--hip-graph-ext` | `1` | `0` | `1` | `0` |
| `--dspark-gpu-experts` | `64` | `64` | `64` | `64` |
| `--expert-vram-margin-mib` | `256` | `0` | `256` | `256` |
| `--expert-cache-policy` | `cost` | `auto` | `cost` | `auto` |
| `--spec-policy` | `fixed` + `--no-ngram` | `auto` + `--ngram` | `fixed` + `--no-ngram` | `auto` + `--ngram` |
| `--policy-coordination` | `0` | `0` | `0` | `0` |

## 優先度33：Expert 配置と投機方式の協調制御（`--policy-coordination 0|1`）

7要求連続列（`ja_1 → cpp_1 → rep_4k → eval_4k → rep_4k_2 → en_1 → ja_2`、`N=64`, 2GPU `M=256`/3GPU `M=0`, 同一 N-gram 許可条件、単発試行=暫定結果）。

| 構成・条件 | Expert / 投機 / 協調 | 総時間 (ms) | H2D (GiB) | 未使用退避 | 配置/投機切替 | `coord_resets` |
|---|---|---:|---:|---:|---|---:|
| 2GPU `base` | `legacy / fixed / 0` | 128,560.0 | 78.92 | 486 | `0 / 0` | 0 |
| 2GPU `cache_only` | `auto / fixed / 0` | 90,086.2 | 73.84 | 628 | `1 / 0` | 0 |
| 2GPU `spec_only` | `legacy / auto / 0` | 104,944.4 | 77.20 | 544 | `0 / 13` | 0 |
| 2GPU `indep` | `auto / auto / 0` | 95,579.9 | 75.08 | 710 | `1 / 13` | 0 |
| **2GPU `coord`** | `auto / auto / 1` | **82,032.8 (-36.2% / -14.2%)** | **72.70** | 632 | `1 / 13` | **1** |
| 3GPU `base` | `legacy / fixed / 0` | 46,568.8 | 90.44 | 542 | `0 / 0` | 0 |
| 3GPU `cache_only` | `auto / fixed / 0` | 44,819.1 | 83.47 | 659 | `1 / 0` | 0 |
| 3GPU `spec_only` | `legacy / auto / 0` | 44,148.5 | 90.00 | 613 | `0 / 14` | 0 |
| 3GPU `indep` | `auto / auto / 0` | 45,799.8 | 82.70 | 619 | `1 / 13` | 0 |
| **3GPU `coord`** | `auto / auto / 1` | **43,679.6 (-6.2% / -4.6%)** | **82.22** | 671 | `1 / 12` | **1** |

- 3GPU `en_1`: `indep 4,693.5 ms (30.72 t/s)` → `coord 4,032.7 ms (36.24 t/s)`。
- 3GPU `eval_4k`: `indep 11,062.1 ms (25.44 t/s)` → `coord 10,015.2 ms (34.15 t/s)`。
- `coord_resets=1` は `rep_4k` での `legacy → cost` 切替時に発動し、古い時間推定を割り引きリセット。`--policy-coordination` は単発試行のため既定 `0` を維持し、プリセットへは自動採用しない。

## 優先度34：256K・512K・1M コンテキスト実測と Needle 検索検証

### 34A VRAM 容量解析と実測（`v41` KV, `chunk=2048`, `N=64`）

| 上限 | KV 合計 (MiB) | `idx_sb` / `score` | `cand` (MiB) | 128K 比増分 | 3GPU GPU0 常駐 (空き) | 2GPU GPU0 常駐 (空き, `M=256`) |
|---|---:|---|---:|---:|---|---|
| `131,072` (128K) | 208.8 | `64 / 32 MiB` | 4.0 | 0 MiB | 1275 exp (`0.08 GiB`) | 1260 exp (`0.35 GiB`) |
| `262,144` (256K) | 415.1 | `32 / 32 MiB` | 8.0 | +206.3 MiB | 1268 exp (`0.09 GiB`) | 1254 exp (`0.34 GiB`) |
| `524,288` (512K) | 827.6 | `16 / 32 MiB` | 16.0 | +618.8 MiB | 1255 exp (`0.10 GiB`) | 1241 exp (`0.34 GiB`) |
| `1,048,576` (1M) | 1,652.6 | `8 / 32 MiB` | 32.0 | +1,443.8 MiB | 1230 exp (`0.08 GiB`) | 1215 exp (`0.35 GiB`) |

※34A 監査メモ: `ops.hip` の `launch_index_score` は `tokens >= 16` で WMMA+共有K 経路を使うため、`batch` が `9..15` になる中間長では通常カーネルに落ちる余地がある（`1M` 時 `batch=8` は `opt_small` 経由で WMMA 動作）。

### 34B 実入力・境界・Needle 検索精度（実コーパス 197ファイル、`1,073,482` tok、類似誤答4件混在）

| 構成・上限 | 入力 (tok) | SHA-256 (16) | Needle 位置 | `ttft_ms` | `total_ms` | 生成 | 検索結果 |
|---|---:|---|---|---:|---:|---|---|
| 3GPU `262144` | `262144+1` | — | 境界試験 | — | — | — | **`context_length_exceeded` 拒否** |
| 3GPU `262144` | 261,632 | `f9d6a6d015835be6` | `p0` (1%) | 409,085.7 | 410,020.2 | 24 tok (0.93s) | **`305746-OS` 正答** |
| 3GPU `262144` | 261,632 | `0e7356b2e3dad6e3` | `p50` (50%) | 396,831.3 | 398,005.9 | 24 tok (1.17s) | **`305746-OS` 正答** |
| 3GPU `262144` | 261,632 | `e7783ab9e5263c77` | `p100` (99%) | 379,227.7 | 380,286.6 | 24 tok (1.06s) | **`305746-OS` 正答** |
| 2GPU `262144` | 261,632 | `0e7356b2e3dad6e3` | `p50` (50%) | 472,872.6 | 474,055.2 | 24 tok (1.18s) | **`305746-OS` 正答** |
| 3GPU **`524288`** | **523,776** | `6a876ec5e628443a` | `p50` (50%) | **854,352.2** | **855,336.2** | 24 tok (0.98s) | **`305746-OS` 正答** |
| 3GPU `1048576` | 130,560 | `db07b20a519a91a8` | `p50` (対照) | 195,683.0 | 196,653.1 | 24 tok (0.97s) | **`305746-OS` 正答** |
| 3GPU/2GPU `1048576` | 4,096 | `1e0952e70f3c9cfe` | 短文対照 | 6,711.7 / 8,631.2 | 7,935.3 / 9,946.9 | 24 tok | 完走（`n1m_p50` 全長入力は未測定） |

## 検証結果と未検証項目

- `ctest -R '^test_deepseek41$'`: **PASS (`2.73 s`)**（`p33` Graph除外・推定リセット検証を含む）
- `test_server_deepseek41.py`: **13/13 OK**
- コメントゼロ検査: **`ZERO_COMMENTS_OK`**
- 未検証項目: 全長 `1,048,064` トークン入力＋生成、2GPU での `512K` 全長入力、`256K` の `p25`/`p75` 位置、5回反復中央値。
