# DeepSeek-V4.1-Flash-1214 優先度26〜28 性能・精度測定記録（2GPU / 3GPU, 非反復長文）

- 実施日: 2026-12-24
- 比較基準: `e6aa46b87299ad2243edc27863854c3955167c6e`（`feat/deepseek41`、優先度1〜25を含む）
- ホスト・GPU実機構成（28A 診断結果）:
  - CPU: AMD EPYC 7532 32-Core Processor（1 Socket / **単一 NUMA ノード `node 0`** / 32物理コア `0..31` / 64論理 `0..63` / **16 L3 CCX × 16 MiB = 256 MiB**、2コア・4論理スレッド/CCX）
  - 許可マスク: `Cpus_allowed_list: 0-63`, `Mems_allowed_list: 0`
  - メモリ / THP: `MemTotal: 259,304,260 kB`, `MemAvailable: 253,008,492 kB`, `THP enabled: always [madvise] never`, `defrag: [madvise]`
  - GPU: Radeon AI PRO R9700 32 GiB (`gfx1201`) × 3（`GPU[0]=0000:03:00.0`, `GPU[1]=0000:83:00.0`, `GPU[2]=0000:C7:00.0`, いずれも `numa_node=-1`）
  - 2GPU 常駐（`N=64` 収容可）: `gpu0=30.38GiB(1275exp,free=0.08GiB)`, `gpu1=31.15GiB(1587exp+192dspark,free=0.23GiB)`（`--no-dspark`: `1313 / 1779`）
  - 3GPU 常駐（`N=64`）: `gpu0=30.38GiB(1275exp,free=0.08GiB)`, `gpu1=31.15GiB(1779exp,free=0.23GiB)`, `gpu2=31.36GiB(1599exp+192dspark,free=0.22GiB)`（`--no-dspark`: `1313 / 1779 / 1791`）
- 共通フラグ: `--max-seq-len 131072 --kv-cache-dtype v41 --prefill-chunk 2048 --prefix-cache 0 --lm-head-int8 1 --stream-prefill 1 --gpu-argmax 1 --engram-scale-cache ram --gpu-moe-small-mode 2 --peer-sync-mode 3 --gpu-moe-decode 5 --gpu-moe-verify 5 --sparse-opt 1 --sampling-opt 1 --index-small-opt 1 --attn-kv-share 1 --expert-cache-policy legacy --dspark-gpu-experts 64 --dspark-expert-profile shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json`
- 既定値維持: `--hip-graph-ext 0`、`--cpu-moe-pin seq`、`--cpu-moe-thp 0`（`shelf-compute`・`shelf_server.py` 双方に公開・値域検証・転送・他モデル拒否を実装済み）

## 優先度26：非反復の実用ワークロードと律速分析

### 入力セット（ローカル `shelf` ソース・文書、`vendor`/`build`/機密語を除外、重複ゼロ）

- 調整用（`tune`、奇数インデックス 907ファイル）と最終評価用（`eval`、偶数インデックス 907ファイル）でファイル重複ゼロ。
- トークナイザー: `DeepSeek-V4.1-Flash-1214`（`transformers.AutoTokenizer`）

| 入力 | トークン数 | ファイル数 | `dup_16gram` | `dup_32gram` | SHA-256 (16) |
|---|---:|---:|---:|---:|---|
| `tune_4k` | 4,096 | 1 | `0.0149` | `0.0000` | `be0041d9878765ea` |
| `tune_64k` | 65,536 | 21 | `0.0607` | `0.0216` | `e4c1e2e917d09aa0` |
| `eval_4k` | 4,096 | 2 | `0.0064` | `0.0000` | `1e0952e70f3c9cfe` |
| `eval_32k` | 32,768 | 4 | `0.0060` | `0.0001` | `5df09903cec362f2` |
| `eval_64k` | 65,536 | 55 | `0.1009` | `0.0343` | `2951af6b39e3d5f4` |
| `eval_130560` | 130,560 | 101 | `0.1217` | `0.0496` | `ec4c3f260f75e416` |

※各入力は先頭・中央・末尾ファイルへの言及を求める日本語質問を末尾に付与。巨大 ID 列は git に含めず、`scratch/build_p26_inputs.py` と `scratch/inputs/p26/manifest.json` に再現手順・メタデータを保持。

### 基準 `e6aa46b8` の A/B/C 比較（`tune_4k` / `tune_64k`, `max_new=128`, `ignore_eos=true`）

| GPU / 条件 | `t4k_128` dec tok/s | `t64k_128` dec tok/s | `64K` `hit` | `64K` `rnd`/`prop`/`acc` | `64K` `ng_hit`/`ng_acc` | `64K` `dspark_ms` |
|---|---:|---:|---:|---|---|---:|
| **3GPU** A: Decode | 23.80 | 26.38 | 70.9% | — | — | — |
| **3GPU** B: DSpark | 26.86 | **34.23** | 69.2% | 53 / 101 / 74 (1.40/rnd) | 0 / 0 | 397.0 |
| **3GPU** C: DSpark+NG | **36.82** | 31.94 | 69.3% | 57 / 117 / 70 (1.23/rnd) | 3 / 4 | 374.6 |
| **2GPU** A: Decode | 20.78 | 14.54 | 58.2% | — | — | — |
| **2GPU** B: DSpark | 26.50 | **25.31** | 56.7% | 56 / 104 / 70 (1.25/rnd) | 0 / 0 | 512.2 |
| **2GPU** C: DSpark+NG | **28.77** | 12.88 | 57.4% | 52 / 119 / 75 (1.44/rnd) | 5 / 4 | 475.1 |

- **重要な知見**: 前回反復入力での `77.75 tok/s` は N-gram 98〜100% 採択によるもの。非反復実文書では N-gram 採択は 3〜5回/55ラウンド程度に留まり、**DSpark が投機の主役**（平均 Verify 幅 `2.86〜3.29`、`dspark_ms` が全体 Decode の約 10%）。
- 2GPU では `gpu_hit=40〜58%` と CPU MoE 比率が高く、さらに 30スレッド + 転送/Engram スレッドが 32物理コア上で競合して `2g_A_dec`/`2g_C_ds_ng` の 64K でスパイク（`14.54 / 12.88 t/s`）が発生していた。

## 優先度27：HIP Graph 適用範囲の拡張（`--hip-graph-ext 0|1`）

### 実装と決定論的パリティ（`tune_4k`, `--stream-prefill 0 --no-dynamic-cache`, 3GPU）

- Verify 固定幅 `w=2..8` の Shared Expert 遅延捕捉（`verify_shared_graphs_[w][l]`）、および DSpark 固定幅 `B=5` の `pre-MoE`（動的 `d_decode_pos_` 対応）・`Shared Expert` 捕捉を実装（追加 VRAM from `ws_bytes`: **0 B**、`--no-hip-graph` 優先、捕捉失敗時は安全にフォールバック）。
- ゼロ同期カウンタ `graph_stats`（`captures`, `launches`, `fallbacks`, `build_ms`）と幅別 `verify_stats` を `done` イベントに出力。

| 条件 | `dec` tok/s | `dspark_ms` | `captures` | `launches` | `fallbacks` | `build_ms` | 出力 SHA |
|---|---:|---:|---:|---:|---:|---:|---|
| Graph 全無効 (`--no-hip-graph`) | 28.21 | 376.9 | 0 | 0 | 0 | 0.0 | `1c1064bca12bc54a` |
| 既存 Graph のみ (`--hip-graph-ext 0`) | **33.50** | 340.7 | 0 | 0 | 0 | 0.0 | `1c1064bca12bc54a` |
| 拡張 Graph (`--hip-graph-ext 1`) | 33.45 | 343.3 | 80 | 2,364 | 0 | 16.3 | **`1c1064bca12bc54a`** |

※既存 `use_decode_graph` 単体は `+18.8%` と有効。`--hip-graph-ext 1` は完全ビット一致・`fallbacks=0`・初回構築 `16.3〜22.3 ms`（206捕捉時）。3GPU では逆効果、2GPU では P28 併用時に全幅で改善した（下記最終表）。

## 優先度28：CPU MoE スレッド数・L3 CCX 分散・THP（`--cpu-moe-pin seq|l3`, `--cpu-moe-thp 0|1`）

### 実機 CPU MoE マイクロベンチ（EPYC 7532, 17.93 MiB/Expert）

- **Cold DRAM 帯域**（`arena=2.24 GiB`, `rt=16, tok=4`）:
  - `8T`: `45.3 GiB/s` / `12T`: `66.9 GiB/s` / `16T`: `81.2 GiB/s` / `20T`: `91.1 GiB/s` / `24T`: `96.7 GiB/s` / **`28T`: `101.4 GiB/s` (ピーク比 99.4%)** / `29T`: `101.3` / `30T`: `101.1` / `32T`: `102.0 GiB/s`
  - `28T` で帯域が飽和し、残り **4物理コア**を呼出元・`StreamPrefill`・`DynCache`・`Engram` I/O に空けられる。
- **`MADV_HUGEPAGE` 効果**（`E=16 mmap`, `rt=10, tok=4`）:
  - `16T`: `2.430 → 2.201 ms` (`-9.4%`) / `24T`: `2.496 → 2.212 ms` (`-11.4%`) / `28T`: `2.833 → 2.667 ms` (`-5.9%`) / `30T`: `3.130 → 2.787 ms` (`-10.9%`)

### 調整スイープ（`tune_4k`, DSpark のみ）

- 3GPU: `t32_seq (29T)` `38.86 t/s` / `t28_seq` `39.11` / `t24_seq` `38.20` / **`t28_l3` `40.30 t/s` (+3.7%)** / `t24_l3` `30.88` / `t28_l3th` `37.68 (ds=294.4 ms)`
- 2GPU: `base (30T/seq/0)` `29.42 t/s` / **`t28_l3th` `34.09 t/s` (+15.9%)** / `p27+p28` `32.77 t/s` (+11.4%)

## 最終比較（未見評価セット `eval_64k` / `eval_130560`, DSpark `--no-ngram`）

### 3GPU 構成（`--device 0,1,2`, `N=64`）

| 条件 | `eval_64k` dec (t0.7) | `eval_64k` TTFT ms | 幅別 Verify ms (`w2 / w3 / w4 / w5 / w6`) | Graph 捕捉/再生 | 実MoE構成 | 採否 |
|---|---:|---:|---|---|---|
| 変更前 (`e6aa46b8`) | 31.92 (32.65) | 94,639.2 | 59.0 / 71.3 / 81.1 / 90.4 / 97.1 | 0 / 0 | `29/seq/0` | 基準 |
| 27のみ (`ext=1`) | 27.50 (27.12) | 91,487.0 | 61.0 / 76.1 / 88.1 / 113.3 / 120.5 | 206 / 2,020 | `29/seq/0` | 不採用（3GPU悪化） |
| **28のみ (`28/l3/1`)** | **41.66 (+30.5%)** (**35.43**) | 99,316.7 | **54.1 / 66.9 / 77.1 / 88.0 / 93.8** | 0 / 0 | `28/l3/1` | **3GPU 推奨** |
| 27+28 併用 | 34.33 (30.79) | 97,726.7 | 56.9 / 72.7 / 86.0 / 93.8 / 110.3 | 206 / 1,680 | `28/l3/1` | 不採用 |

- **3GPU 非反復 128K（`eval_130560`, `max_new=128`）**:
  - `3g128_base` (`29/seq/0`): `39.90 t/s` (`ds=330.8 ms`, `hit=71.0%`), `w2..w6`: `63.4 / 86.1 / 83.7 / 107.3 / 102.8 ms` (`w6:16`)
  - **`3g128_p28` (`28/l3/1`)**: `39.30 t/s` (`ds=291.5 ms`, `hit=70.8%`), `w2..w6`: **`53.9 (-15.0%) / 64.8 (-24.7%) / 77.7 (-7.2%) / 85.0 (-20.8%) / 92.0 (-10.5%) ms`** (`w6:7`) — **全幅で大幅短縮**。

### 2GPU 構成（`--device 0,1`, `N=64`）

| 条件 | `eval_64k` dec (t0.7) | `eval_64k` TTFT ms | 幅別 Verify ms (`w2 / w3 / w4 / w5 / w6`) | Graph 捕捉/再生 | 実MoE構成 | 採否 |
|---|---:|---:|---|---|---|
| 変更前 (`e6aa46b8`) | 32.56 (28.46) | 137,048.1 | 66.9 / 89.3 / 108.1 / 127.0 / 129.2 | 0 / 0 | `30/seq/0` | 基準 |
| 27のみ (`ext=1`) | 34.49 (28.52) | 106,076.7 | 61.6 / 82.1 / 92.4 / 103.1 / 127.7 | 206 / 1,582 | `30/seq/0` | 有効（併用で最良） |
| 28のみ (`28/l3/1`) | 25.56 (30.19) | 115,995.8 | 63.9 / 79.8 / 96.4 / 114.7 / 122.9 | 0 / 0 | `28/l3/1` | 有効（併用で最良） |
| **27+28 併用** | **35.18 (+8.0%)** (**34.10, +19.8%**) | 116,166.4 | **59.4 / 78.3 / 95.3 / 105.0 / 120.1** | 206 / 1,524 | `28/l3/1` | **2GPU 推奨** |

## 検証結果

- `ctest -R '^test_deepseek41$'`: **PASS (`2.63 s`)**
- `test_server_deepseek41.py`: **10/10 OK**（`--hip-graph-ext`, `--cpu-moe-pin`, `--cpu-moe-thp` の値域検証・引数転送・他モデル拒否を含む）
- P27 決定論的パリティ（`--stream-prefill 0 --no-dynamic-cache`）: Graph off / 既存 / 拡張の3条件とも **`1c1064bca12bc54a` 完全一致**
- コメントゼロ検査: **`ZERO_COMMENTS_OK`**

## 構成別の推奨起動例と戻し方

- **3GPU（`DEVICES=0,1,2`）推奨**:
  ```bash
  --device 0,1,2 --cpu-threads 28 --cpu-moe-pin l3 --cpu-moe-thp 1 --hip-graph-ext 0 \
    --max-seq-len 131072 --kv-cache-dtype v41 --prefill-chunk 2048 --lm-head-int8 1 \
    --gpu-argmax 1 --engram-scale-cache ram --gpu-moe-small-mode 2 --peer-sync-mode 3 \
    --gpu-moe-decode 5 --gpu-moe-verify 5 --prefix-cache-mode 1 \
    --sparse-opt 1 --sampling-opt 1 --index-small-opt 1 --attn-kv-share 1 \
    --expert-cache-policy legacy --dspark-gpu-experts 64 \
    --dspark-expert-profile shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json
  ```
- **2GPU（`DEVICES=0,1`）推奨**: 上記から `--device 0,1 --hip-graph-ext 1` に変更（`N=64` 収容可、`free=0.08/0.23 GiB`）。
- **既存設定（`e6aa46b8`）への戻し方**: `--cpu-threads 32 --cpu-moe-pin seq --cpu-moe-thp 0 --hip-graph-ext 0`（または新3フラグ省略＝既定値）。
