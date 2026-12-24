# DeepSeek-V4.1-Flash-1214 優先度23〜25 性能・精度測定記録（3GPU / R9700 × 3）

- 実施日: 2026-12-24
- 比較基準: `31064654651a6140be04153c3d09c14d989dd6b`（`feat/deepseek41`、優先度17〜22を含む）
- 環境: AMD Radeon AI PRO R9700 32 GiB (`gfx1201`) × 3、AMD EPYC 7532 32-Core (64論理スレッド)、CPU 32スレッド、全40層、`v41` KV、上限 `131072`、チャンク `2048`、INT8 LM Head、Engram 有効、HIP `7.17.26434-0000000` / AMD clang `24.0.0git`、Release（`-O3 -DNDEBUG --offload-arch=gfx1201`）
- 共通フラグ（変更前・変更後）: `--device 0,1,2 --cpu-threads 32 --max-seq-len 131072 --kv-cache-dtype v41 --prefill-chunk 2048 --lm-head-int8 1 --gpu-argmax 1 --gpu-moe-small-mode 2 --peer-sync-mode 3 --gpu-moe-decode 5 --gpu-moe-verify 5 --prefix-cache 0 --sparse-opt 1 --sampling-opt 1`
  - 投機あり: `--dspark-gpu-experts 64 --dspark-expert-profile shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json`（GPU常駐本体: `gpu0=1279exp, gpu1=1783exp, gpu2=1603exp+192dspark`）※長文基準実行時は `gpu0=1275exp, gpu1=1779exp, gpu2=1599exp+192dspark`
  - 通常 Decode（単独）: `--no-dspark --no-ngram`（GPU常駐本体: `gpu0=1313exp, gpu1=1779exp, gpu2=1791exp`）
  - 両モードは VRAM 残量が異なるため単純比較せず、それぞれ旧経路の同モードと比較した。
- 既定値維持: `--index-small-opt 0`、`--attn-kv-share 0`、`--expert-cache-policy legacy`（`shelf-compute` と `shelf_server.py` 双方に公開・値域検証・引数転送・他モデル拒否を実装済み）
- 入力・プロファイル識別子（SHA-256 先頭16文字）:
  - `prefill_4096.ids` (`abad3f6114e83db5`), `prefill_65536.ids` (`d88a7ec8770c5a33`), `prefill_130560.ids` (`b4fe3d3f459eac92`, 128K+512生成境界用), `prefill_130944.ids` (`4c868a1ecabdcb37`)
  - `gen_ja.ids` (`111ea57cac801885`), `gen_cpp.ids` (`db4939af7ea8fcf3`), `gen_en_cont.ids` (`8404abb9ebbb9f65`), `nll_pieces_1214.json` (`8a57f52e0e48c2a4`)
  - `deepseek41-1214-expert-profile.json` (`ea6629204c22ef95`), `deepseek41-1214-dspark-profile.json` (`10a23a1dd69c91ed`)
- 補足: `prefill_65536.ids` / `prefill_130944.ids` は反復構造を含むため、投機あり実行では N-gram がほぼ 100% 採択され（`64K`: `111/111`, `verify_rows=127/16rnd`, `128K`: `106/106`, `verify_rows=129/17rnd`）、主に Verify 幅 8 の挙動を測定している。

## 変更前ベースラインと新規ボトルネック（`31064654`）

### 実機マイクロベンチ（128K、`ops.hip` 既存カーネル）

- Indexer（`compress_ratios`: L2/8/14 = `2` (`clen=65,472`), L20/24/28/32/36 = `1` (`clen=130,944`)、`candidate_source_layer_id=20`、L24/28/32/36 は `cand_bits` 12.5% 密度）
  - `index_score_kernel`（FP4 K, 32×128）:
    - `tok=1` (`d_pos`): 8層合計 `3×227.24 + 1×434.50 + 4×225.89 = 2,019.8 us` (`2.02 ms/tok`)
    - `tok=8`（Verify 幅8）: 8層合計 `3×1,723.12 + 1×3,517.92 + 4×624.30 = 11,184.5 us` (`11.18 ms/round`)
  - `index_topk`（1行 HIP Graph 経路 `emit_decode_pre_moe` は従来 `opt_vec=false` で呼んでいた）:
    - `clen=65,536`: `vec=0` `74.94 us` → `vec=1` `39.78 us`（`-46.9%`）
    - `clen=130,944`: `vec=0` `141.26 us` → `vec=1` `69.34 us`（`-50.9%`）
- `sparse_attn_wave_512_v41_kernel`（64H×512D, `win=128`, `topk=512`, 128K）:
  - `tok=1`: `259.81 us/layer`（40層 `10.39 ms/tok`）
  - `tok=2`: `255.91 us/layer`（40層 `10.24 ms/round`）
  - `tok=4`: `258.47 us/layer`（40層 `10.34 ms/round`）
  - `tok=5`: `240.83 us/layer`（40層 `9.63 ms/round`）
  - `tok=8`: `241.28 us/layer`（40層 `9.65 ms/round`）

## 優先度23：Decode・Verify 向け小バッチ Indexer（`--index-small-opt 0|1`）

### 実装要点

- `ops.hip`:
  - `tokens == 1`（`d_pos != nullptr` HIP Graph および非 Graph）向けに `index_score_small_wmma_1t_kernel<KIsFp4>` を追加。`qf[2][8]` と `wh[2][8]` を wave 内のレジスタに1回ロードし、16キー単位で `wmma_bf16` 計算＋`cand_bits` 空タイルスキップを行う。`d_pos` は再生時に動的参照し、ホスト同期は追加しない。
  - `tokens = 2..8`（`d_pos == nullptr`）では `index_score_wmma_shared_k_kernel<KIsFp4>` を再利用し、LDS 上の展開済み K タイルを全有効 wave で共有する。
  - `executor.cpp` の `emit_decode_pre_moe` と `forward_chunk`（`moe_phase != Prefill && b_toks <= 8`）で有効化し、Prefill 末尾や DSpark 内部には適用しない。`emit_decode_pre_moe` の `launch_index_topk` にも `opt_vec=true` を渡すようにした。
- 追加 VRAM: `0 B`

### マイクロベンチ A/B（FP4 K, 32×128）

| `clen` | `cand` | `tok` | `old` us | `new` us | 倍率 |
|---:|---:|---:|---:|---:|---:|
| 32,768 | 0 | 1 (`d_pos`) | 124.25 | 8.50 | **14.61×** |
| 32,768 | 0 | 8 | 1,001.29 | 27.43 | **36.51×** |
| 65,536 | 0 | 1 (`d_pos`) | 227.24 | 11.88 | **19.12×** |
| 65,536 | 0 | 8 | 1,723.12 | 45.40 | **37.95×** |
| 65,536 | 1 | 1 (`d_pos`) | 107.44 | 10.86 | **9.89×** |
| 65,536 | 1 | 8 | 327.66 | 21.18 | **15.47×** |
| 130,944 | 0 | 1 (`d_pos`) | 434.50 | 19.30 | **22.51×** |
| 130,944 | 0 | 4 | 1,768.18 | 67.06 | **26.37×** |
| 130,944 | 0 | 5 | 2,216.09 | 87.19 | **25.42×** |
| 130,944 | 0 | 8 | 3,517.92 | 97.95 | **35.91×** |
| 130,944 | 1 | 1 (`d_pos`) | 225.89 | 18.56 | **12.17×** |
| 130,944 | 1 | 8 | 624.30 | 37.90 | **16.47×** |

- 精度（`clen=65,536`, `tok=1/4/8`, `cand=0/1`）: `mask_mis=0`、`max_abs=7.153e-07〜1.431e-06`、`rel_l2=8.751e-08〜9.513e-08`、**`topk_id_mis=0/512, 0/2048, 0/4096`**（完全一致）。
- 決定論的回帰（`--stream-prefill 0 --no-dynamic-cache`, `ja/cpp/en/p4k`）: `det_p23_only` と `det_base` が **4/4 完全 SHA 一致**。

## 優先度24：Sparse Attention ヘッド間 KV 共有＋小バッチ Split-KV（`--attn-kv-share 0|1`）

### 実装要点

- `ops.hip`:
  - `sparse_attn_v41_kvshare_kernel<4>`（128スレッド = 4 wave、4ヘッド/WG、LDS 約 9 KiB）を追加。Sliding Window（FP8+E8M0）および圧縮 KV（FP4+E4M3）を wave ごとに1行ずつ協調デコードして LDS 共有し、4ヘッドの `qr[16]` / `acc[16]` / `m_max` / `l_sum` / `attn_sink` を独立保持する。無効行でも全 wave が `__syncthreads()` に到達するよう `lds_valid[4]` で管理し、全有効タイルの無分岐 `fast_all` 経路で最適化を効かせた。
  - `tok=1..4` では CU 利用率を埋めるため適応 Split-KV（`tok=1: S=16`, `tok=2: S=8`, `tok=3..4: S=4`、`tok=5..8: S=1`）＋ `sparse_attn_v41_split_reduce_kernel<S>` を実行する。
  - **追加 VRAM 0 B**: 当初 2.01 MiB を別確保したところ GPU0 の常駐 Expert が `1279→1278` に1個減って丸め差が出たため、Attention 実行中に未使用な `d_moe_out_f32_`（2048トークン時 40 MiB）を再利用し、追加 VRAM を **0 B** にした（GPU0 常駐 `1279exp` 完全維持）。
  - Prefill（`tokens >= 16`）は既存の `sparse_attn_v41_wmma_kernel`（16ヘッド/128スレッド、二重バッファ、上限 65,536 B）を維持した。

### マイクロベンチ A/B（128K, 64H×512D, `win=128`, `topk=512`）

| `tok` | `old` us (40層 ms) | `new` us (40層 ms) | 倍率 | `max_abs` | `rel_l2` |
|---:|---:|---:|---:|---:|---:|
| 1 (`d_pos`, `S=16`) | 259.81 (10.39) | 31.53 (1.26) | **8.24×** | `2.441e-04` | `1.740e-04` |
| 2 (`S=8`) | 255.91 (10.24) | 47.78 (1.91) | **5.36×** | `2.441e-04` | `1.959e-04` |
| 4 (`S=4`) | 258.47 (10.34) | 85.10 (3.40) | **3.04×** | `2.441e-04` | `1.973e-04` |
| 5 (`S=1`) | 240.83 (9.63) | 143.31 (5.73) | **1.68×** | `2.441e-04` | `3.237e-05` |
| 8 (`S=1`) | 241.28 (9.65) | 164.18 (6.57) | **1.47×** | `2.441e-04` | `3.386e-05` |

## 実機エンドツーエンド A/B（P23 単独・P24 単独・P23+P24 併用）

### 投機あり（`--dspark-gpu-experts 64`, `max_new=128`）

| 条件 | `p64k_128` dec tok/s (decode ms) | `p128k_128` dec tok/s (decode ms) | 64K / 128K SHA |
|---|---:|---:|---|
| 変更前 (`31064654`) | 52.20 (2,432.9) | 67.55 (1,880.0) | `81cd238da688887d` / `5fd0394b8cdfca60` |
| P23 のみ (`1/0`) | **55.19** (2,300.3, +5.7%) | 75.36 (1,683.8, +11.6%) | **完全一致 / 完全一致** |
| P24 のみ (`0/1`) | 52.86 (2,402.6, +1.3%) | 69.40 (1,829.9, +2.7%) | **完全一致 / 完全一致** |
| **P23+P24 (`1/1`)** | 53.63 (2,367.2, +2.7%) | **77.75** (1,633.8, **+15.1%**) | **完全一致 / 完全一致** |

### 通常 Decode 単独（`--no-dspark --no-ngram`, `max_new=128`）

| 条件 | `p4k_w` dec tok/s | `p64k_128` dec tok/s (decode ms) | `p128k_128` dec tok/s (decode ms) | 64K / 128K SHA |
|---|---:|---:|---:|---|
| 変更前 (`31064654`) | 21.40 | 20.69 (6,138.9) | 22.05 (5,758.7) | `81cd238da688887d` / `5fd0394b8cdfca60` |
| P23 のみ (`1/0`) | 22.65 (+5.8%) | 21.20 (5,989.3, +2.5%) | 23.13 (5,491.6, +4.9%) | **完全一致 / 完全一致** |
| P24 のみ (`0/1`) | **28.29** (+32.2%) | 25.19 (5,041.7, +21.7%) | 28.26 (4,494.0, +28.2%) | **完全一致 / 完全一致** |
| **P23+P24 (`1/1`)** | 27.80 (+29.9%) | **26.00** (4,884.6, **+25.7%**) | **29.88** (4,250.3, **+35.5%**) | **完全一致 / 完全一致** |

### 128K + 512 生成（上限境界テスト: `prefill_130560.ids` + `512` = `131072`, 追加VRAM 0 B 最終版）

| モード | `p` / `gen` | `prefill` ms (tok/s) | `dec` tok/s | `hit` | `finish` | 出力 SHA (512 tok) |
|---|---|---:|---:|---:|---|---|
| 投機あり (`1/1/legacy`) | 130,560 / 512 | 181,766.5 (718.3) | **77.68** | 71.8% | `length` | `39a547897d4332b0` |
| 通常 Decode (`1/1/legacy`) | 130,560 / 512 | 179,179.1 (728.7) | **29.16** | 73.5% | `length` | `39a547897d4332b0` |

## 優先度25：本体 Expert の動的配置（`--expert-cache-policy legacy|phase|cost`）

### 実装要点

- `include/shelf/models/deepseek41/cache_policy.h` に HIP 非依存・単体テスト可能な `CachePolicyState` を新設し、`executor.cpp` の `DynCacheState` から利用。
- `worker_loop()` の `hipSetDevice` / `hipMemcpyAsync` / `hipEventRecord` 戻り値チェックを追加し、転送失敗時は `state=3` として `fail_promote()` でロールバック（未完了スロットを `expert_loc` に公開しない）。
- `SHELF_DS41_CACHE_TRACE` 環境変数指定時のみ JSONL トレースを出力（未指定時はゼロオーバーヘッド）。
- `done` イベントの `cache_stats` に `promotes_req` / `done` / `fail` / `used` / `unused_evictions` / `re_promotions` / `xfer_bytes` / `xfer_ms` / `dist_to_use` / `dev_routes` を出力。

### オフライン再生（`trace_legacy.jsonl`, 62 MB / 13,320 層イベント）

| ポリシー | `gpu_hit` | `cpu_routes` | `promotes` | `reuse` | `unused` | `repro` | `avg_dist` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `off` | 53.82% | 7,867,862 | 0 | — | 0 | 0 | — |
| `legacy` | 60.51% | 6,727,162 | 999 | 82.5% | 157 (15.7%) | 336 | 7.41 |
| `phase_tuned` | **62.86%** | **6,327,403** | 939 | 94.1% | 41 (4.4%) | 228 | **6.32** |
| `cost_tuned` | 61.20% | 6,611,005 | **789** | **94.8%** | **38 (4.8%)** | **185** | 6.44 |

※再生試験は実機速度ではなく、候補選別の参考値。

### 実機 A/B（新規プロセス・同一初期配置、`P23+P24` 有効、7要求: `ja_1, cpp_1, ja_2, en_1, p4k_short, cpp_2, p64k_128`）

| ポリシー | 7要求合計 ms | 短文6要求合計 ms | `p64k_128` wall / dec / hit | 昇格計 | 未使用追い出し | 再昇格 | H2D 転送量 |
|---|---:|---:|---|---:|---:|---:|---:|
| `off` | 127,359.6 | 30,141.2 | 97,218.4 ms / 45.95 t/s / 52.8% | 0 | 0 | 0 | 0.00 GiB |
| **`legacy`** | **117,386.4** | 29,716.1 | **87,670.3 ms / 58.66 t/s / 77.4%** | 5,593 | 696 | 1,981 | 97.92 GiB |
| `phase` (調整前 v1) | 125,511.4 | 33,025.8 | 92,485.6 ms / 55.77 t/s / 67.1% | 2,358 | 128 | 690 | 41.29 GiB |
| `cost` (調整前 v1) | 126,951.3 | 30,145.4 | 96,805.9 ms / 48.50 t/s / 58.8% | 157 | 0 | 1 | 2.76 GiB |
| `phase` (v2) | 123,123.7 | 31,075.5 | 92,048.2 ms / 57.76 t/s / 70.5% | 3,069 | 334 | 1,394 | 53.73 GiB |
| **`cost` (v2)** | 118,685.7 | **28,025.8 (-5.7%)** | 90,659.9 ms / 57.26 t/s / 71.6% | 3,175 | **266 (-61.8%)** | **1,488 (-24.9%)** | **55.56 GiB (-43.3%)** |

※v1 の過少昇格原因は、Prefill 2048行の `1/tokens` 正規化に固定閾値 `4.0` と同期 H2D コストをそのまま掛けたこと。v2 では Prefill / Gen 別閾値と非同期償却コスト（`0.20 * est_xfer_us`）に修正した。

## 品質・NLL・互換性検証

### 公式 1214 24×480 NLL（`11,496` トークン、`--stream-prefill 0 --no-dynamic-cache`）

| モード | 変更前 (`0/0/legacy`) | **P23+P24 (`1/1/legacy`, 追加VRAM 0 B)** | 差 (Δ NLL) | 所要時間 |
|---|---:|---:|---:|---:|
| Decode (`tok=1`) | `0.690798` (`572.76 s`) | `0.691035` (`503.75 s`) | `+0.000237` | **-69.01 s (-12.0%)** |
| Verify (`w=4`) | `0.692989` (`277.32 s`) | `0.689728` (`264.35 s`) | **`-0.003261`** | **-12.97 s (-4.7%)** |

### 決定論的パリティ（追加VRAM 0 B、`--stream-prefill 0 --no-dynamic-cache`, `1279exp` 完全一致）

- `ja`: 先頭 16/16 一致
- `en`: 64/64 完全 SHA 一致（`d280e5c905238429`）
- `p4k`: 先頭 16/16 一致
- `cpp`: 先頭 4/16 一致、位置4で近傍タイ分岐後に再合流（`339, 5, 28053, 83901, 13019, 5692, 33256, 82302`）

### 単体・サーバー・互換性

- `ctest -R '^test_deepseek41$'`: **PASS (`2.63 s`)**（`p13`〜`p15`, `p18`, `p20`〜`p25` 全 PASS）
- `test_server_deepseek41.py`: **10/10 OK**（新規3フラグの値域検証・引数転送・他モデル拒否を含む）
- 2GPU (`--device 0,1`), Graph off (`--no-hip-graph`), 全新機能無効, Prefix Cache `mode=1`（`p4k_res`: 2048 token 復元 `ttft=8001→2882 ms`）, 温度 `0.7` / `top_p 0.9`: **全 PASS**
- 実サーバー `shelf-server`（新規3フラグ `--index-small-opt 1 --attn-kv-share 1 --expert-cache-policy cost`）HTTP 起動・ストリーミング中断（4チャンク受信後に切断）・再要求（`HTTP 200`, `finish=length`）: **PASS**
- コメントゼロ検査（`git diff` および新規 `cache_policy.h`）: **`ZERO_COMMENTS_OK`**

## 引き渡し比較表

| 条件 | 64K/128K後の確定 tok/s | Verify ms/確定tok | Score/Top-K/Attention ms (128K micro) | 昇格転送量・再利用率 | RAM/VRAM | 品質差 | 採否 |
|---|---|---|---|---|---|---|---|
| 変更前 (`31064654`) | 投機: 52.20 / 67.55、Decode: 20.69 / 22.05 | 14.8 (128K w8) | `tok=1`: 2.02 / 0.93 / 10.39、`tok=8`: 11.18 / 0.55 / 9.65 | `legacy` 97.92 GiB, unused 696 | 基準 (`1279exp`) | Decode NLL `0.6908`, Ver4 `0.6930` | 基準 |
| 23のみ (`1/0/legacy`) | 投機: **55.19** / 75.36、Decode: 21.20 / 23.13 | 13.3 (128K w8) | `tok=1`: **0.13 / 0.47** / 10.39、`tok=8`: **0.39** / 0.55 / 9.65 | 同上 | 追加 **0 B** | 決定論 **4/4 完全一致** | **採用（opt-in）** |
| 24のみ (`0/1/legacy`) | 投機: 52.86 / 69.40、Decode: 25.19 / 28.26 | 14.4 (128K w8) | `tok=1`: 2.02 / 0.93 / **1.26**、`tok=8`: 11.18 / 0.55 / **6.57** | 同上 | 最終版追加 **0 B** | `max_abs=2.44e-4` | **採用（opt-in）** |
| 25のみ (`cost` v2) | 投機 64K: 57.26（短文6要求合計 **-5.7%**） | 未分離 | — | **55.56 GiB (-43.3%)**, unused **266 (-61.8%)** | 追加 0 B | 不変条件 PASS | **opt-in 採用**（単発長文は `legacy` 維持） |
| **組み合わせ (`1/1/legacy`)** | 投機: 53.63 / **77.75 (+15.1%)**、Decode: **26.00 (+25.7%) / 29.88 (+35.5%)** | **12.9 (128K w8)** | `tok=1`: **0.13 / 0.47 / 1.26**、`tok=8`: **0.39 / 0.55 / 6.57** | `legacy`（またはマルチドメインで `cost`） | 追加 **0 B** (`1279exp`) | Decode NLL `0.6910` (`+0.0002`), Ver4 **`0.6897`** (`-0.0033`), 128K+512 SHA 完全一致 | **推奨** |

## 推奨起動例と戻し方

- **推奨（長文 64K/128K 性能重視）**:
  ```bash
  shelf/build/shelf-compute deepseek41 serve --serve-stdio \
    --model-dir "$PWD/DeepSeek-V4.1-Flash-1214" \
    --engram-token-map "$PWD/engram_token_map.bin" \
    --expert-profile "$PWD/shelf/tools/deepseek41/deepseek41-1214-expert-profile.json" \
    --device 0,1,2 --cpu-threads 32 --max-seq-len 131072 \
    --kv-cache-dtype v41 --prefill-chunk 2048 --lm-head-int8 1 \
    --gpu-argmax 1 --engram-scale-cache ram --gpu-moe-small-mode 2 \
    --peer-sync-mode 3 --gpu-moe-decode 5 --gpu-moe-verify 5 \
    --prefix-cache-mode 1 --sparse-opt 1 --sampling-opt 1 \
    --index-small-opt 1 --attn-kv-share 1 --expert-cache-policy legacy \
    --dspark-gpu-experts 64 \
    --dspark-expert-profile "$PWD/shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json"
  ```
- **マルチドメイン・PCIe 転送削減重視**: 上記の `--expert-cache-policy legacy` を `--expert-cache-policy cost` に変更する。
- **既存設定（`31064654` 互換）への戻し方**: `--index-small-opt 0 --attn-kv-share 0 --expert-cache-policy legacy`（または3フラグ省略＝既定値）。
