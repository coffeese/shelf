# DeepSeek-V4.1-Flash-1214 優先度8〜10 性能測定記録（3GPU / R9700 × 3）

- 実施日: 2026-12-23
- ベース HEAD: `da57288b`（`feat/deepseek41`、優先度1〜7を保持）
- 環境: AMD Radeon AI PRO R9700 32 GiB (`gfx1201`) × 3、EPYC 7532、CPU 32スレッド指定、ホスト RAM 247 GiB（available 241 GiB、cgroup v2 memory.max なし）、全40層、`v41` KV、上限 131072、チャンク 2048、INT8 LM Head、Engram 有効、動的キャッシュ、HIP Graph、Stream Prefill、N-gram 有効、本体既定プロファイル (`deepseek41-1214-expert-profile.json`)
- ビルド設定: `shelf/build`（Release、`-O3 -DNDEBUG --offload-arch=gfx1201`、`clang++` ROCm 10.2）
- 入力識別子（SHA-256 先頭16文字、本文なし）:
  - 調整・収集用: `collect_ja` (`55 tok`, `4450ad45d257cd37`), `collect_cpp` (`43 tok`, `aa9d1b10acf5c4a2`), `collect_en_cont` (`65 tok`, `5613b9e04230ae9d`), `collect_long` (`4096 tok`, `cbed821fe79a2f9c`)
  - 最終評価用: `gen_ja` (`82 tok`, `111ea57cac801885`), `gen_cpp` (`62 tok`, `db4939af7ea8fcf3`), `gen_en_cont` (`65 tok`, `8404abb9ebbb9f65`)
  - Prefill: `prefill_1024` (`057fdfc1cee6e6af`), `prefill_4096` (`abad3f6114e83db5`), `prefill_17408` (`232865c32839e484`)
- 保存した DSpark プロファイル: [deepseek41-1214-dspark-profile.json](../../tools/deepseek41/deepseek41-1214-dspark-profile.json)（SHA-256: `10a23a1dd69c91edd0e39f3490fe0dae796b5f90c7d9837d018896c2fa44ec1a`、`rows=[3555, 3555, 3555]`、`top_k=3`）

## 総合比較表

| 条件 | ja / cpp / en 確定 tok/s | 4K / 17K tok/s | Draft / Verify ms | DSpark CPU 率 | Scale 要求数 / 待ち ms | RSS / 起動秒 | NLL・出力差 | 採否 |
|---|---|---|---|---|---|---|---|---|
| 利用者既定 (`N=0`, `argmax=0`, `scale=off`) | 38.37 / 37.70 / 26.78 | 848.4 / 764.6 | 531.5 / 465.9 / 542.2 ms (Draft) | 100 / 100 / 100% | 176,428 / 143.11 ms (`4K`) | 171,955 MiB / 28.43s | det NLL `0.690916` | 既定維持 |
| 実験基準 (`N=96_id`, `argmax=1`, `K=5`, `th=0.30`) | 40.92 / 42.66 / 30.66 | 838.3 / 749.7 | 339.0 / 300.8 / 508.9 ms (Draft) | 30.7 / 41.1 / 41.7% | — | — / 32.01s | — | 基準 |
| 8 固定 `K=3` (`N=96`, `argmax=1`, 128 tok) | 37.33 / 37.06 / 31.52 | — | — | — | — | — | `ht0==ht1` 完全一致 | オプトイン（既定 `K=5` 維持） |
| 8 適応 (`--dspark-adaptive 1`, 128 tok) | 43.87 / 34.74 / 31.11 | — | — | — | — | — | en `avg_k=2.89` (512 tok) | オプトイン（既定 `0` 維持） |
| 9 頻度順 `N=64` (`n64_freq`, `argmax=1`) | 41.40 / 40.78 / 31.74 | 851.3 / 760.4 | 327.4 / 289.4 / 394.6 ms (Draft) | **1.5 / 6.7 / 18.4%** | — | — / 30.42s | `n64_id` 比: en 一致、ja tok21 / cpp tok102 分岐 | **オプトイン推奨（`n96_id` を全項目で凌駕）** |
| 10 `scale=ram` (`N=96_id`, `argmax=1`) | 38.11 / 37.95 / 29.11 | **877.5 / 765.7** (warm) | — | — | **0 / 4.20 ms** (`4K`) | +5,859.5 MiB / +4.42s | `off==ram` ビット完全一致 | **長文常駐向けオプトイン（既定 `off` 維持）** |
| 組み合わせ (`combo_n64`: `64_freq`+`argmax=1`+`ram`) | **42.22 / 38.61 / 32.37** | **849.7 / 756.6** | — | — | 0 | +5.72 GiB / 35.78s (srv) | det NLL `0.692548` (`+0.001632`) | 最良バランス（既定変更は保留） |
| 組み合わせ (`combo_n96`: `96_freq`+`argmax=1`+`ram`) | 37.58 / 31.46 / 39.45 | 745.2 / 758.0 | — | — | 0 | +5.72 GiB / 36.10s | — | 英語重視・ばらつき大 |

## 優先度8 詳細

### 8A 調整入力スイープ（`N=96`, `argmax=1`, 128 tok）

| 条件 | ja | cpp | en | 備考 |
|---|---:|---:|---:|---|
| `K=1, th=0.30` | 31.00 | 31.31 | 25.32 | 提案長不足で低速 |
| `K=2, th=0.30` | 36.46 | 37.40 | 27.91 | — |
| `K=3, th=0.30` | 39.22 | 45.79 | 26.52 | — |
| `K=4, th=0.30` | 42.03 | 40.95 | 26.66 | — |
| `K=5, th=0.30` | 35.57 | 47.38 | 26.24 | `k5_diag`: `p0=67%`〜`p4=0%`(en) |
| `K=5, th=0.0` (Confidence 無効) | 34.42 | 38.70 | 21.56 | 英語で大きく悪化 |
| `K=5, th=0.15` | 40.53 | 38.24 | 24.90 | — |
| `K=5, th=0.30` | 37.04 | 45.58 | 28.89 | 均衡良好 |
| `K=5, th=0.45` | 38.29 | 48.33 | 27.38 | — |
| `K=3, th=0.0 / 0.15 / 0.30 / 0.45` | 37.61 / 40.82 / 41.83 / 40.51 | 41.66 / 40.10 / 44.62 / 39.83 | 22.62 / 26.17 / 27.15 / 27.23 | `th=0.30` が安定 |

- `head_trim` 単独比較（`K=3`, `--stream-prefill 0 --no-dynamic-cache`）: `ht0 == ht1` 完全一致、`draft_ms` は cpp `271.5 → 264.9 ms`、en `479.5 → 477.5 ms`、ja `975.1 → 706.2 ms`（1回目は起動直後揺らぎ含む）。
- 512 tok 生成位置別採択（`exp_ref_k5`）:
  - ja (`calls=198`): `len_hist=12,63,51,35,15,22`, `p0=147/186`, `p1=87/107`, `p2=42/61`, `p3=24/26`, `p4=12/16`
  - cpp (`calls=192`): `len_hist=3,50,57,39,24,19`, `p0=144/189`, `p1=88/119`, `p2=47/65`, `p3=28/34`, `p4=12/14`
  - en (`calls=256`): `len_hist=29,99,83,39,5,1`, `p0=175/227`, `p1=64/106`, `p2=16/30`, `p3=0/2`, `p4=0/0`
- 512 tok 速度:
  - `exp_ref_k5`: ja `37.17` / cpp `34.26` / en `24.92`
  - `fixed_k3`: ja `36.32` / cpp `32.86` / en `25.95`
  - `fixed_k3_ht1`: ja `37.31` / cpp `44.64` / en `25.31`
  - `adaptive_k5`: ja `34.30` (`avg_k=4.63`) / cpp `46.12` (`4.64`) / en `24.61` (`2.89`)
  - `adaptive_k5_ht1`: ja `36.22` (`4.64`) / cpp `40.97` (`4.97`) / en `24.70` (`3.43`)

## 優先度9 詳細（ID順 vs 頻度順、未使用評価入力）

収集時カバー率（`rows=[3555, 3555, 3555]`、各層総ルート `10,665`）:
- Layer 0: `N=32` `73.8%` vs `17.6%` / `N=64` `93.5%` vs `50.9%` / `N=96` `99.5%` vs `79.0%`
- Layer 1: `N=32` `87.7%` vs `13.5%` / `N=64` `99.8%` vs `29.2%` / `N=96` `100.0%` vs `58.8%`
- Layer 2: `N=32` `97.5%` vs `29.2%` / `N=64` `100.0%` vs `36.2%` / `N=96` `100.0%` vs `56.1%`

| 条件 | 本体 / DSpark | ja / cpp / en tok/s | 4K / 17K tok/s | DSpark CPU% (ja/cpp/en) | `draft_ms` (ja/cpp/en) |
|---|---|---|---:|---:|---:|
| `n0` | 4845 / 0 | 37.97 / 45.52 / 31.20 | 852.4 / 766.5 | 100.0 / 100.0 / 100.0 | 531.5 / 465.9 / 542.2 |
| `n32_id` | 4749 / 96 | 44.49 / 31.03 / 39.28 | 858.5 / 767.8 | 78.8 / 76.9 / 82.8 | 458.5 / 369.1 / 482.6 |
| `n32_freq` | 4749 / 96 | 39.72 / 38.91 / 32.00 | 858.5 / 769.5 | **11.9 / 31.8 / 23.6** | **330.8 / 320.1 / 410.4** |
| `n64_id` | 4653 / 192 | 37.39 / 45.54 / 31.99 | 851.4 / 757.7 | 55.0 / 65.1 / 58.9 | 458.2 / 335.2 / 435.0 |
| `n64_freq` | 4653 / 192 | 41.40 / 40.78 / 31.74 | 851.3 / 760.4 | **1.5 / 6.7 / 18.4** | **327.4 / 289.4 / 394.6** |
| `n96_id` | 4557 / 288 | 44.23 / 48.07 / 31.51 | 837.5 / 747.4 | 30.7 / 41.1 / 41.7 | 339.0 / 300.8 / 508.9 |
| `n96_freq` | 4557 / 288 | 43.50 / 46.57 / 32.14 | 838.0 / 749.4 | **0.6 / 0.7 / 7.6** | 458.7 / 299.0 / 387.9 |
| `n128` | 4461 / 384 | 35.33 / 43.59 / 31.46 | 836.1 / 744.5 | 0.0 / 0.0 / 0.0 | 789.7 / 315.4 / 384.2 |

## 優先度10 詳細（`off` vs `ram`、`N=96`, `argmax=1`）

- 決定論一致（`--stream-prefill 0 --no-dynamic-cache`）: `gen_ja / gen_cpp / gen_en_cont / prefill_4096` 全4プロンプトで `off == ram` ビット完全一致。
- `prefill_4096` 診断:
  - `off`: `jobs=176428`, `w_reqs=176428 (45.2MB)`, `s_reqs=176428 (1.41MB)`, `direct=352856`, `pf_wait_ms=143.11`, `rss=171954.8 MiB`
  - `ram`: `jobs=176428`, `w_reqs=176428 (45.2MB)`, `s_reqs=0 (0B)`, `direct=176428`, `pf_wait_ms=4.20 (-97.1%)`, `scale_load_s=4.96s`, `scale_ram_mib=5859.5 MiB`, `rss=177807.9 MiB`
- ウォーム時 Prefill 中央値（2プロセス × 3回 = 各6回）:
  - `1K`: `off 1615.0 ms (634.1)` → `ram 1601.7 ms (639.3 tok/s)`（`-13.3 ms`）
  - `4K`: `off 4746.6 ms (862.9)` → `ram 4668.1 ms (877.5 tok/s)`（`-78.5 ms / +1.7%`）
  - `17K`: `off 23166.5 ms (751.4)` → `ram 22733.7 ms (765.7 tok/s)`（`-432.8 ms / +1.9%`）
- 初期ロード中央値: `off 30.38s` → `ram 34.80s`（`+4.42s`）。回収要求数は `4K` で約 56 要求、`17K` で約 10 要求。
- Decode 中央値（6回）: `off 39.00 / 40.95 / 31.81` vs `ram 38.11 / 37.95 / 29.11`（短縮なし）。

## 再現コマンド

### DSpark プロファイル収集

```bash
shelf/build/shelf-compute deepseek41 generate \
  --model-dir "$PWD/DeepSeek-V4.1-Flash-1214" \
  --engram-token-map "$PWD/engram_token_map.bin" \
  --expert-profile "$PWD/shelf/tools/deepseek41/deepseek41-1214-expert-profile.json" \
  --device 0,1,2 --cpu-threads 32 --max-seq-len 131072 \
  --kv-cache-dtype v41 --prefill-chunk 2048 --prefix-cache 0 \
  --stream-prefill 1 --lm-head-int8 1 --ngram \
  --gpu-argmax 1 --dspark-gpu-experts 96 --max-new-tokens 512 \
  --input-ids-file "$COLLECT_JA" --input-ids-file "$COLLECT_CPP" \
  --input-ids-file "$COLLECT_EN" --input-ids-file "$COLLECT_LONG" \
  --dump-dspark-profile "$PWD/shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json"
```

### 推奨オプトイン組み合わせ（サーバー起動）

```bash
./start_deepseek41_server.sh \
  --gpu-argmax 1 \
  --dspark-gpu-experts 64 \
  --dspark-expert-profile "$PWD/shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json" \
  --engram-scale-cache ram
```

### 検証結果

- CTest `test_deepseek41`: 1/1 Passed（2.47s、優先度9 `load_dspark_expert_order`・優先度10 Scale RAM 一致/`s_reqs==0`/OOM フォールバックを含む）
- `test_server_deepseek41.py`: 8/8 OK（0.014s、新規5オプション転送と非 DeepSeek 拒否ガード）
- 2GPU (`0,1`) + Prefix 復元 + `N=32_freq` + `ram`: 正常完了（`cached=1024`, `decode=28.24 tok/s`）
- 3GPU (`0,1,2`) + Prefix 復元 + `--no-ngram` + `N=64_freq` + `ram`: 正常完了（`cached=1024`, `decode=27.32 tok/s`）
- 3GPU (`0,1,2`) + 全追加機能無効: 正常完了（`decode=24.97 tok/s`）
- ライブ `shelf-server`（再ステージ済み、上記推奨オプトイン指定、ポート `18092`）: `/health` ready、Greedy 日本語・温度付き英語ともに `finish: stop`
- ゼロコメントチェック（追加行）: 違反 0 件
- 未検証: `verify_mini_oracle.py` / `verify_parts12_mini.py` はワークスペース内に不在のため未実施。
