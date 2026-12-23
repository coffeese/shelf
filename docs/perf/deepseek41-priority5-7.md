# DeepSeek-V4.1-Flash-1214 優先度5〜7 性能測定記録（3GPU / R9700 × 3）

- 実施日: 2026-12-23
- ベース HEAD: `3b57435e`（`feat/deepseek41`、優先度1〜4 `f4e7a5b8`、3GPU最適化 `adfcc7ba` を保持）
- 環境: AMD Radeon AI PRO R9700 32 GiB (`gfx1201`) × 3、EPYC 7532、CPU 32スレッド指定、全40層、`v41` KV、上限 131072、チャンク 2048、Engram 有効、INT8 LM Head、HIP Graph、Stream Prefill、動的キャッシュ、DSpark、N-gram 有効、`--prefix-cache 0`（比較時）
- ビルド設定: `shelf/build`（Release、`-O3 -DNDEBUG --offload-arch=gfx1201`、`clang++` ROCm 10.2）
- 入力識別子（SHA-256 先頭16文字、本文は含めない）:
  - 生成: `gen_ja`（82 tok, `111ea57cac801885`）、`gen_cpp`（62 tok, `db4939af7ea8fcf3`）、`gen_en_cont`（65 tok, `8404abb9ebbb9f65`）※初期 `gen_en`（68 tok, `03f06301b8dda657`）は `EOS=1` で早期終了したため完走する `gen_en_cont` に差し替えて全条件で測定
  - Prefill: `prefill_1024`（1024 tok, `057fdfc1cee6e6af`）、`prefill_4096`（4096 tok, `abad3f6114e83db5`）、`prefill_17408`（17408 tok, `232865c32839e484`）、`prefill_4097`（4097 tok, `a3e2658eeb0beaf3`）
  - 優先度7 収集用（評価用と分離）: `collect_ja`（55 tok, `4450ad45d257cd37`）、`collect_cpp`（43 tok, `aa9d1b10acf5c4a2`）、`collect_en_cont`（65 tok, `5613b9e04230ae9d`）、`collect_long`（4096 tok, `cbed821fe79a2f9c`）
  - 優先度7 評価用（収集用と分離）: `eval_long_4096`（4069 tok, `f8b062027d8793c4`）＋ `gen_ja` / `gen_cpp` / `gen_en_cont`
- 反復手順: 各プロセスでウォームアップ1回後に3回計測し、中央値と最小〜最大範囲を記録。モデルロード時間は除外。通常計測と `--profile` 診断は分離。
- 品質基準: 公式1214 24×480 NLL（11,496 tok、参考値 `nll-ref-1214.json` = `0.693133`）

## 総合サマリー

| 段階・設定 | 本体/DSpark常駐数 | 4K/17K tok/s | ja/cpp/en tok/s | 提案/採択 (`diag`) | D2H量/同期回数 (`diag`) | GPU待ちms (`diag`) | NLL | 判定 |
|---|---|---|---|---|---|---|---|---|
| 変更前（`N=0`, `argmax=0`, 既定プロファイル） | 4845 / 0 | 842.5 / 770.7 | 36.84 / 46.03 / 36.35 | ja:70/101 cpp:85/149 | ja:163.4MB/215 cpp:179.4MB/198 | ja:782.9 cpp:381.4 | 0.689163 | 基準（既定維持） |
| 5 選定値（`N=96`, `argmax=0`, 既定プロファイル） | 4557 / 288 | 856.7 / 752.5 | 41.34 / 41.37 / 38.46 | ja:70/106 cpp:84/113 | ja:166.0MB/215 cpp:156.7MB/190 | ja:840.8 cpp:343.3 | — | 生成重視候補（`GM=1.378x`） |
| 6A/6B（`N=96`, `argmax=1`, `stream_prefill=0` 比較） | 4557 / 288 | — | — | ja:72/112 cpp:83/134 en:66/102 | ja:2.59MB/213 cpp:1.55MB/205 en:3.62MB/224 | — | — | 転送量-98〜99%、`draft_ms` -5.4〜-5.7%、既定化保留 |
| 6A/6B（`N=96`, `argmax=2`, `stream_prefill=0` 比較） | 4557 / 288 | — | — | ja:72/112 cpp:84/131 en:66/102 | ja:2.59MB/111 cpp:1.55MB/86 en:3.62MB/123 | — | — | 同期半減だが早期打切多く `draft_ms` 悪化 |
| 7 相互作用確認（`recol_a05`, `N=0`, `argmax=1`） | 4845 / 0 | 935.1 / 835.3 | 43.68 / 34.44 / 35.55 | — | — | — | — | Prefill 最良候補 |
| 7 最終候補（`recol_a05`, `N=96`, `argmax=1`） | 4557 / 288 | 907.9 / 796.6 | 41.83 / 40.89 / 32.90 | — | — | — | 0.691037 | オプトイン（既定維持） |

## 優先度5: DSpark 常駐数スイープ（既定プロファイル、3GPU）

全条件で `gpu0=31.78/31.86 GiB (free=0.08 GiB)`、`gpu1=31.63/31.86 GiB (free=0.23 GiB)`、`gpu2=31.64/31.86 GiB (free=0.22 GiB)`（`no_spec` のみ `gpu0=31.76 GiB`）。OOM なし。

| 条件 | 本体 / DSpark | ja (med [min,max]) | cpp (med [min,max]) | en (vals/med) | 対 `no_spec` GM | 対 `n0` GM | 1K / 4K / 17K tok/s | `draft_ms` (ja / cpp) | DSpark CPU fallback (ja) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `no_spec` | 4883 / 0 | 28.80 [28.46, 29.87] | 28.71 [28.40, 30.80] | 30.42 [29.66, 30.60] | 1.000x | 0.742x | 648.7 / 869.2 / 766.8 | — | — |
| `n0_no_ngram` | 4845 / 0 | 38.94 [37.94, 45.03] | 39.67 [28.87, 44.80] | 37.08 [33.74, 37.49] | 1.316x | 0.976x | 642.0 / 866.6 / 763.7 | 500.6 / 305.0 ms | 2520/2520 (100%) |
| `n0` | 4845 / 0 | 36.84 [28.94, 40.01] | 46.03 [32.06, 46.06] | 36.35 [32.06, 37.77] | 1.348x | 1.000x | 646.4 / 842.5 / 770.7 | 1304.4 / 524.1 ms | 2565/2565 (100%) |
| `n32` | 4749 / 96 | 40.30 [35.30, 40.61] | 38.00 [30.48, 47.35] | 37.29 [35.24, 38.22] | 1.314x | 0.975x | 623.3 / 878.7 / 770.9 | 533.1 / 439.0 ms | 1922/2430 (79.1%) |
| `n64` | 4653 / 192 | 38.06 [37.57, 38.71] | 43.05 [38.74, 48.49] | 37.26 [34.60, 39.49] | 1.344x | 0.997x | 634.7 / 870.9 / 762.6 | 715.6 / 440.0 ms | 1636/2970 (55.1%) |
| `n96` | 4557 / 288 | 41.34 [38.12, 41.42] | 41.37 [41.35, 50.32] | 38.46 [35.72, 39.25] | 1.378x | 1.022x | 624.4 / 856.7 / 752.5 | 382.2 / 325.5 ms | 837/2565 (32.6%) |
| `n128` | 4461 / 384 | 42.61 [35.02, 43.23] | 41.39 [37.06, 42.84] | 37.27 [32.67, 39.37] | 1.377x | 1.022x | 615.0 / 854.0 / 745.7 | 358.5 / 327.2 ms | 0/2430 (0.0%) |

- 標準候補: `N=0`（1K/17K Prefill 低下ゼロ、既定維持）
- 生成重視候補: `N=96`（3言語幾何平均 `1.378x`、`17K` 代償 `-2.4%`）または `N=128`（`ja=42.61` 最高、DSpark CPU fallback 0%、`17K` 代償 `-3.2%`）
- `n128_no_ngram`（英語）: `37.97 tok/s` `[36.31, 39.81]`

## 優先度6: Greedy GPU Argmax（`N=96` 固定）

- 決定論的一致検証（`--stream-prefill 0 --no-dynamic-cache`、128 tok × 3言語）: `m0 == m0b == m1 == m2` 完全一致（全出力ID・終了理由）。
- 境界条件検証（`--no-dynamic-cache`）: `edge_conf0`（`--dspark-conf-threshold 0.0`）`m0 == m1 == m2` 完全一致、`edge_one`（`--max-new-tokens 1`）`m0 == m1 == m2` 完全一致、`edge_conf99`（`0.99`）`m0 == m1` 完全一致。
- 速度比較（動的キャッシュ有効、2プロセス×3回 = 各6回中央値）:
  - `mode 0`: `ja=37.47 [36.08, 47.85]` / `cpp=40.02 [34.22, 42.59]` / `en=31.56 [25.88, 32.26]`
  - `mode 1`（6A + 6B 行ごと同期）: `ja=42.70 [37.39, 43.90]` / `cpp=39.32 [36.83, 47.28]` / `en=29.77 [20.02, 33.98]`
  - `mode 2`（6A + 6B デバイス gather 一括同期）: `ja=40.49 [33.98, 45.79]` / `cpp=44.75 [40.86, 51.07]` / `en=31.24 [26.72, 32.81]`
- `spec_diag`（`--stream-prefill 0 --no-dynamic-cache`、全プロンプト同一出力）:
  - `mode 0`: `draft_ms` ja `374.1` / cpp `308.0` / en `423.3` ms、`logits_d2h_bytes` 168.1〜171.2 MB、`syncs` 200〜224
  - `mode 1`: `draft_ms` ja `352.6` (-5.7%) / cpp `291.5` (-5.4%) / en `399.9` (-5.5%) ms、`logits_d2h_bytes` 1.55〜3.62 MB (-98%)、`syncs` 205〜224
  - `mode 2`: `draft_ms` ja `386.2` (+3.2%) / cpp `298.7` (-3.0%) / en `440.6` (+4.1%) ms、`logits_d2h_bytes` 1.55〜3.62 MB (-98%)、`syncs` 86〜123 (-45〜57%)

## 優先度7: 本体 Expert 集計修正と 3GPU 配置比較（`N=96`, `--gpu-argmax 1`）

### 7A 照合

| 検証ケース | `tokens.prefill` | `tokens.decode` (`decode_only` + `verify`) | 全40層ルート総数一致 |
|---|---:|---:|---|
| `check_4097.json`（4097 tok, chunk=2048） | 4097 | 0 (`0 + 0`) | 24,582 = 4097 × 6（完全一致） |
| `check_prefix.json`（1024 復元後 4096） | 4096 | 0 (`0 + 0`) | 24,576 = 4096 × 6（完全一致、再計上なし） |
| `recollected_profile_v2.json`（4入力収集） | 4259 | 651 (`26 + 625`) | 完全一致 |

### 7B 配置比較（未使用評価入力）

| プロファイル・α | 初期 `gpu_hit` (ja/cpp/en/long4k) | 動的 `gpu_hit` (ja/cpp/en/long4k) | `speed decode` ja/cpp/en (med tok/s) | `eval_long_4069` (med tok/s) | GPU別ルート比率 (`long4k` static) |
|---|---|---|---|---:|---|
| `default_prof`（既定） | 77.6 / 74.4 / 37.8 / 52.4% | 84.2 / 84.3 / 59.7 / 60.9% | 38.93 / 37.26 / 32.13 | 654.3 | 28.9% : 39.4% : 31.7% |
| `recol_raw`（生合算） | 61.8 / 56.1 / 73.2 / 76.5% | 75.1 / 69.1 / 71.3 / 68.8% | 40.91 / 33.24 / 34.13 | 736.6 | 26.8% : 39.7% : 33.5% |
| `recol_a03`（α=0.3） | 68.1 / 63.3 / 71.9 / 75.2% | 78.1 / 66.7 / 74.6 / 68.9% | 38.21 / 33.98 / 36.82 | 726.9 | 27.9% : 39.2% : 32.9% |
| `recol_a05`（α=0.5） | 67.7 / 65.4 / 71.0 / 73.3% | 78.8 / 68.6 / 74.5 / 67.9% | 42.24 / 44.97 / 32.98 | 708.7 | 29.3% : 37.1% : 33.5% |
| `recol_a07`（α=0.7） | 70.2 / 74.4 / 68.4 / 70.8% | 81.1 / 84.2 / 67.9 / 65.7% | 42.63 / 38.12 / 32.14 | 709.4 | 27.8% : 39.0% : 33.2% |

GPU 常駐枠比率（`N=96`）は `1275 : 1779 : 1503` = `28.0% : 39.0% : 33.0%`。実処理ルート比率は ±2pt 以内で均衡。

### 相互作用確認（`recol_a05`, `--gpu-argmax 1`）

| `N` | ja (med [min,max]) | cpp (med [min,max]) | en (med [min,max]) | 4K / 17K Prefill (med tok/s) |
|---:|---|---|---|---:|
| 0 | 43.68 [37.83, 43.86] | 34.44 [33.35, 37.86] | 35.55 [28.59, 42.52] | 935.1 / 835.3 |
| 96 | 41.83 [36.72, 43.90] | 40.89 [39.58, 46.29] | 32.90 [28.52, 33.77] | 907.9 / 796.6 |
| 128 | 38.31 [34.37, 38.99] | 37.83 [32.41, 40.86] | 32.08 [29.56, 33.10] | 899.7 / 803.4 |

## 再現コマンド

```bash
cmake --build shelf/build --target shelf-compute test_deepseek41 -j 8
ctest --test-dir shelf/build -R '^test_deepseek41$' --output-on-failure
uv run --with aiohttp --with transformers --with 'tokenizers<1' --with jinja2 \
  python3 -m unittest shelf/tests/unit/test_server_deepseek41.py -v
DSPARK_GPU_EXPERTS=64 ./start_deepseek41_server.sh --dry-run
```

## 検証結果

- CTest `test_deepseek41`: 1/1 Passed（2.44 sec、GPU Argmax / `gather_bf16_row_from_ptr` / `--expert-profile-alpha` テストを含む）
- `test_server_deepseek41.py`: 6/6 OK（0.007 sec）
- 2GPU (`0,1`) 起動・生成（`--prefix-cache 1 --gpu-argmax 1`）: `gpu0=30.38GiB(1275exp) gpu1=31.15GiB(1779exp)`、`decode=32 tok (19.07 tok/s)` 正常完了
- 3GPU (`0,1,2`) 既定起動・生成（`--prefix-cache 1`）: `gpu0=30.38GiB(1275exp) gpu1=31.15GiB(1779exp) gpu2=31.36GiB(1791exp)`、`decode=32 tok (31.97 tok/s)` 正常完了
- ライブ `shelf-server`（`DSPARK_GPU_EXPERTS=64 ./start_deepseek41_server.sh`、ポート `18091`）: `/health` ready、Greedy 日本語および温度付き英語（`temperature=0.7, top_p=0.9`）ともに `finish: stop` で正常応答
- ゼロコメントチェック（追加行）: 違反 0 件

## 未検証・保留事項

- `verify_mini_oracle.py` および `verify_parts12_mini.py` は現在のワークスペース内にスクリプトが存在しないため未実行。
- 既定値（`DSPARK_GPU_EXPERTS=0`、`gpu_argmax_mode=0`、`deepseek41-1214-expert-profile.json`）は未変更。
- `shelf-server` の `--dry-run` とライブ試験では既存の `start_deepseek41_server.sh` および `shelf/build/shelf-compute` を使用。
