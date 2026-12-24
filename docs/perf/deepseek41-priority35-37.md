# DeepSeek-V4.1-Flash-1214 優先度35〜37 性能・精度・連続稼働測定記録

- 実施日: 2026-12-24
- 比較基準: `a686af90`（`feat/deepseek41`、優先度1〜34を含む）
- 対象構成:
  - 2GPU: `--device 0,1`, `--preset balanced`（`M=256`, `ext=1`, `cost`, `fixed`, `--no-ngram`, `max_seq_len=131072`）
  - 3GPU: `--device 0,1,2`, `--preset balanced`（`M=0`, `ext=0`, `auto`, `auto`, `--ngram`, `max_seq_len=131072`）
- 既定値維持: `--index-prefill-wmma 0`、`--host-expert-advise off`、`--host-expert-willneed-mib 4096`（既存プリセット・モデル・プロファイルは未変更）
- 別管理ファイル: ワークスペース直下の `start_deepseek41_server.sh` および `README.md` は `shelf` Git 管理外

## 優先度35：HTTP 連続稼働・回帰判定ツール（`soak.py`）

- 追加ファイル:
  - [`tools/deepseek41/soak.py`](../../tools/deepseek41/soak.py)（接続モード／専用子プロセス起動モード、SSE 分離計測、意図的切断と復旧確認、`/proc`・`rocm-smi` 低頻度採取、PID 変化検出、ベースライン自動比較）
  - [`tests/unit/test_deepseek41_soak.py`](../../tests/unit/test_deepseek41_soak.py)
  - [`docs/user/deepseek41_soak.md`](../user/deepseek41_soak.md)
- 修正した不具合（実機検証中に検出）:
  - `soak.py` が `shell=True` の子プロセスを `proc.terminate()` でのみ終了していたため、1回目の `g012_nomon` 起動時に残留した `shelf-compute` により `hipMalloc` OOM が発生。`start_new_session=True` と `os.killpg`（`SIGTERM` → `SIGKILL`）および `server.log` クローズへ修正済み。

### 実機 HTTP 連続稼働結果（`balanced` プリセット、`workload_sha=fa46e3d5665c019c`）

| 試行 | 構成・監視 | 要求数（ok / 意図切断 / 障害） | 時間 (s) | `anchor_short` 中央値 TTFT / 完了 (ms) | `recovery_after_abort` 中央値 TTFT / 完了 (ms) | `thinking_short` 中央値 TTFT / 完了 (ms) | `compute` RSS 推移 / 匿名傾き | `minflt` / `majflt` / `read_bytes` |
|---|---|---|---:|---:|---:|---:|---|---|
| `g012_mon` | 3GPU (`0,1,2`), 監視あり | 21 + W1 (`18 / 3 / 0`) | 53.28 | `149.92 / 265.21` | `193.65 / 338.32` | `2960.83 / 3318.55` | `21.48 → 181.61 GiB` / `+2.20 MiB/sample` | `2,740,718 / 193,729 / 7.46 GiB` |
| `g012_nomon` | 3GPU (`0,1,2`), 監視なし | 14 + W1 (`12 / 2 / 0`) | 27.25 | `138.26 / 268.58` | `275.51 / 414.30` | `2951.49 / 3520.89` | 欠測（`--no-resource-sample`） | 欠測 |
| `g01_mon` | 2GPU (`0,1`), 監視あり | 14 + W1 (`12 / 2 / 0`) | 74.29 | `201.06 / 364.32` | `291.86 / 471.22` | `5470.47 / 6582.95` | `27.79 → 189.56 GiB` / `+2.62 MiB/sample` | `2,306,573 / 6,653,176 / 33.90 GiB` |

- `pid_changes=0`（全3試行）。
- `g012_mon` の意図的切断（`content_events=3` 時点）は3回すべて `492.8 / 405.36 / 433.12 ms` で切断成功し、直後の `recovery_after_abort` が全件完走。GPU VRAM は開始時 `31.75 / 31.74 / 31.84 GiB` → 終了時 `31.75 / 31.74 / 31.83 GiB` でリークなし。
- `g012_mon` の `compute_anon` は `6.50 → 6.55 GiB`（`+0.05 GiB`）、`g01_mon` も `6.34 → 6.37 GiB`（`+0.03 GiB`）とほぼ平坦。`VmRSS` の上昇は初回 `mmap` ページイン由来。
- 監視あり／なし比較（`g012_nomon` vs `g012_mon`、`--max-ttft-regression-pct 50 --max-total-regression-pct 50` にて `status: "pass"`）:
  - `anchor_short`: TTFT `-7.78%` / 完了 `+1.27%`
  - `cpp_code`: TTFT `-4.47%` / 完了 `-2.93%`
  - `en_tech`: TTFT `-8.93%` / 完了 `+3.46%`
  - `ja_chat`: TTFT `+1.51%` / 完了 `-11.99%`
  - `thinking_short`: TTFT `-0.32%` / 完了 `+6.10%`
  - `recovery_after_abort`: TTFT `+42.27%` / 完了 `+22.46%`（2標本のため揺らぎ含む）
- `g01_mon` は1周目に `majflt=6,653,176` / `read_bytes=33.90 GiB` の初回ページインが重なり `ja_chat=13250.5 ms`・`cpp_code=13552.84 ms` となったが、2周目は `ja_chat=3106.94 ms`・`cpp_code=3668.87 ms` まで短縮（`rocm-smi` のカード順は `card0=0.06`, `card1=31.50`, `card2=31.66 → 31.70 GiB` で HIP 論理順 `0,1` と対応が異なる点に注意）。
- `soak.py` がシェルラッパ PID を `server_pid` とするため、`server_rss` / `server_anon` の傾きは `0.0`（`shelf-server` 本体の子 PID 分離追跡は未対応）。
- 終了後の `pgrep` および `rocm-smi` で残留プロセスなし・全3GPU の VRAM 解放を確認済み。

## 優先度36：超長文 Prefill Indexer の WMMA 幅拡張（`--index-prefill-wmma 0|1`）

### 36A 実タイル幅（`b_toks`）分布（Score 予算 32 MiB）

| 入力長 | `1–8` | `9–15` | `16–31` | `32+` | スカラーフォールバック比率 |
|---|---:|---:|---:|---:|---:|
| `64K` (`65,536`) | 67 (3.6%) | 0 (0.0%) | — | 1,792 | 3.6% |
| `128K` (`130,560`) | 128 (1.8%) | 15 (0.2%) | 20 | 6,860 | 2.0% |
| `256K` (`261,632`) | 231 (0.8%) | 44 (0.2%) | 148 | 27,061 | 1.0% |
| `512K` (`523,776`) | 599 (0.5%) | 228 (0.2%) | 63,030 (57.5%) | 45,765 | 0.7% |
| **`1M` (`1,048,064`)** | **74,585 (16.8%)** | **184,785 (41.7%)** | — | — | **58.5%（末尾2048では 76.9%）** |

### 36A `--profile` 診断（ベースライン、`load=0.08`）

| 構成・入力 | `prefill` (ms) | `moe_cpu` (ms) | `attn` (ms) | `score` (ms / calls) | `cand` / `topk` / `sparse_attn` (ms) | `engram pf_wait` (ms) | `VmHWM` (GiB) | `majflt` / `read_bytes` | `vram_post` 空き (GiB) |
|---|---:|---:|---:|---|---:|---:|---:|---|---|
| 3GPU `64K` | 101,144.2 | 72,974.4 | 13,559.2 | `1,037.8 / 1,859` | `93.5 / 230.2 / 5,491.2` | 0.02 (`direct=1,020,300`, `fb=0`) | 203.6 | `151,706 / 72.54 GiB` | `0.05 / 0.23 / 0.21` |
| 2GPU `64K` | 117,531.9 | 89,184.0 | 13,154.9 | `1,036.0 / 1,859` | `23.2 / 229.8 / 5,219.8` | 0.03 (`direct=1,020,300`, `fb=0`) | 235.5 | `114,752 / 77.24 GiB` | `0.31 / 0.47` |
| 3GPU `128K` | 197,093.6 | 143,498.1 | 28,600.9 | `3,567.1 / 7,023` | `139.3 / 938.8 / 10,536.1` | 0.06 (`direct=1,969,838`, `fb=0`) | 208.0 | `136,665 / 81.98 GiB` | `0.05 / 0.23 / 0.21` |

### 36B `1M` Indexer 幅別マイクロベンチ（`comp_len=1,048,576`, `v41` FP4, 追加VRAM 0 B）

| `tokens` | 変更前 (ms) | `--index-prefill-wmma 1` (ms) | 高速化倍率 |
|---:|---:|---:|---:|
| `1` | 3.589 | 0.433 | **8.28×** |
| `8` | 28.174 | 0.703 | **40.09×** |
| `9` | 32.474 | 1.116 | **29.09×** |
| `12` | 43.270 | 1.191 | **36.34×** |
| `15` | 53.959 | 1.387 | **38.92×** |
| `16`（対照） | 1.361 | 1.360 | `1.00×` |

- `test_deepseek41` に `test_p36_index_prefill_wmma_parity` を追加し、幅 `1/7/8/9/12/15/16/17/31/32/33`、`comp_len` `0/1/511/512/513`、`v41`/BF16、候補マスク有無、非整列 K で一致を確認済み。

## 優先度37：CPU Expert ページフォルト解析と `madvise` 助言（`--host-expert-advise off|seq|willneed`）

- 37A シャード同居監査: `layers.1.engram.embed.weight`（`model-00047-of-00048.safetensors`）と `layers.14.engram.embed.weight`（`model-00048-of-00048.safetensors`）はいずれも `experts=0`（各 6 Engram テンソル）。`advise_shard_dontneed` が本体・DSpark Expert を巻き込む事実は確認されなかったため、破棄抑制は実施せず。
- 修正した不具合: `Checkpoint` のムーブコンストラクタ／代入演算子で `host_advise_experts_` / `host_advise_bytes_` がコピー漏れしており、4-way 行列測定時のログに `host_advise=` が出力されていなかった（`madvise` 自体は実行済み）。修正・再ビルド後に 2層スモーク試験（`--host-expert-advise willneed --host-expert-willneed-mib 512 --gpu-experts 4`）で以下を確認:
  - `deepseek41: loaded 2 layers in 1.69s gpu0=1.11GiB(8exp) host_advise=willneed(28exp,0.49GiB)`

## 4-way 組み合わせ比較（`eval_64k`、通常速度・`--profile` なし）

| 構成 | 条件 | ロード (s) | Prefill (ms) | Wall (s) | `VmHWM` (GiB) | `majflt` | `read_bytes` (GiB) | 出力トークン / `gen_sha16` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 3GPU | `base` | 42.12 | 96,463.6 | 151.1 | 198.75 | 24,532 | 64.55 | 1 / `5c5b3afa89dd7adb` |
| 3GPU | `p36` | 42.09 | **95,394.7 (-1.1%)** | **150.1** | 198.98 | 9,778 | 67.62 | 1 / `5c5b3afa89dd7adb` |
| 3GPU | `p37_seq` | 44.51 | 95,542.1 | 152.6 | 198.54 | 7,237 | 73.41 | 1 / `5c5b3afa89dd7adb` |
| 3GPU | `p37_will` | 44.27 | 95,958.0 | 152.9 | 198.83 | 6,896 | 75.87 | 1 / `5c5b3afa89dd7adb` |
| 3GPU | `both` | 44.56 | **95,432.6 (-1.1%)** | 153.1 | 198.94 | 6,788 | 欠測（※1） | 1 / `5c5b3afa89dd7adb` |
| 2GPU | `base` | 34.54 | 117,845.5 | 166.1 | 230.01 | 104,197 | 79.85 | 1 / `5c5b3afa89dd7adb` |
| 2GPU | `p36` | 30.75 | **115,536.3 (-2.0%)** | 162.6（※2） | 231.22 | 16,718 | 58.46 | 64 / `a97be68ff7a9a74a`（※2） |
| 2GPU | `p37_seq` | 39.09 | 118,702.4 | 171.6 | 229.80 | 152,158 | 75.02 | 1 / `5c5b3afa89dd7adb` |
| 2GPU | `p37_will` | 32.47 | 116,921.4 | 165.6（※2） | 231.73 | 85,441 | 71.16 | 64 / `47d1b3faa189d8ec`（※2） |
| 2GPU | `both` | 29.97 | **115,469.3 (-2.0%)** | **159.4** | 229.89 | 8,355 | 55.64 | 1 / `5c5b3afa89dd7adb` |

- ※1 `g012_both` はプロセス終了直前の `/proc/pid/io` が `0.0`（欠測）。
- ※2 `g01_p36` と `g01_p37_will` は動的昇格を含む実行で 64 tok 生成となったため、`gen_sha16` および `wall_s` は 1 tok 試行と直接比較せず、`prefill` 時間と下記決定論検証を正とする。

### 決定論一致検証（`tune_4k`, `--stream-prefill 0 --no-dynamic-cache`, 3GPU, 64 tok）

| 条件 | Prefill (ms) | Decode (ms / tok/s) | `gen_sha16` |
|---|---:|---:|---|
| `det_base` | 16,235.6 | `2,940.1 / 21.43` | **`193757277287f1c0`** |
| `det_p36` | 15,331.1 | `2,040.1 / 30.88` | **`193757277287f1c0`** |
| `det_p37_seq` | 15,387.7 | `2,022.3 / 31.15` | **`193757277287f1c0`** |
| `det_p37_will` | 15,263.1 | `2,026.1 / 31.09` | **`193757277287f1c0`** |

## 検証テスト結果

- `cmake --build shelf/build --target shelf-compute test_deepseek41 -j 8`: 成功（既存の未使用変数警告 `I` at `executor.cpp:3385` のみ）
- `ctest --test-dir shelf/build -R '^test_deepseek41$' --output-on-failure`: **1/1 PASS (`2.69 s`)**
- `test_server_deepseek41.py` + `test_deepseek41_soak.py`: **17/17 OK (`1.388 s`)**（新規3引数の転送・値域・他モデル拒否を含む）
- 差分ゼロコメント確認（`*.h`, `*.cpp`, `*.hip`）: **`ZERO_COMMENTS_OK`**
