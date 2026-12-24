# DeepSeek-V4.1-Flash-1214 優先度35〜37 採否判断・未検証範囲・再現手順

- 実施日: 2026-12-24
- 基準コミット: `a686af90`（`feat/deepseek41`、優先度1〜34を含む）
- 測定正本: [deepseek41-priority35-37.md](../../perf/deepseek41-priority35-37.md)
- 利用者向け手順: [deepseek41_soak.md](../../user/deepseek41_soak.md)
- 管理境界: ワークスペース直下の `start_deepseek41_server.sh` および `README.md` は `shelf` Git 管理外。

## 採否判断

| 施策 | 機能・既定値 | 採否 | 根拠 |
|---|---|---|---|
| **35: 連続稼働・回帰ツール** | `shelf/tools/deepseek41/soak.py`、モック試験、手順書 | **採用** | 3GPU（監視あり21 req / なし14 req）および 2GPU（監視あり14 req）で `failed=0`, `pid_changes=0`, 意図的切断と直後復旧、VRAM 横ばい、匿名メモリ傾き平坦（`+2.20 / +2.62 MiB/sample`）を実機確認。終了時のプロセスグループ後片付け不具合も修正済み。 |
| **36: Prefill Indexer WMMA 幅拡張** | `--index-prefill-wmma 0\|1`（既定 `0`） | **採用（オプトイン・既定 `0` 維持）** | 追加 VRAM 0 B で、`1M` 時に全体の 58.5%（末尾2048で 76.9%）を占める `tok=1..15` スカラーフォールバックを `8.28×〜40.09×` 高速化。`64K` 実入力でも 3GPU `-1.1%` / 2GPU `-2.0%`、決定論 `gen_sha16` は完全一致（`193757277287f1c0`）。 |
| **37: CPU Expert `madvise` 助言** | `--host-expert-advise off\|seq\|willneed`（既定 `off`）、`--host-expert-willneed-mib M`（既定 `4096`） | **オプトイン維持（既定 `off`・プリセット非採用）** | `advise_shard_dontneed` の対象シャードには Expert が同居しておらず（`experts=0`）、`VmHWM` は不変（3GPU `~199 GiB` / 2GPU `~230 GiB`）。`majflt` 低減は OS ページキャッシュ温暖化の影響が大きく、ロード時間が `+2.2〜2.4s` 伸びるケースがあるため既定無効を維持。 |

## 未検証範囲・制約

- 各 GPU 構成での **1時間連続稼働試験**（今回は 2GPU `74.3s` / 3GPU `53.3s` + `27.3s` の疎通・切断・復旧確認）。
- **1,048,064 トークン全長 Prefill**（今回はタイル幅シミュレーション＋実カーネル `comp_len=1M` マイクロベンチまで）。
- 主要条件の **5回反復中央値**、長文 Prefill 途中のクライアント切断、`256K` / `512K` 実入力での `--index-prefill-wmma 1` 比較。
- `soak.py` は `start-cmd` にシェルラッパを使う場合、ラッパ PID を `server_pid` として扱うため `server_rss` / `server_anon` が `0.0` となる（`shelf-compute` 側のメモリ監視は正常動作）。
- `g012_both` の `/proc/pid/io` 読込量欠測（終了直前に `0.0`）、および `g01_p36` / `g01_p37_will` の 64 tok 生成差は測定記録に明記済み。

## 再現・連続稼働試験・戻し手順

### 単体テスト（GPU 不要）

```bash
python3 -m unittest shelf/tests/unit/test_server_deepseek41.py shelf/tests/unit/test_deepseek41_soak.py
ctest --test-dir shelf/build -R '^test_deepseek41$' --output-on-failure
```

### 連続稼働試験の起動例

```bash
python3 shelf/tools/deepseek41/soak.py \
  --url http://127.0.0.1:18083 \
  --start-cmd "./start_deepseek41_server.sh --preset balanced --device 0,1,2 --port 18083" \
  --devices 0,1,2 --preset balanced \
  --requests 21 --warmup 1 \
  --out-dir out/soak_3gpu
```

### 従来設定への戻し手順

- すべての新規オプションは既定無効（`--index-prefill-wmma 0`、`--host-expert-advise off`）のため、引数を外すだけで `a686af90`（優先度32〜34）と同一動作に戻る。
- `--index-prefill-wmma 1` を試して戻したい場合は `--index-prefill-wmma 0` または引数削除を行う。
- `--host-expert-advise seq|willneed` を戻したい場合は `--host-expert-advise off` または引数削除を行う。
