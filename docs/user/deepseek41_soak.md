# DeepSeek-V4.1 HTTP 連続稼働・回帰試験ツール (`soak.py`)

[`tools/deepseek41/soak.py`](../../tools/deepseek41/soak.py) は、DeepSeek-V4.1-Flash-1214 向け `shelf-server` の長時間連続稼働（SSE ストリーミング・意図的切断・復旧・資源推移）と、ベースライン比較による性能回帰判定を自動化するツールです。

## 主な使い方

### 1. 専用サーバーを起動して短時間動作確認

```bash
python3 shelf/tools/deepseek41/soak.py \
  --start-cmd "./start_deepseek41_server.sh --preset balanced --device 0,1,2 --port 18081" \
  --url http://127.0.0.1:18081 \
  --devices 0,1,2 \
  --preset balanced \
  --warmup 1 \
  --requests 14 \
  --out-dir out/soak_3gpu_base
```

### 2. 既存 HTTP サーバーへ接続して 1 時間連続試験

```bash
python3 shelf/tools/deepseek41/soak.py \
  --url http://127.0.0.1:8080 \
  --devices 0,1,2 \
  --preset balanced \
  --duration-s 3600 \
  --ttft-timeout 1800 \
  --idle-timeout 120 \
  --total-timeout 2400 \
  --out-dir out/soak_3gpu_1h
```

### 3. ベースラインとの回帰判定

```bash
python3 shelf/tools/deepseek41/soak.py \
  --url http://127.0.0.1:8080 \
  --devices 0,1,2 \
  --preset balanced \
  --requests 21 \
  --baseline out/soak_3gpu_base/summary.json \
  --max-ttft-regression-pct 15 \
  --max-total-regression-pct 15 \
  --min-samples 3 \
  --out-dir out/soak_3gpu_cand
```

- `devices`・`preset`・`workload_sha` が一致しない場合は `status: "incompatible"` で終了コード `1` を返します。
- 標本数が `--min-samples` 未満または欠落ラベルがある場合は `inconclusive` と表示します。
- 異常終了・HTTP エラー・compute PID 変化・閾値超過時は終了コード `1` で終了します。

## 出力ファイル

- `records.jsonl`: 1要求1行の記録（HTTP状態、`first_event_ms` / `first_reasoning_ms` / `first_content_ms` / `total_ms`、サーバー確定トークン数、意図的切断フラグ、`minflt` / `majflt` / `read_bytes` 差分）。プロンプト本文・認証情報・生成全文は含めません。
- `resources.jsonl`: 低頻度の資源サンプル（server/compute PID、RSS・匿名/ファイルメモリ、スレッド数、FD数、`rocm-smi` GPU VRAM、`MemAvailable`、swap、PSI）。
- `summary.json`: ラベル別中央値・最小・最大・p95（件数付き）、メモリ傾き（MiB/サンプル）、ベースライン比較結果。

## 単体テスト（モック・GPU 不要）

```bash
python3 -m unittest shelf/tests/unit/test_deepseek41_soak.py
```

## 監視負荷の切り分け

`--no-resource-sample` を指定すると `/proc`・`rocm-smi` 採取を完全に省略でき、監視あり／なしの比較ができます。
