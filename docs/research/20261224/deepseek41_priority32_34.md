# DeepSeek-V4.1-Flash-1214 優先度32〜34 採否判断・制約記録

- 実施日: 2026-12-24
- 基準コミット: `64ac5d9b`（`feat/deepseek41`、優先度1〜31を含む）
- 測定正本: [deepseek41-priority32-34.md](../../perf/deepseek41-priority32-34.md)
- 管理境界: `start_deepseek41_server.sh` およびルート `README.md` は `shelf` Git 管理外のため、配布時は別途同期する。

## 採否判断

| 施策 | 機能・既定値 | 採否 | 根拠 |
|---|---|---|---|
| **32: 起動プリセット** | `--preset auto\|balanced\|long-context`、`--dry-run`（未指定時は従来動作） | **採用** | 単一情報源（`shelf_server.py`）に集約し、`--dry-run`・環境変数/CLI優先順位・異常構成拒否・13/13 サーバー試験・実 HTTP 疎通まで確認。`long-context` は実証済み上限（2GPU=`262144` / 3GPU=`524288`）に設定。 |
| **33: 協調制御** | `--policy-coordination 0\|1`（既定 `0`） | **機能採用（既定 `0`・プリセット自動採用見送り）** | 7要求連続列で 3GPU `45.80 → 43.68s (-4.6% vs indep, -6.2% vs base)`、2GPU `95.58 → 82.03s (-14.2% vs indep, -36.2% vs base)` と最良だったが、単発試行のため既定無効を維持しオプトインで提供。 |
| **34: 256K / 512K / 1M** | 既存 `v41` KV + 32 MiB Index Score 予算 | **256K/512K 実用確認・1M はロード+128K入力まで確認** | 2GPU・3GPU とも `1M` までロード成功（GPU0 減少は `128K` 比 `-45 exp`）。実入力 Needle 検索は 2GPU `256K` (`p50`)・3GPU `256K` (`p0/p50/p100`)・3GPU `512K` (`p50`, 523,776 tok)・3GPU `1M` 上限下 `128K` (`p50`) の全件で `305746-OS` 正答。1トークン超過も `context_length_exceeded` で拒否。 |

## 制約・今後の候補

- `1,048,064` トークン全長入力は単発で約 30 分を要するため未測定。`long-context` プリセットの既定には含めない。
- `2GPU 512K` 全長入力、`256K` の `p25`/`p75` 位置、5回反復中央値は未測定。
- `ops.hip` の `launch_index_score` は `9 <= tokens <= 15` の場合に非 WMMA 経路へ落ちるため、中間長での Prefill 最適化余地がある。
- `executor.cpp:3384` の既存 `-Wunused-variable`（`I`）はスコープ外のため維持。
