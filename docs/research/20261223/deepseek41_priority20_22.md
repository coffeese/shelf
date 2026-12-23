# DeepSeek-V4.1-Flash-1214 優先度20〜22 採否判断と調査記録

- 実施日: 2026-12-23
- 比較基準: `3b127746`＋優先度17〜19の変更保持状態
- 実測詳細: [deepseek41-priority20-22.md](../../perf/deepseek41-priority20-22.md)

## 引き渡し総合表

| 条件 | TTFT / 要求全体 ms | 保存/復元 MiB | RAM/VRAM | 64K 後の追加入力 tok/s | ja / cpp / en 確定 tok/s | 出力・確率差 | 採否 |
|---|---|---|---|---|---|---|---|
| 変更前 (`0,0,0`) | `b64_A`: `1,236.8 / 3,070.1` | 128K `239.3 / 119.2` MB | `909.0 MB` 論理 / `31.78 GiB` | `b64_A`: `435.4` | `t=0.7`: `42.10 / 38.83 / 21.52` | 基準 | 基準 |
| **20 のみ (`pc_mode=1`)** | `l128_p512`: `1,177.7→1,040.6` (`res 9.20→1.79 ms`) | **`7.19 / 3.11 MB` (-97%)** | **`185.3 MB` (-79.6%)** / 追加0B | `b64_A1`: `463.8` (`b64_B`: `485.0`) | — | 決定的 **7/7 EXACT** | **採用（推奨）** |
| **21 のみ (`sparse_opt=1`)** | 128K `attn`: `29,997.9→28,449.7 ms` | — | 追加0B（常駐数不変） | 128K `topk -46.5%` / `score -17.1%` | — | **`max_abs=0.00000000`** | **採用（推奨）** |
| **22 のみ (`sampling_opt=1`)** | `samp_ms`: `84.2→37.2 ms` (-55.8%) | `draft_logits` `-50 MB`/req | 追加0B | — | `t=0.7`: `41.16 / 38.97 / 25.81` | `max_emp_err=0.00361` | **採用（推奨）** |
| **組み合わせ (`1,1,1`)** | `b64_A`: `1,089.5 / 2,971.8` (`res 1.56 ms`) | **`3.10 MB` H2D (-95%)** | **`99.3 / 413.9 MB` (4.2倍)** / 追加0B | `b64_A`: `477.0` | `mt/b64 t=0.7`: `27.7 / 67.5–75.6` | HTTP/2GPU/全テスト OK | **推奨オプトイン** |

## 各優先度の採否判断

### 優先度20：Prefix Cache 差分ページ共有＋GPU 世代再利用（**採用・既定 `0` 維持**）

- `KvPage`（256圧縮行単位）の不変ページ `std::shared_ptr` 共有、`page_refs_` による実メモリ1回計上（親の退避後も子ページ生存）、`entries_` の `shared_ptr` 化（参照無効化ゼロ）、および GPU0 側の `gpu_tokens_` / `gpu_kv_valid_len_` / `gpu_kv_clean_` 世代追跡による H2D・`hipMemset` 省略を実装。
- 64K 分岐・128K+512 で **H2D -95.0〜-97.4%、D2H -94.6〜-97.0%、復元時間 3.0〜5.1倍高速化、実ホスト RAM -79.6%（4.9倍省メモリ）** を達成し、完全決定的条件（`--stream-prefill 0 --no-dynamic-cache`）で境界 `2047/2048/2049`・`hint=2048`・`A→B→A` を含む **7/7 ビット完全一致** を確認した。

### 優先度21：長文 Sparse Attention 最適化（**採用・既定 `0` 維持**）

- `attn_diag:` のイベント計測により、128K では `index_score`（4.29 s, 3.4倍増）と `index_topk`（1.74 s, 4.5倍増・99.1% が `cache=nullptr`）が 2 次増加の主因であることを確認。
- 追加 VRAM 0 B で **8-wave 共有 K タイル LDS 展開（`index_score_wmma_shared_k_kernel`）** と **`float4` ベクトルロード＋`__syncthreads_or` 空チャンクスキップ（`index_topk_vec_kernel`）** を実装。
- 128K で **`index_topk` -46.5%（1.87倍）・`index_score` -17.1%・`attn` 合計 -1.55 s（-5.2%）**、64K で **`index_topk` -40.1%・`index_score` -19.0%** を達成。`p=10` 決定的比較で **`max_abs=0.00000000`**、単体テストでも非16B整列・奇数 `clen`・同値スコア・`-INFINITY` 多数を含め完全一致。
- なお `sparse_attn_v41_wmma_kernel` は既に二重バッファ付き WMMA で線形スケール（64K `5.20 s` → 128K `10.45 s`）しているため、追加変更は見送った。

### 優先度22：温度付き Sampling・投機検証（**採用・既定 `0` 維持**）

- `build_filtered_sparse_dist` を Draft `q` と Verify `p` の共通ヘルパーとして抽出し、切り捨て・正規化・昇順走査を統一。`SamplingScratch` の作業領域再利用、Draft `q(d)` と疎分布キャッシュによる `q` 全語彙再計算ゼロ化、`draft_logits`（512 KB/row）コピー廃止、棄却時の `O(|p|+|q|)` 疎残差合成を実装。
- `sampling_cpu_ms` は **84.2 ms → 37.2 ms（-55.8% / 2.26倍高速化）**、`draft_logits` コピーは要求あたり **46〜61 MB 削減**、`reject_ops` は `2.07M〜3.75M` → `189〜206K` へ劇的に減少。同一出力 SHA-256（`c5be556caa977332`）となった `en_t07_p09` では `21.52 → 25.81 tok/s`（**+19.9%**）。
- `ja_t07_p09` 5 seed の確定 `tok/s` 中央値が `42.10 → 41.16` となっている点は、Draft 側の走査順を `sample_logits` 順から `compute_filtered_probs` と同じ昇順 ID 順に統一したことでサンプリング列が変わり、DSpark 採択率の自然な揺らぎが入ったため。単体テストで全候補確率ビット一致・残差和・経験分布（`max_emp_err=0.00361`）を検証済み。
- CPU 側 Sampling 時間が `37 ms / 128 tok`（全体の約 1%）まで縮小したため、GPU 側 `top_k` / 採択カーネル化は費用対効果から保留した。

## 起動例

### 実運用推奨（優先度17〜22の公開オプション有効化）

```bash
./start_deepseek41_server.sh \
  --dspark-gpu-experts 64 \
  --gpu-argmax 1 \
  --engram-scale-cache ram \
  --dspark-expert-profile shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json \
  --gpu-moe-small-mode 2 \
  --peer-sync-mode 3 \
  --gpu-moe-decode 5 \
  --gpu-moe-verify 5 \
  --prefix-cache 1 \
  --prefix-cache-mode 1 \
  --sparse-opt 1 \
  --sampling-opt 1
```

### 比較・計測用（全追加機能無効・従来互換）

```bash
./start_deepseek41_server.sh \
  --dspark-gpu-experts 64 \
  --gpu-argmax 1 \
  --engram-scale-cache ram \
  --dspark-expert-profile shelf/tools/deepseek41/deepseek41-1214-dspark-profile.json \
  --gpu-moe-small-mode 2 \
  --peer-sync-mode 3 \
  --gpu-moe-decode 5 \
  --gpu-moe-verify 5 \
  --prefix-cache 1 \
  --prefix-cache-mode 0 \
  --sparse-opt 0 \
  --sampling-opt 0
```

## 制約・未検証事項

- 256K / 1M コンテキストでの実機評価は未実施（本評価の上限は `131072`）。
- 優先度20の非同期 D2H / H2D 化は未実装（同期版で 64K/128K 復元時間が `1.4〜1.8 ms` まで短縮されたため優先度低）。
- 優先度21の 1〜8行 Decode/Verify 用 `index_score_kernel` の WMMA 化、および `sparse_attn_v41_wmma_kernel` の Head グループ間 KV 共有は未実施。
- 優先度22の GPU 側有限 `top_k` 候補抽出・GPU 採択判定は未実施（CPU 側が 128 tok あたり `37 ms` まで縮小したため）。
- 通常設定（`stream_prefill=on`、動的キャッシュ有効）では実行時分担差で出力ハッシュが変動するため、ビット一致検証は `--stream-prefill 0 --no-dynamic-cache` で実施した。
