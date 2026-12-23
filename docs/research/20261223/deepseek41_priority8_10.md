# DeepSeek-V4.1-Flash-1214 優先度8〜10 実装・採否記録

- 日付: 2026-12-23
- ブランチ / ベース HEAD: `feat/deepseek41` / `da57288b`
- 数値正本: [../../perf/deepseek41-priority8-10.md](../../perf/deepseek41-priority8-10.md)
- 生成プロファイル: [../../../tools/deepseek41/deepseek41-1214-dspark-profile.json](../../../tools/deepseek41/deepseek41-1214-dspark-profile.json)（SHA-256: `10a23a1dd69c91edd0e39f3490fe0dae796b5f90c7d9837d018896c2fa44ec1a`）

## 採否判断

### EXP-P8: DSpark の動的提案長・Confidence・`head_trim`

- 実装:
  - 位置別統計（`len_hist`, `stop_hist`, `p0..p4=prop/ver/acc/rej`, `rem_lim`, `adapt_sw`, `avg_k`）を追加。
  - `--dspark-head-trim 0|1`（既定 `0`）: `run_lm_head` の実行行数を `k_steps` に限定。
  - `--dspark-adaptive 0|1`（既定 `0`）: Greedy 向けに 16 ラウンド窓で確定数÷経過時間と末尾採択率から `K` を適応調整（短縮後の再評価あり）。
- 結論: **ACCEPT（計測・オプトイン機能） / 既定値維持（`K=5, conf=0.30, head_trim=0, adaptive=0`）**
- 根拠:
  - `head_trim` は `ht0 == ht1` 完全一致だが全体時間短縮は軽微。
  - Confidence 無効（`th=0.0`）は英語で大きく悪化するため `th=0.30` 維持が妥当。
  - `adaptive` は英語 512 tok で `avg_k=2.89` まで短縮し期待通り動作したが、確定 tok/s は既定 `K=5, th=0.30` とばらつき範囲が重なるため既定化しない。

### EXP-P9: DSpark の頻度別 GPU 常駐

- 実装:
  - `--dump-dspark-profile FILE`: `h_route_ids_` のホストコピーを振り分け前に 64bit 集計（追加 D2H ゼロ）。形式 `shelf-dspark-expert-stats/1`。
  - `--dspark-expert-profile FILE`: 回数降順・同点 ID 昇順で上位 `N` 個を実 ID ロードし `expert_loc[実ID]` に登録。`N=0/128` および未指定/未観測層は従来順。形式違反・次元不一致・負数・`rows*top_k != sum` を拒否。
- 結論: **ACCEPT（オプトイン推奨） / 既定値維持（`DSPARK_GPU_EXPERTS=0`、未指定時は従来順）**
- 根拠:
  - 未使用評価入力で、`n64_freq` は `n96_id` より本体常駐枠を 96 個多く残しながら、DSpark CPU ルート率（`1.5 / 6.7 / 18.4%` vs `30.7 / 41.1 / 41.7%`）、`draft_ms`（`327.4 / 289.4 / 394.6` vs `339.0 / 300.8 / 508.9 ms`）、`4K/17K Prefill`（`851.3 / 760.4` vs `837.5 / 747.4`）のすべてで上回った。
  - 決定論比較（`N=64`、`--stream-prefill 0 --no-dynamic-cache`）では英語完全一致、日本語 tok21 / C++ tok102 で GPU↔CPU 数値差による分岐を確認したため、既定変更はせずオプトイン推奨とした。

### EXP-P10: Engram Scale の RAM 先読み

- 実装:
  - `--engram-scale-cache off|ram`（既定 `off`）。
  - shape/dtype/byte_length/64bit オーバーフローを検証し、`/proc/meminfo` と cgroup v1/v2 上限を確認。余裕不足・確保失敗時は部分確保を解放して `off` へフォールバック。破損データはエラー。
  - 64 MiB チャンク分割読み込みで通常ホストメモリに保持し、全層読み込み完了後にワーカーへ公開。
  - ワーカー単位統計（競合ゼロ）で `jobs`, `w_reqs/bytes`, `s_reqs/bytes`, `direct/fallback`, `hits`, `pf_wait_ms`, `scale_load_s`, `scale_ram_mib`, `rss_mib`, `hwm_mib` を `--profile` 時に出力。
- 結論: **ACCEPT（長文常駐サーバー向けオプトイン） / 既定 `off` 維持**
- 根拠:
  - `off == ram` が全4プロンプトでビット完全一致。
  - `prefill_4096` の Scale ファイル読み出しが `176,428 → 0`、`pf_wait_ms` が `143.11 → 4.20 ms`（`-97.1%`）。
  - ウォーム時 `4K +1.7%`（`-78.5 ms`）、`17K +1.9%`（`-432.8 ms`）。追加ロード `+4.42s`・追加 RAM `5.72 GiB` は `17K` 入力で約 10 要求、`4K` で約 56 要求で回収可能。
  - 短時間実行や Decode 中心用途では利得がないため既定 `off` を維持する。

### 最終組み合わせ & NLL 考察

- `combo_n64`（`64_freq` + `--gpu-argmax 1` + `--engram-scale-cache ram`）は `user_default` 比で `ja 38.37→42.22 / cpp 37.70→38.61 / en 26.78→32.37 tok/s`（幾何平均 `1.109x`）、`4K=849.7`、`17K=756.6`。
- 決定論 NLL（`--stream-prefill 0 --no-dynamic-cache`）は `user_default=0.690916`、`combo_n64=0.692548`（ref `0.693133` よりともに良好、差 `+0.001632`）。`eval_logprobs` は `gpu_argmax` と `dspark` を呼ばず、`engram_scale=ram` はビット一致済みのため、この差は GPU2 上の本体 Expert が `1791 → 1599`（`-192`）に変化したことに伴う FP8-WMMA / AVX2 MXFP4 数値差と説明できる。既定変更は保留する。

## 変更ファイル

- `include/shelf/models/deepseek41/{checkpoint.h,engram.h,executor.h}`
- `src/shelf/models/deepseek41/{checkpoint.cpp,engram.cpp,executor.cpp}`
- `src/apps/compute/deepseek41_compute.cpp`
- `src/apps/server/shelf_server.py`
- `tests/unit/{test_deepseek41.cpp,test_server_deepseek41.py}`
- `tools/deepseek41/deepseek41-1214-dspark-profile.json`
