# DeepSeek-V4.1-Flash-1214 優先度23〜25 採否記録

- 実施日: 2026-12-24
- 基準コミット: `31064654651a6140be04153c3d09c14d989dd6b`（`feat/deepseek41`）
- 詳細実測値: [deepseek41-priority23-25.md](../../perf/deepseek41-priority23-25.md)

## 採否判断

| 施策 | フラグ（既定） | 判断 | 根拠 |
|---|---|---|---|
| **優先度23** Decode/Verify 小バッチ Indexer | `--index-small-opt 0|1` (`0`) | **採用（opt-in 推奨）** | 128K `index_score` が `tok=1` で **22.51×**、`tok=8` で **35.91×** 高速化。`emit_decode_pre_moe` の `index_topk_vec_kernel` 有効化と合わせ、128K 投機デコード **67.55→77.75 t/s (+15.1% 併用)**・単独 **+11.6%**。`topk_id_mis=0`、決定論的比較 **4/4 完全 SHA 一致**。追加 VRAM **0 B**。 |
| **優先度24** Sparse Attention ヘッド間 KV 共有 + 小バッチ Split-KV | `--attn-kv-share 0|1` (`0`) | **採用（opt-in 推奨）** | 4ヘッド LDS 共有＋`tok=1..4` 適応 Split-KV（`S=16/8/4`）で 128K Attention 本体が `tok=1` **8.24×**、`tok=2` **5.36×**、`tok=4` **3.04×**、`tok=8` **1.47×** 高速化。128K 通常 Decode が **22.05→29.88 t/s (+35.5% 併用)**、`d_moe_out_f32_` 再利用により追加 VRAM **0 B**（`1279exp` 維持）。公式 NLL も同等〜改善（Decode `+0.000237`, Verify4 `-0.003261`）。 |
| **優先度25** 本体 Expert 動的配置ポリシー | `--expert-cache-policy legacy|phase|cost` (`legacy`) | **`legacy` 既定維持 / `cost` を opt-in 採用 / `phase` は実験的保持** | `cost` (v2) はマルチドメイン6要求合計で `legacy` 比 **-5.7%**、未使用追い出し **-61.8%**、再昇格 **-24.9%**、H2D転送量 **-43.3%**。一方、単発 64K 長文では `legacy`（`87.67 s / 58.66 t/s / hit 77.4%`）が `cost`（`90.66 s / 57.26 t/s / hit 71.6%`）を上回った。転送失敗ロールバック修正は全ポリシーに適用済み。 |

## 主な技術的発見と修正

1. **`emit_decode_pre_moe` の `opt_vec` 漏れ修正**: 1行 HIP Graph 経路で `launch_index_topk` が `index_topk_vec_kernel` を使えていなかった点を `index_small_opt` で解消し、128K Top-K を約 2× 高速化（`141.3 → 69.3 us/層`）。
2. **`sa_kvshare_consume_tile` の分岐最適化**: 初期実装で `tok=5/8` が `lds_valid[r]` 分岐により `0.97×` に低下していた問題を、全有効タイルの無分岐 `fast_all` 経路で解消し `1.68× / 1.47×` に改善。
3. **2.0 MiB 別確保による GPU0 常駐数変動の解消**: P24 初期版の 2.01 MiB バッファが GPU0 の常駐 Expert を `1279→1278` に1個減らして決定論的比較に丸め差を生んだため、Attention 実行中に完全未使用な `d_moe_out_f32_` を再利用し **追加 VRAM 0 B** にした。
4. **P25 の正規化・非同期コスト過大評価**: v1 では `1/2048` 正規化に固定閾値と同期 H2D コストを適用して過少昇格（`cost` 64K `hit=58.8%`）となった。実トレース（62 MB）の再生試験を踏まえ、Prefill / Gen 別閾値と非同期償却コスト（`0.20 * est_xfer_us`）に修正した。

## 未検証・保留範囲

- 256K / 1M コンテキストでの実測（本検証は `max_seq_len=131072`、最大 `130560+512` まで）。
- 単発長文（64K/128K）の反復5回交互測定（各条件1〜2回の実測。時間制約のため長文の反復中央値は未取得）。
- 非反復な長文（DSpark 主体の 64K/128K）での Verify 幅 2〜6 実測（本長文入力は反復構造を含み N-gram 採択率 98〜100%）。
- 既定値変更（`0` / `0` / `legacy`）は本依頼の範囲外のため保留。
