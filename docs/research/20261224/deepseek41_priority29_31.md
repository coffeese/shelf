# DeepSeek-V4.1-Flash-1214 優先度29〜31 採否判断・制約記録

- 実施日: 2026-12-24
- 基準コミット: `058915d5`（`feat/deepseek41`、優先度1〜28を含む）
- 測定正本: [deepseek41-priority29-31.md](../../perf/deepseek41-priority29-31.md)

## 採否判断

| 施策 | 機能・既定値 | 採用判断 | 根拠 |
|---|---|---|---|
| **29: VRAM 余裕制御** | `--expert-vram-margin-mib M`（既定 `0`） | **採用（既定 `0` 維持）** | `M=256` で GPU 空きを `0.08/0.23 → 0.35/0.47 GiB`（2GPU）/`0.35/0.47/0.48 GiB`（3GPU）へ拡張しつつヒット率低下は `0.2〜0.8 pt` 以内。オーバーフロー・`--gpu-experts` 併用・空きゼロを明示拒否。 |
| **29: DSpark 常駐数 `N`** | `--dspark-gpu-experts N` | **2GPU・3GPU とも `N=64` 維持** | 2GPU は `N=0/16` で 64K `8.53/15.27 t/s` と CPU DSpark が破綻。`N=64` は 3GPU `tune_64k` 最良（`39.16 t/s`, `ds=322.9ms`）、2GPU でも安定域。 |
| **30: 昇格方針オート** | `--expert-cache-policy auto`（既定 `legacy`） | **機能採用（3GPU 推奨 / 帯域重視は `cost`）** | 3GPU 8要求連続列で `tot_6 -25.8%`、`tot_8 -10.6%` と `legacy`/`cost` 双方に勝利。一方 H2D 転送量・未使用退避削減は `cost` が最良（`-36.3% / -50.3%`）。`auto` は `legacy` 滞在中に 35 GiB 転送するため、帯域重視用途では `cost` を明記。 |
| **31: 投機方式オート** | `--spec-policy fixed\|auto\|single`（既定 `fixed`） | **機能採用（3GPU 推奨 / 既定 `fixed`）** | 3GPU `eval_4k` 非反復で `35.31 t/s`（`ds_ng_fixed 22.82`, `ds_only_fixed 29.01`, `single_ctrl 23.94`）。`eval_32k`/`64k` でも `42.43/42.07 t/s`（最短総時間）。決定論パリティは `fixed`/`Graph off` と完全一致（`0767be2826cdbc3d`）。温度付きは従来経路へ安全復帰。 |

## 既知の制約・未検証範囲

- ホスト負荷（`load average ≈ 13〜16`）と 2GPU 時の RAM mmap 圧迫（`buff/cache=235GiB`）により、64K/128K 単発計測にスパイクが見られるため、64K/128K の数値は暫定結果（5回反復中央値は未測定）。
- `single` 制御は Decode `B=1` 経路のため、Verify 複数行バッチと微小な丸め差による分岐が発生し得る（`0767be2826cdbc3d` vs `636bdb439765fcc7`）。
- 優先度30の自動判定で `legacy` → `cost` 切替前に初回2要求分の転送が発生する点は今後の改善余地（要求途中切替は未導入）。
- `--expert-profile-alpha` 再スイープおよび HTTP 層経由のストリーミング結合計測は未測定。
- `executor.cpp:3384` の既存 `-Wunused-variable`（`I`）は今回スコープ外のため維持。
