# MarketOracle 論文圖表集

[實驗總表](ANALYSIS.md) · [新聞證據與方法](NEWS_EVIDENCE.md) · [歷史實驗詳表](ANALYSIS_HISTORY.md) · [向量 PDF 圖集](../output/pdf/MarketOracle_Figures.pdf)

本頁收錄 31 張論文圖件的中文圖說與資料來源。每張圖另附可編輯的向量 SVG 與 400 dpi PNG。圖內標籤、圖例與座標軸使用英文。

MSE 為預測 log 報酬的均方誤差。方向準確率排除實際零報酬。Rank IC 為每日個股預測與實際報酬的 Spearman 等級相關，再對日期取平均。pp 代表個百分點。


## 正文建議圖件

[圖 4　控制行情後的新聞增量](#figure-4) · [圖 6　歷史六段的個股排序](#figure-6) · [圖 9　同產業的文字交換對照](#figure-9) · [圖 19　隔夜與盤中報酬](#figure-19) · [圖 21　新期間的排序驗證](#figure-21)

## 圖表索引

[評估設計與主結果](#group-1) · [新聞對照與穩健性](#group-2) · [預測時距與新期間驗證](#group-3) · [替代模型與分組分析](#group-4) · [早期架構與多隨機種子實驗](#group-5)

<a id="group-1"></a>

## 評估設計與主結果

<a id="figure-1"></a>

### 圖 1　六段滾動驗證設計

每列為一個切分，依序標示訓練期、驗證期及測試期。切分交界保留清除日，右側數字是測試股票日數。

[![六段滾動驗證設計](figures/marketoracle/01_walk_forward.png)](figures/marketoracle/01_walk_forward.png)

[SVG](figures/marketoracle/01_walk_forward.svg) · [PNG](figures/marketoracle/01_walk_forward.png) · [../results/splits.csv](../results/splits.csv)

<a id="figure-2"></a>

### 圖 2　開盤前基準模型成績

兩個分圖分別呈現回歸誤差與方向準確率，涵蓋不同模型。方向最高的 60.80% 來自僅使用行情的分類器。

[![開盤前基準模型成績](figures/marketoracle/02_market_benchmarks.png)](figures/marketoracle/02_market_benchmarks.png)

[SVG](figures/marketoracle/02_market_benchmarks.svg) · [PNG](figures/marketoracle/02_market_benchmarks.png) · [analysis/r38_overnight.csv](analysis/r38_overnight.csv) · [analysis/r39_preopen.csv](analysis/r39_preopen.csv) · [analysis/r44_news_salience/pooled.csv](analysis/r44_news_salience/pooled.csv)

<a id="figure-3"></a>

### 圖 3　各測試期的開盤前基準成績

比較六段歷史測試的 MSE 與方向準確率。方向指標排除實際零報酬；分類器不輸出預測報酬，因此不計回歸 MSE。

[![各測試期的開盤前基準成績](figures/marketoracle/03_market_walkforward.png)](figures/marketoracle/03_market_walkforward.png)

[SVG](figures/marketoracle/03_market_walkforward.svg) · [PNG](figures/marketoracle/03_market_walkforward.png) · [analysis/r39_preopen.csv](analysis/r39_preopen.csv)

<a id="figure-4"></a>

### 圖 4　固定行情後的新聞增量

各模型在 34,092 筆歷史股票日共用 r39 完整 Ridge 基準。點為合併測試的相對 MSE 降幅，線為配對五交易日區塊 bootstrap 的 95% 信賴區間。完整 FinBERT 表徵使 MSE 下降 0.230%。

[![固定行情後的新聞增量](figures/marketoracle/04_strong_news_ablation.png)](figures/marketoracle/04_strong_news_ablation.png)

[SVG](figures/marketoracle/04_strong_news_ablation.svg) · [PNG](figures/marketoracle/04_strong_news_ablation.png) · [analysis/r42_strong_controls/pooled.csv](analysis/r42_strong_controls/pooled.csv)

<a id="figure-5"></a>

### 圖 5　控制現貨特徵的新聞消融

各時點的有無新聞模型使用相同的現貨特徵。09:00 版可納入隔夜標題。回歸與方向分類分別訓練。

[![控制現貨特徵的新聞消融](figures/marketoracle/05_cash_news_pair.png)](figures/marketoracle/05_cash_news_pair.png)

[SVG](figures/marketoracle/05_cash_news_pair.svg) · [PNG](figures/marketoracle/05_cash_news_pair.png) · [analysis/r40_finbert/pooled.csv](analysis/r40_finbert/pooled.csv)

<a id="figure-6"></a>

### 圖 6　各期的個股相對排序表現

Rank IC 為每天個股預測與實際報酬的 Spearman 相關，再跨日期平均。r41 相對報酬模型六段皆改善，r50 另以排名為訓練目標。

[![各期的個股相對排序表現](figures/marketoracle/06_rank_by_fold.png)](figures/marketoracle/06_rank_by_fold.png)

[SVG](figures/marketoracle/06_rank_by_fold.svg) · [PNG](figures/marketoracle/06_rank_by_fold.png) · [analysis/r41_stock_specific/folds.csv](analysis/r41_stock_specific/folds.csv) · [analysis/r50_rank_target/folds.csv](analysis/r50_rank_target/folds.csv)

<a id="figure-7"></a>

### 圖 7　各種新聞輸入的逐段效果

每格是相對同段無新聞 Ridge 的 MSE 降幅。正值表示誤差降低，色階中心表示零變化。

[![各種新聞輸入的逐段效果](figures/marketoracle/07_news_fold_heatmap.png)](figures/marketoracle/07_news_fold_heatmap.png)

[SVG](figures/marketoracle/07_news_fold_heatmap.svg) · [PNG](figures/marketoracle/07_news_fold_heatmap.png) · [analysis/r42_strong_controls/folds.csv](analysis/r42_strong_controls/folds.csv)

<a id="group-2"></a>

## 新聞對照與穩健性

<a id="figure-8"></a>

### 圖 8　篇數、錯配與舊聞對照

r41 各組使用相同的行情基準與歷史測試資料。正確配對的當期標題，其排序增益高於篇數、同日錯配及前一交易日標題。

[![篇數、錯配與舊聞對照](figures/marketoracle/08_placebos.png)](figures/marketoracle/08_placebos.png)

[SVG](figures/marketoracle/08_placebos.svg) · [PNG](figures/marketoracle/08_placebos.png) · [analysis/r41_stock_specific/pooled.csv](analysis/r41_stock_specific/pooled.csv)

<a id="figure-9"></a>

### 圖 9　同產業文字交換對照

限定 28,684 筆可交換新聞的股票日。固定日期、產業及各股篇數後，正確配對相對交換文字版使 MSE 下降 0.277%。線為配對區塊 bootstrap 的 95% 信賴區間。

[![同產業文字交換對照](figures/marketoracle/09_sector_content_control.png)](figures/marketoracle/09_sector_content_control.png)

[SVG](figures/marketoracle/09_sector_content_control.svg) · [PNG](figures/marketoracle/09_sector_content_control.png) · [analysis/r54_sector_placebo/pooled.csv](analysis/r54_sector_placebo/pooled.csv)

<a id="figure-10"></a>

### 圖 10　新聞類型與覆蓋率

各類標題以同一無新聞模型為基準。基本面類包括財報、訂單等企業事件。覆蓋率為至少有一則符合條件標題的股票日比例。

[![新聞類型與覆蓋率](figures/marketoracle/10_headline_types.png)](figures/marketoracle/10_headline_types.png)

[SVG](figures/marketoracle/10_headline_types.svg) · [PNG](figures/marketoracle/10_headline_types.png) · [analysis/r51_headline_types/pooled.csv](analysis/r51_headline_types/pooled.csv) · [analysis/r51_headline_types/coverage.csv](analysis/r51_headline_types/coverage.csv)

<a id="figure-11"></a>

### 圖 11　新聞截止時間敏感度

市場特徵固定，只調整新聞截止時間。線為配對五交易日區塊 bootstrap 的區間。06:00 的降幅仍為正，00:00 的區間跨零。

[![新聞截止時間敏感度](figures/marketoracle/11_headline_cutoff.png)](figures/marketoracle/11_headline_cutoff.png)

[SVG](figures/marketoracle/11_headline_cutoff.svg) · [PNG](figures/marketoracle/11_headline_cutoff.png) · [analysis/r57_news_clock.csv](analysis/r57_news_clock.csv)

<a id="figure-12"></a>

### 圖 12　排除高影響交易日的敏感度

各列依指定規則移除日期，再計算同模型的 MSE 降幅。即使排除對新聞最有利的十天，r42 的 MSE 仍低 0.139%。

[![排除高影響交易日的敏感度](figures/marketoracle/12_outlier_sensitivity.png)](figures/marketoracle/12_outlier_sensitivity.png)

[SVG](figures/marketoracle/12_outlier_sensitivity.svg) · [PNG](figures/marketoracle/12_outlier_sensitivity.png) · [analysis/r58_outlier_check.csv](analysis/r58_outlier_check.csv)

<a id="figure-13"></a>

### 圖 13　信賴區間對區塊長度的敏感度

點估計與比較對象固定，只改變重抽樣的區塊長度。線為 1、5、10、20 個交易日區塊下的配對 95% 信賴區間。

[![信賴區間對區塊長度的敏感度](figures/marketoracle/13_bootstrap_blocks.png)](figures/marketoracle/13_bootstrap_blocks.png)

[SVG](figures/marketoracle/13_bootstrap_blocks.svg) · [PNG](figures/marketoracle/13_bootstrap_blocks.png) · [analysis/r43_news_evidence.csv](analysis/r43_news_evidence.csv)

<a id="figure-14"></a>

### 圖 14　不同股票群組的歷史排序增量

用相同 r41 預測評估不同股票與日期範圍。非半導體組及排除台積電後，排序增量仍為正。線為配對區塊 bootstrap 信賴區間。

[![不同股票群組的歷史排序增量](figures/marketoracle/14_historical_population.png)](figures/marketoracle/14_historical_population.png)

[SVG](figures/marketoracle/14_historical_population.svg) · [PNG](figures/marketoracle/14_historical_population.png) · [analysis/r49_population_check/pooled.csv](analysis/r49_population_check/pooled.csv)

<a id="figure-15"></a>

### 圖 15　不同期貨市場狀態的新聞增量

以開盤前已知的期貨絕對漲跌分組。開盤變動較小的 282 日中，方向準確率增量為 0.55 個百分點。線為配對 95% 信賴區間。

[![不同期貨市場狀態的新聞增量](figures/marketoracle/15_market_regimes.png)](figures/marketoracle/15_market_regimes.png)

[SVG](figures/marketoracle/15_market_regimes.svg) · [PNG](figures/marketoracle/15_market_regimes.png) · [analysis/r44_news_salience/pooled.csv](analysis/r44_news_salience/pooled.csv)

<a id="figure-16"></a>

### 圖 16　方向預測的機率分數

現貨分類器與完整行情分類器各有配對基準。現貨控制下加新聞後，Log Loss 和 Brier 分數下降；完整行情控制下未見穩定改善。

[![方向預測的機率分數](figures/marketoracle/16_probability_scores.png)](figures/marketoracle/16_probability_scores.png)

[SVG](figures/marketoracle/16_probability_scores.svg) · [PNG](figures/marketoracle/16_probability_scores.png) · [analysis/r60_probability_evidence.csv](analysis/r60_probability_evidence.csv)

<a id="figure-17"></a>

### 圖 17　固定行情分類器後追加新聞修正

原行情模型的方向分數固定，新聞修正強度由驗證期選擇。基準方向準確率為 60.80%，各新聞修正版均未帶來穩定提升。

[![固定行情分類器後追加新聞修正](figures/marketoracle/17_direction_offsets.png)](figures/marketoracle/17_direction_offsets.png)

[SVG](figures/marketoracle/17_direction_offsets.svg) · [PNG](figures/marketoracle/17_direction_offsets.png) · [analysis/r45_direction_offset/pooled.csv](analysis/r45_direction_offset/pooled.csv)

<a id="group-3"></a>

## 預測時距與新期間驗證

<a id="figure-18"></a>

### 圖 18　原收盤報酬模型在不同時距的表現

將原本以收盤對收盤報酬訓練的 r41 分數，分別和 138 個抽樣日的三種實際報酬比較。排序相關最高的是隔夜跳空。

[![原收盤報酬模型在不同時距的表現](figures/marketoracle/18_realized_horizon_ic.png)](figures/marketoracle/18_realized_horizon_ic.png)

[SVG](figures/marketoracle/18_realized_horizon_ic.svg) · [PNG](figures/marketoracle/18_realized_horizon_ic.png) · [analysis/r46_gap_diagnostics.csv](analysis/r46_gap_diagnostics.csv)

<a id="figure-19"></a>

### 圖 19　分開預測跳空與盤中報酬

兩個模型使用相同開盤前特徵，現貨開盤價只用於構造目標值。隔夜跳空方向準確率多 0.37 個百分點，盤中方向未見改善。線為配對 95% 信賴區間。

[![分開預測跳空與盤中報酬](figures/marketoracle/19_retrained_horizons.png)](figures/marketoracle/19_retrained_horizons.png)

[SVG](figures/marketoracle/19_retrained_horizons.svg) · [PNG](figures/marketoracle/19_retrained_horizons.png) · [analysis/r53_intraday_targets/pooled.csv](analysis/r53_intraday_targets/pooled.csv)

<a id="figure-20"></a>

### 圖 20　新期間的回歸與方向分類

固定原訓練及驗證規則，於同 12 檔評估 288 筆。合計回歸 MSE 下降，改善主要來自第一段，合計方向準確率下滑。

[![新期間的回歸與方向分類](figures/marketoracle/20_fresh_scores.png)](figures/marketoracle/20_fresh_scores.png)

[SVG](figures/marketoracle/20_fresh_scores.svg) · [PNG](figures/marketoracle/20_fresh_scores.png) · [analysis/r59_holdout_summary/forecast.csv](analysis/r59_holdout_summary/forecast.csv)

<a id="figure-21"></a>

### 圖 21　同 12 檔股票的歷史與新期間排序

點為加新聞後的平均 Rank IC 變化，線為配對區塊 bootstrap 的 95% 信賴區間。歷史排序增益在合計 24 日的新期間未重現。

[![同 12 檔股票的歷史與新期間排序](figures/marketoracle/21_fresh_rank_intervals.png)](figures/marketoracle/21_fresh_rank_intervals.png)

[SVG](figures/marketoracle/21_fresh_rank_intervals.svg) · [PNG](figures/marketoracle/21_fresh_rank_intervals.png) · [analysis/r49_population_check/pooled.csv](analysis/r49_population_check/pooled.csv) · [analysis/r59_holdout_summary/ranking.csv](analysis/r59_holdout_summary/ranking.csv)

<a id="figure-22"></a>

### 圖 22　新期間的每日排序差值

每日以同 12 檔比較有無新聞的 Rank IC。正值表示有新聞版較好，24 日中有 8 日改善，虛線為兩段新期間的交界。

[![新期間的每日排序差值](figures/marketoracle/22_fresh_daily_rank.png)](figures/marketoracle/22_fresh_daily_rank.png)

[SVG](figures/marketoracle/22_fresh_daily_rank.svg) · [PNG](figures/marketoracle/22_fresh_daily_rank.png) · [analysis/r47_frozen_rank/paired_predictions.csv](analysis/r47_frozen_rank/paired_predictions.csv) · [analysis/r59_fresh_rank/paired_predictions.csv](analysis/r59_fresh_rank/paired_predictions.csv)

<a id="figure-23"></a>

### 圖 23　六個新聞修正案例

分別選取向上修正且誤差改善、向下修正但誤差變大的典型案例。圖上配對顯示有無新聞的預測與實際 log 報酬。

[![六個新聞修正案例](figures/marketoracle/23_case_examples.png)](figures/marketoracle/23_case_examples.png)

[SVG](figures/marketoracle/23_case_examples.svg) · [PNG](figures/marketoracle/23_case_examples.png) · [analysis/r55_news_examples.csv](analysis/r55_news_examples.csv)

<a id="group-4"></a>

## 替代模型與分組分析

<a id="figure-24"></a>

### 圖 24　不同方法的個股排序增量

比較 r41 相對報酬回歸、r50 直接排名與 r52 梯度提升樹。各方法以同一架構的無新聞模型為基準。

[![不同方法的個股排序增量](figures/marketoracle/24_learner_rank_comparison.png)](figures/marketoracle/24_learner_rank_comparison.png)

[SVG](figures/marketoracle/24_learner_rank_comparison.svg) · [PNG](figures/marketoracle/24_learner_rank_comparison.png) · [analysis/r41_stock_specific/pooled.csv](analysis/r41_stock_specific/pooled.csv) · [analysis/r50_rank_target/pooled.csv](analysis/r50_rank_target/pooled.csv) · [analysis/r52_nonlinear_rank/pooled.csv](analysis/r52_nonlinear_rank/pooled.csv)

<a id="figure-25"></a>

### 圖 25　訓練期 PCA 與固定隨機投影

PCA 只用最早訓練期的 39,395 則標題。以 r41 的固定隨機投影為基準，提高 PCA 維度沒有改善個股排序。

[![訓練期 PCA 與固定隨機投影](figures/marketoracle/25_pca_representation.png)](figures/marketoracle/25_pca_representation.png)

[SVG](figures/marketoracle/25_pca_representation.svg) · [PNG](figures/marketoracle/25_pca_representation.png) · [analysis/r48_pca_ablation/pooled.csv](analysis/r48_pca_ablation/pooled.csv)

<a id="figure-26"></a>

### 圖 26　以波動率標準化個股殘差

訓練前以過去 20 個交易日波動率縮放殘差。新聞增量在替代目標下仍可觀察到，整體 MSE 仍高於 r44。

[![以波動率標準化個股殘差](figures/marketoracle/26_volatility_scaled.png)](figures/marketoracle/26_volatility_scaled.png)

[SVG](figures/marketoracle/26_volatility_scaled.svg) · [PNG](figures/marketoracle/26_volatility_scaled.png) · [analysis/r56_volatility_sensitivity/pooled.csv](analysis/r56_volatility_sensitivity/pooled.csv)

<a id="figure-27"></a>

### 圖 27　各年度的 MSE 降幅

分年以及排除 2026H2 後，分別計算 r42 個股語氣相對完整行情基準的 MSE 差。圖為事後分組的點估計。

[![各年度的 MSE 降幅](figures/marketoracle/27_year_stability.png)](figures/marketoracle/27_year_stability.png)

[SVG](figures/marketoracle/27_year_stability.svg) · [PNG](figures/marketoracle/27_year_stability.png) · [analysis/r43_news_evidence.csv](analysis/r43_news_evidence.csv)

<a id="group-5"></a>

## 早期架構與多隨機種子實驗

<a id="figure-28"></a>

### 圖 28　r10 的多次隨機種子驗證

每段與每個架構各有 20 組種子配對，正值代表 r10 驗證表現較好。箱體是四分位距，中央線為中位數，圖中省略鬚線外的點。

[![r10 的多次隨機種子驗證](figures/marketoracle/28_r10_seed_boxplots.png)](figures/marketoracle/28_r10_seed_boxplots.png)

[SVG](figures/marketoracle/28_r10_seed_boxplots.svg) · [PNG](figures/marketoracle/28_r10_seed_boxplots.png) · [multi_seed/c10_seeds20/r00/metrics_all.csv](multi_seed/c10_seeds20/r00/metrics_all.csv) · [multi_seed/c10_seeds20/r10/metrics_all.csv](multi_seed/c10_seeds20/r10/metrics_all.csv)

<a id="figure-29"></a>

### 圖 29　早期模型設定的驗證增益

點為成對執行結果的平均，線為第 25 至 75 百分位。每列使用自己的比較基準，橫線呈現執行結果的離散程度。

[![早期模型設定的驗證增益](figures/marketoracle/29_legacy_validation_pairs.png)](figures/marketoracle/29_legacy_validation_pairs.png)

[SVG](figures/marketoracle/29_legacy_validation_pairs.svg) · [PNG](figures/marketoracle/29_legacy_validation_pairs.png) · [multi_seed/c10_seeds20/r00/metrics_all.csv](multi_seed/c10_seeds20/r00/metrics_all.csv) · [multi_seed/c10_seeds20/r10/metrics_all.csv](multi_seed/c10_seeds20/r10/metrics_all.csv) · [multi_seed/c22_seeds20/r21/metrics_all.csv](multi_seed/c22_seeds20/r21/metrics_all.csv) · [multi_seed/c22_seeds20/r22/metrics_all.csv](multi_seed/c22_seeds20/r22/metrics_all.csv) · [multi_seed/c25_seeds20/r25/metrics_all.csv](multi_seed/c25_seeds20/r25/metrics_all.csv) · [multi_seed/c27_seeds20/r26/metrics_all.csv](multi_seed/c27_seeds20/r26/metrics_all.csv)

<a id="figure-30"></a>

### 圖 30　原始 r10 的逐段測試增益

將 20 個隨機種子的預測平均後，與同一架構的純股價模型配對。此組是引入期貨基準前的歷史比較。

[![原始 r10 的逐段測試增益](figures/marketoracle/30_legacy_r10_test.png)](figures/marketoracle/30_legacy_r10_test.png)

[SVG](figures/marketoracle/30_legacy_r10_test.svg) · [PNG](figures/marketoracle/30_legacy_r10_test.png) · [multi_seed/c10_seeds20/r10/per_period_delta.csv](multi_seed/c10_seeds20/r10/per_period_delta.csv)

<a id="figure-31"></a>

### 圖 31　新聞時間加權的驗證探針

Ridge 探針比較不同文字表徵與時間衰減的平均驗證 R²。依序為最後 24 小時、三種半衰期，以及不衰減。

[![新聞時間加權的驗證探針](figures/marketoracle/31_legacy_news_decay.png)](figures/marketoracle/31_legacy_news_decay.png)

[SVG](figures/marketoracle/31_legacy_news_decay.svg) · [PNG](figures/marketoracle/31_legacy_news_decay.png) · [analysis/probe_w_0.md](analysis/probe_w_0.md) · [analysis/probe_w_0.5.md](analysis/probe_w_0.5.md) · [analysis/probe_w_1.md](analysis/probe_w_1.md) · [analysis/probe_w_2.md](analysis/probe_w_2.md) · [analysis/probe_w_inf.md](analysis/probe_w_inf.md)

## 重繪方式

在 MarketOracle 根目錄使用已安裝 pandas、NumPy 和 Matplotlib 的 Python 執行。

```bash
python scripts/analysis/plot_report_gallery.py
```
