# MarketOracle 實驗總表

[資料清單與重跑方式](DATASETS.md)

本頁是組員撰寫報告與簡報時的數字入口。主題是 **隔夜個股新聞能否在既有行情之外，提供額外股價預測資訊**。每個表格都標明樣本、比較對象和原始結果。

[主結果](#main-results) · [新期間](#holdout) · [模型與指標](#protocol) · [原始實驗索引](#experiment-index) · [完整新聞證據](NEWS_EVIDENCE.md) · [31 張圖表](FIGURES.md)

<a id="main-results"></a>

## 1. 主結果表（Main Table）

**表 1｜歷史六折樣本外測試。** 50 檔股票、687 個交易日、34,092 筆股票日。每組先列基準，再列對應的新聞模型。各列均以目標日開盤前可用的資訊預測收盤報酬。基準與新聞模型採用相同的測試樣本。

| 任務 | 模型 | 新聞 | MSE×10⁴ ↓ | 方向準確率 ↑ | Rank IC ↑ | 相對同組基準的變化（95% CI） | 原始結果 |
|---|---|:---:|---:|---:|---:|---|---|
| 報酬參考基準 | 預測零報酬 | 無 | 6.384 | — | — | — | [歷史基準](analysis/r38_overnight.csv) |
| 報酬參考基準 | 現貨＋臺指期夜盤 Ridge | 無 | 5.824 | — | — | — | [r38](analysis/r38_overnight.csv) |
| 報酬 · 現貨組 | **基準：現貨 Ridge** | 無 | 6.432 | — | — | — | [r40](analysis/r40_finbert/pooled.csv) |
| 報酬 · 現貨組 | 現貨 Ridge＋個股新聞 | 有 | **6.406** | — | — | MSE 降 0.410%［0.277%，0.543%］ | [r40](analysis/r40_finbert/pooled.csv) |
| 報酬 · 完整行情組 | **基準：現貨＋臺指期＋Nasdaq Ridge** | 無 | 5.393 | — | — | — | [r42](analysis/r42_strong_controls/pooled.csv) |
| 報酬 · 完整行情組 | 完整行情 Ridge＋個股標題及 FinBERT | 有 | **5.380** | — | — | MSE 降 0.230%［0.083%，0.372%］ | [r42](analysis/r42_strong_controls/pooled.csv) |
| 方向 · 現貨組 | **基準：現貨 Logistic** | 無 | — | 50.90% | — | — | [r40](analysis/r40_finbert/pooled.csv) |
| 方向 · 現貨組 | 現貨 Logistic＋個股新聞 | 有 | — | **51.62%** | — | +0.72 個百分點［+0.38，+1.06］ | [r40](analysis/r40_finbert/pooled.csv) |
| 方向 · 完整行情組 | **基準：完整行情 Logistic** | 無 | — | **60.80%** | — | — | [r45](analysis/r45_direction_offset/pooled.csv) |
| 方向 · 完整行情組 | 完整行情 Logistic＋新聞方向修正 | 有 | — | 60.69% | — | −0.11 個百分點［−0.28，+0.06］ | [r45](analysis/r45_direction_offset/pooled.csv) |
| 排序 | **基準：純行情線性排序模型** | 無 | — | — | 0.1463 | — | [r50](analysis/r50_rank_target/pooled.csv) |
| 排序 | 同一排序模型＋個股標題及新聞強度 | 有 | — | — | **0.1625** | +0.0162［+0.0109，+0.0213］ | [r50](analysis/r50_rank_target/pooled.csv) |

各任務分開訓練。方向準確率排除實際零報酬，Rank IC 是每日 Spearman 相關的平均。信賴區間來自相同股票日的配對比較。完整行情下，加入新聞後回歸誤差下降，方向準確率的差值區間跨零。新期間的三項結果見[第 2 節](#holdout)。

![固定行情後的新聞增量](figures/marketoracle/04_strong_news_ablation.png)

### 歷史排序的逐段結果

r41 固定市場預測與個股模型，比較同一批股票有無當期標題。這組用來說明跨段穩定性。r50 是另外以排名為訓練目標的實驗。

| 測試段 | 無新聞 Rank IC | 有新聞 Rank IC | 增量 |
|---|---:|---:|---:|
| 2024H1 | 0.0838 | 0.0887 | +0.0049 |
| 2024H2 | 0.0712 | 0.0920 | +0.0208 |
| 2025H1 | 0.1566 | 0.1618 | +0.0053 |
| 2025H2 | 0.1584 | 0.1754 | +0.0171 |
| 2026H1 | 0.2134 | 0.2267 | +0.0133 |
| 2026H2 | 0.1085 | 0.1418 | +0.0332 |
| **合併（日均）** | **0.1326** | **0.1476** | **+0.0151** |

[六段原表](analysis/r41_stock_specific/folds.csv) · [合併及信賴區間](analysis/r41_stock_specific/pooled.csv)

[逐段排序圖](figures/marketoracle/06_rank_by_fold.png) · [新聞逐段熱圖](figures/marketoracle/07_news_fold_heatmap.png)

<a id="holdout"></a>

## 2. 兩段新期間驗證

固定最後一折的訓練和驗證規則，測 2026 年第一季新聞量最高的同 12 檔。兩段沿用相同的參數與驗證分數。

| 2026 測試期 | 交易日 | 股票日 | MSE×10⁴（r40 回歸） | DA（r40 分類） | Rank IC（r41 模型） |
|---|---:|---:|---:|---:|---:|
| 11/09～11/27 | 15 | 180 | 20.376 → 20.212 | 77.14% → 77.14% | 0.3627 → 0.3011 |
| 11/30～12/10 | 9 | 108 | 9.999 → 10.013 | 55.24% → 53.33% | 0.0774 → 0.0250 |
| **合計** | **24** | **288** | **16.484 → 16.388** | **68.93% → 68.21%** | **0.2557 → 0.1976** |

箭頭為同一模型「無新聞 → 有新聞」。合計回歸 MSE 降 **0.586%**，主要由第一段貢獻；排序差值為 **−0.0581**（95% CI −0.1219～−0.0041）。這是短期、新聞較密集的子樣本。[誤差與方向](analysis/r59_holdout_summary/forecast.csv) · [排序與區間](analysis/r59_holdout_summary/ranking.csv)

![新期間的回歸與方向分類](figures/marketoracle/20_fresh_scores.png)

[新期間的排序區間圖](figures/marketoracle/21_fresh_rank_intervals.png) · [每日排序變化](figures/marketoracle/22_fresh_daily_rank.png)

## 3. 控制實驗與適用範圍

| 檢查 | 相同基準下的觀察 | 原始結果 |
|---|---|---|
| 固定同日、同產業與各股篇數，只交換文字（r54） | 28,684 筆可交換樣本中，正確配對的 MSE 低 0.277%（95% CI 0.177%～0.378%），Rank IC 由 0.1376 升到 0.1499 | [同業對照](analysis/r54_sector_placebo/pooled.csv) |
| 只看量、用舊聞或配錯股票（r41） | Rank IC 不用新聞 0.1326、只用篇數 0.1340、同日打亂 0.1317、同股前一日新聞 0.1320、正確當期標題 0.1476 | [合併結果](analysis/r41_stock_specific/pooled.csv) |
| 去掉行情回顧類標題（r51） | 相對 r41 無新聞基準，排除回顧類 MSE 低 0.117%；只用財報、訂單、併購等基本面則低 0.096% | [類型對照](analysis/r51_headline_types/pooled.csv) |
| 把新聞截止時間提前（r57） | 固定 r39 行情輸入，新聞只用到 06:00 仍使 MSE 低 0.214%；只用到 00:00 為 0.085%，區間跨零 | [截止時間](analysis/r57_news_clock.csv) |
| 排除少數交易日與特定股票（r49、r58） | 拿掉 r42 對新聞最有利的十天，MSE 仍低 0.139%；排除半導體後，r41 Rank IC 仍 +0.0149 | [異常日](analysis/r58_outlier_check.csv) · [股票範圍](analysis/r49_population_check/pooled.csv) |
| 分開預測開盤跳空、盤中報酬（r53） | 138 日、6,582 筆。跳空 DA **69.12% → 69.49%**，盤中 DA **50.76% → 50.67%**；盤中 MSE×10⁴ 由 4.327 升至 4.337 | [分開訓練](analysis/r53_intraday_targets/pooled.csv) |
| 方向機率分數（r60） | 現貨基準加新聞後，Log Loss 低 0.193%；完整行情分類器的區間跨零 | [Log Loss 與 Brier](analysis/r60_probability_evidence.csv) |

<a id="protocol"></a>

## 4. 模型成績與量測口徑

### 模型成績速查

本表是同一歷史樣本的絕對成績，呈現模型演進。新聞的增量應用第 1 節的配對差值。

| 用途 | 模型 | 決策時點 | MSE×10⁴ | DA | Rank IC | 原始結果 |
|---|---|---|---:|---:|---:|---|
| 固定基準 | 預測零報酬 | — | 6.384 | — | — | [原始基準](analysis/r38_overnight.csv) |
| 收盤前基準 | k10 Transformer，股價加新聞 | 前日 13:30 | 6.371 | 51.20% | — | [5-seed 結果](multi_seed/k_close/k10/pooled_metrics.csv) |
| 原新聞模型 | r10 LSTM，股價加 FinBERT | 09:00 | 6.349 | 51.96% | — | [20-seed 結果](multi_seed/c10_seeds20/r10/pooled_metrics.csv) |
| 夜盤基準 | r38 Ridge，價格加臺指期夜盤 | 09:00 | 5.824 | 58.80% | — | [合併結果](analysis/r38_overnight.csv) |
| 開盤前行情回歸 | r39 Ridge，期貨開盤、Nasdaq 與各股反應 | 09:00 | 5.393 | 59.05% | — | [合併結果](analysis/r39_preopen.csv) |
| 方向最高 | r39 Logistic，開盤前行情 | 09:00 | — | **60.80%** | — | [合併結果](analysis/r39_preopen.csv) |
| MSE 最低 | r44，市場與個股分開，加入新聞強度與市況互動 | 09:00 | **5.291** | 59.58% | 0.1509 | [合併結果](analysis/r44_news_salience/pooled.csv) |
| 排序最高 | r50，直接訓練排名，加標題及強度 | 09:00 | — | — | **0.1625** | [合併結果](analysis/r50_rank_target/pooled.csv) |

[模型成績圖](figures/marketoracle/02_market_benchmarks.png) · [期貨基準逐段圖](figures/marketoracle/03_market_walkforward.png)

### 指標與樣本

| 項目 | 讀法 |
|---|---|
| 原歷史測試 | 50 檔固定股票，六段 walk-forward（2024H1～2026H2），共 **34,092 筆、687 個測試日**；每段驗證約三個月。 [切分表](../results/splits.csv) |
| 決策與目標 | 以臺灣時間計，09:00 版在目標交易日開盤前取得資訊，預測從前一收盤到該日收盤的調整後 log 報酬。13:30 版前一交易日收盤即截斷。r53 另外拆成跳空與開盤到收盤。 |
| MSE×10⁴ | 回歸測試誤差乘 10,000，越低越好。相對降幅以比較基準 MSE 當分母。 |
| DA（%） | 漲跌方向準確率，排除實際零報酬。DA 的差用「個百分點」。 |
| Rank IC | 每日用 Spearman 比較同批個股的預測與實際排序，再對交易日等權平均。 |
| 信賴區間 | 主要比較使用相同樣本成對、按 fold 分層的五日區塊 bootstrap。抽樣開盤日的診斷另用三個抽樣日為區塊。歷史期用於探索，新期間規模較小。 |
| 驗證與測試 | 調參用驗證期；上述表格為測試結果。早期驗證表中的「MSE／零報酬 MSE 的差」單位為百分點，原欄位保留於分冊。破折號表示該列未呈現該指標。 |

[六段切分圖](figures/marketoracle/01_walk_forward.png)

<a id="experiment-index"></a>

## 5. 原始實驗索引

### r00～r36 與多 seed 確認

早期總表含原始 LSTM／Transformer、驗證配對及逐段分析。r10 的 20-seed 新聞對純股價驗證配對有 **164/240** 改善；r26 加同業新聞對 r10 的驗證 MSE／零報酬 MSE 再低 **0.233 個百分點**，合計測試 MSE 未超過 r10。[原始總表及多 seed 詳表](ANALYSIS_HISTORY.md) · [設定與 config](../EXPERIMENTS.md)

### r37～r60 追加實驗

| 實驗 | 內容 | 查看數據 |
|---|---|---|
| r37 | 字元新聞 Ridge，13:30 與 09:00 比較 | [說明](analysis/r37_local_ridge.md) · [逐段](analysis/r37_local_ridge.csv) |
| r38 | 加臺指期夜盤、Nasdaq 與各股夜盤反應 | [說明](analysis/r38_overnight.md) · [逐段](analysis/r38_overnight.csv) |
| r39 | 臺指期 08:45 日盤開盤，回歸與方向分類基準 | [逐段與合計](analysis/r39_preopen.csv) |
| r40 | 現貨／完整行情配對，字詞與 FinBERT 表徵比較 | [字詞逐段](analysis/r40_lexical/folds.csv) · [FinBERT 逐段](analysis/r40_finbert/folds.csv) |
| r41、r42 | 個股相對報酬與最強行情基準的新聞消融 | [r41 逐段](analysis/r41_stock_specific/folds.csv) · [r42 逐段](analysis/r42_strong_controls/folds.csv) |
| r43 | 配對區間、區塊長度、分年及排除 2026H2 | [敏感度](analysis/r43_news_evidence.csv) |
| r44、r45 | 語氣強度及市況分組；固定 r39 的方向修正 | [r44 逐段](analysis/r44_news_salience/folds.csv) · [r45 逐段](analysis/r45_direction_offset/folds.csv) |
| r46、r53 | 官方開收盤價抽樣，拆出跳空與盤中報酬 | [r46 診斷](analysis/r46_gap_diagnostics.csv) · [r53 重訓逐段](analysis/r53_intraday_targets/folds.csv) |
| r47、r49、r59 | 新期間、同 12 檔回查、產業與逐日敏感度 | [r47](analysis/r47_frozen_rank/pooled.csv) · [r49](analysis/r49_population_check/pooled.csv) · [r59](analysis/r59_holdout_summary/forecast.csv) |
| r48、r50、r52 | 只用早期資料的 PCA、直接排序、非線性排序 | [r48](analysis/r48_pca_ablation/pooled.csv) · [r50](analysis/r50_rank_target/pooled.csv) · [r52](analysis/r52_nonlinear_rank/pooled.csv) |
| r51、r54、r55 | 標題類型、同業文字交換、正反案例 | [r51](analysis/r51_headline_types/pooled.csv) · [r54](analysis/r54_sector_placebo/pooled.csv) · [r55](analysis/r55_news_examples.csv) |
| r56、r57、r58、r60 | 波動率標準化、新聞截止、異常日、機率分數 | [r56](analysis/r56_volatility_sensitivity/pooled.csv) · [r57](analysis/r57_news_clock.csv) · [r58](analysis/r58_outlier_check.csv) · [r60](analysis/r60_probability_evidence.csv) |

[新聞完整分析、案例與重跑指令](NEWS_EVIDENCE.md) · [歷史與新期間的配對區間圖](figures/marketoracle/21_fresh_rank_intervals.png)
