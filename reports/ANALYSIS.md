# MarketOracle 實驗總表

[資料清單與重跑方式](DATASETS.md)

本頁是組員撰寫報告與簡報時的數字入口。主題是 **隔夜個股新聞能否在既有行情之外，提供額外股價預測資訊**。每個表格都標明樣本、比較對象和原始結果。

[主結果](#main-results) · [新期間](#holdout) · [模型與指標](#protocol) · [每輪成績](#run-scores) · [原始實驗索引](#experiment-index) · [完整新聞證據](NEWS_EVIDENCE.md) · [31 張圖表](FIGURES.md)

<a id="main-results"></a>

## 1. 主結果表（Main Table）

**表 1｜歷史六折樣本外測試。** 50 檔股票、687 個交易日、34,092 筆股票日。每組先列基準，再列對應的新聞模型。各列均以目標日開盤前可用的資訊預測收盤報酬。基準與新聞模型採用相同的測試樣本。

| 任務 | 模型 | 新聞 | MSE×10⁴ ↓ | 方向準確率 ↑ | Rank IC ↑ | 相對同組基準的變化（95% CI） | 原始結果 |
|---|---|:---:|---:|---:|---:|---|---|
| 報酬參考基準 | 預測零報酬 | 無 | 6.384 | — | — | — | [歷史基準](analysis/r38_overnight.csv) |
| 報酬參考基準 | 現貨＋臺指期夜盤 Ridge | 無 | 5.824 | — | — | — | [r38](analysis/r38_overnight.csv) |
| 報酬 · 外部方法 | **基準：LightGBM（完整行情）** | 無 | 5.732 | — | — | — | [r61](analysis/r61_lightgbm/pooled.csv) |
| 報酬 · 外部方法 | LightGBM＋個股標題特徵 | 有 | 5.712 | — | — | MSE 降 0.344%［−0.102%，+0.793%］ | [r61](analysis/r61_lightgbm/pooled.csv) |
| 報酬 · 現貨組 | **基準：現貨 Ridge** | 無 | 6.432 | — | — | — | [r40](analysis/r40_finbert/pooled.csv) |
| 報酬 · 現貨組 | 現貨 Ridge＋個股新聞 | 有 | **6.406** | — | — | MSE 降 0.410%［0.277%，0.543%］ | [r40](analysis/r40_finbert/pooled.csv) |
| 報酬 · 完整行情組 | **基準：現貨＋臺指期＋Nasdaq Ridge** | 無 | 5.393 | — | — | — | [r42](analysis/r42_strong_controls/pooled.csv) |
| 報酬 · 完整行情組 | 完整行情 Ridge＋個股標題及 FinBERT | 有 | **5.380** | — | — | MSE 降 0.230%［0.083%，0.372%］ | [r42](analysis/r42_strong_controls/pooled.csv) |
| 方向 · 外部方法 | **基準：LightGBM（完整行情）** | 無 | — | 59.74% | — | — | [r61](analysis/r61_lightgbm/pooled.csv) |
| 方向 · 外部方法 | LightGBM＋個股標題特徵 | 有 | — | 60.10% | — | +0.355 個百分點［+0.009，+0.729］ | [r61](analysis/r61_lightgbm/pooled.csv) |
| 方向 · 現貨組 | **基準：現貨 Logistic** | 無 | — | 50.90% | — | — | [r40](analysis/r40_finbert/pooled.csv) |
| 方向 · 現貨組 | 現貨 Logistic＋個股新聞 | 有 | — | **51.62%** | — | +0.72 個百分點［+0.38，+1.06］ | [r40](analysis/r40_finbert/pooled.csv) |
| 方向 · 完整行情組 | **基準：完整行情 Logistic** | 無 | — | **60.80%** | — | — | [r45](analysis/r45_direction_offset/pooled.csv) |
| 方向 · 完整行情組 | 完整行情 Logistic＋新聞方向修正 | 有 | — | 60.69% | — | −0.11 個百分點［−0.28，+0.06］ | [r45](analysis/r45_direction_offset/pooled.csv) |
| 排序 | **基準：純行情線性排序模型** | 無 | — | — | 0.1463 | — | [r50](analysis/r50_rank_target/pooled.csv) |
| 排序 | 同一排序模型＋個股標題及新聞強度 | 有 | — | — | **0.1625** | +0.0162［+0.0109，+0.0213］ | [r50](analysis/r50_rank_target/pooled.csv) |

LightGBM 是外部已發表方法，使用相同台股資料重訓。其 Rank IC 由回歸分數計算，限兩版本都能計算相關的 685 個交易日。 [NeurIPS 2017 論文](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) · [重跑方式](DATASETS.md#lightgbm-外部基準)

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

<a id="run-scores"></a>

## 5. 每輪實驗成績

### r00～r36 原始實驗

驗證差異沿用原表的 MSE／零報酬 MSE 百分點，括號為勝出配對數。測試欄為 MSE×10⁴，括號是原表的 p 值。DA 是測試方向準確率。斜線依序為 LSTM／Transformer。各輪的逐折、逐 seed 指標存於[原始結果目錄](runs/)。

| 實驗 | 改了什麼（相對誰） | 驗證差異（贏幾對） | 測試 LSTM / Transformer（p） | 測試 DA % | 分析 |
|---|---|---|---|---|---|
| 只看股價 | 同一個網路拿掉新聞（所有實驗共用，r02、r04 除外） | — | 6.403 / 6.374 | 51.20 / 51.48 | baseline |
| 明天＝今天 | 預測隔天報酬 = 0 | — | 6.384 | — | baseline |
| `r00` | 重跑組員版本 | — | 6.398（0.16）/ 6.371（0.40） | 50.97 / 51.13 | 跟組員差 ≤ 0.01。新聞 − 股價的驗證差只有 −0.064，在雜訊內 |
| `r01` | 股價預測 + g × 新聞修正（r00） | +0.027（26/60） | 6.389（0.047）/ 6.371（0.48） | 51.16 / 51.62 | 學到的 g ≈ 0（−0.005、+0.002），模型自己不用新聞 |
| `r02` | 目標改成扣大盤的報酬（r00） | +0.44（13/60） | 6.374（0.38）/ 6.361（0.61） | 50.49 / 50.60 | 原版預測跟隔天大盤相關 0.05，扣掉大盤後這部分沒了 |
| `r03` | encoder FinBERT → bge-m3（r00） | +0.25（21/60） | 6.375（0.13）/ 6.366（0.21） | 51.31 / 51.25 | 見發現 2 |
| `r04` | 改用 LightGBM | 新聞版贏股價版 15/30 | 6.371（0.39） | 51.15 | 2 段最佳迭代只有 1～5，等於只猜平均 |
| `r05` | 拿掉論壇和網誌（r00） | −0.030（32/60） | 6.407（0.39）/ 6.371（0.52） | 51.00 / 51.17 | 雜訊內。拿掉的是 15.6% 的新聞 |
| `r06` | 截止 13:30 → 隔天 09:00（r00） | +0.028（29/60） | 6.354（0.032）/ 6.362（0.13） | 51.58 / 51.25 | 單獨看沒提升：多拿到的收盤後新聞被一週平均稀釋（見發現 1） |
| `r07` | 只用截止前 24 小時（r06） | −0.055（34/60） | 6.382（0.081）/ 6.352（0.078） | 51.82 / 51.71 | 36.2% 的樣本因此沒有新聞 |
| `r08` | 拿掉論壇（r07） | +0.052（20/60） | 6.370（0.023）/ 6.364（0.36） | 51.58 / 51.87 | 24 小時內新聞本來就少，再拿掉後 41.7% 沒新聞 |
| `r09` | 改回一週，依新舊加權，半衰期 0.5 天（r07） | **−0.143（35/60）** | 6.356（0.019）/ 6.348（0.16） | 51.97 / 51.83 | 唯一明確的提升；沒新聞的樣本回到 3.7% |
| `r10` | 半衰期 0.25 天（r09） | −0.026（29/60） | 6.348（0.027）/ 6.343（0.0043） | 52.06 / 51.90 | 跟 r09 分不出來 |
| `r11` | 半衰期 1 天（r09） | +0.053（25/60） | 6.356（0.012）/ 6.351（0.021） | 51.94 / 51.65 | 半衰期越長越差 |
| `r12` | 拿掉論壇（r10） | +0.060（24/60） | 6.350（0.036）/ 6.351（0.14） | 51.78 / 51.96 | 加權後，論壇最近幾小時的貼文是有用的 |
| `r13` | encoder 換 bge-m3（r10） | **+0.282（18/60）** | 6.349（0.025）/ 6.336（0.019） | 52.04 / 51.74 | 驗證變差最多，測試卻最好，見發現 4 |
| `r14` | 半衰期讓模型自己學（r10） | −0.025（30/60） | 6.334（0.014）/ 6.362（0.27） | 52.17 / 51.96 | 學到 0.14～0.33 天，平均 0.26，停在起點附近 |
| `r15` | 新聞上限 50 → 100 則（r10） | +0.044（31/60） | 6.354（0.022）/ 6.355（0.10） | 52.00 / 51.82 | 多出的新聞權重約 2e-6，當作雜訊大小 |
| `r16` | dropout 0.4 → 0.2（r10） | +0.048（31/60） | 6.344（0.016）/ 6.345（0.042） | 52.13 / 52.41 | 雜訊內 |
| `r17` | 拿掉新聞平均項，只留 attention（r10） | −0.013（34/60） | 6.368（0.0012）/ 6.351（0.089） | 51.88 / 52.36 | 雜訊內 |
| `r18` | 模型寬度 64 → 128（r10） | −0.020（32/60） | 6.375（0.0057）/ 6.334（0.043） | 51.98 / 52.45 | 雜訊內 |
| `r19` | 加開高低輔助損失（r10） | **+0.110（22/60）** | 6.342（0.012）/ 6.353（0.25） | 52.24 / 52.05 | 變差 |
| `r20` | 學習率 3e-4 → 1e-3（r10） | −0.011（31/60） | 6.338（0.0075）/ 6.364（0.37） | 52.09 / 51.81 | 雜訊內 |
| `r21` | 加 LLM 分成大盤的新聞，每個樣本最多 20 則（r10） | **+0.064（21/60）** | 6.409（0.37）/ 6.321（0.015） | 52.44 / 51.74 | 2024～2025 四段只贏 4/40；2026 兩段贏 17/20（LSTM 2026H2 0.951 對 0.965）。大盤新聞 2023 每季約 600 則，2026 約 1,800 則 |
| `r22` | 再加同產業類別的產業新聞，每個樣本最多 30 則（r21） | **−0.380（41/60）** | 6.380（0.11）/ 6.391（0.62） | 52.48 / 52.14 | 驗證提升最大（對 r10 −0.31）；2024H2、2025H1 贏 18/20。測試卻比 r10 差（6.348 / 6.343），驗證和測試又方向相反 |
| `r22s` | 對照組：產業新聞換成另一個隨機產業的（r22） | **+0.292（27/60）** | — | — | 換掉產業後提升大多消失；對 r21 只剩 −0.083，雜訊內。新聞量相近（每樣本 45.0 對 47.5 則） |
| `r22v` | 產業新聞只留第二次 LLM 確認為「整個產業／同業多家」的（r22） | **+0.352（17/60）** | 6.423（0.58）/ 6.372（0.46） | 52.31 / 51.95 | 產業新聞從約 10 則剩約 2 則（34,902 則留 11,455）；驗證 98.641，回到 r21（98.669）的水準。r22 的提升來自被判成「一家公司」或「清單類」的那 2/3 |
| `r23` | 再加 LLM 標為相關公司或目標公司的新聞，每個樣本最多 30 則（r22） | **+0.218（23/60）** | 6.377（0.080）/ 6.407（0.75） | 52.02 / 52.46 | 每樣本新聞 47.5 → 66.8 則。r22 提升最多的 2024H2 兩模型 0/10。這批新聞手標只有約一半對（見新聞配對） |
| `r24` | 規劃中的新聞篩選 | — | — | — | 未執行 |
| `r25` | 不用 LLM：加同證交所產業類別其他股票自己的新聞，每個樣本最多 30 則（r21） | **−0.542（50/60）** | 6.394（0.19）/ 6.419（0.76） | 52.58 / 52.41 | 12 格（2 模型 × 6 段）每格都贏至少 3/5。對 r22 −0.160（標準誤 0.119，38/60）。每樣本新聞 37.3 → 60.6 則 |
| `r26` | 拿掉大盤新聞，只留同業新聞（r25） | **+0.208（32/60）** | 6.353（0.034）/ 6.361（0.37） | 52.20 / 52.26 | 2024H1～2025H2 大多變好（LSTM −0.345、−0.301、+0.061、−1.042），2026 兩段變差（LSTM +0.418、+1.780；Transformer 2026H2 +2.696）。對 r10 −0.264（標準誤 0.061，42/60）。每樣本新聞 40.8 則。見 r26 |
| `r27` | 每則新聞加一個學得的來源向量（自己／大盤／同業），起點為 0（r25） | +0.023（27/60） | 6.393（0.24）/ 6.387（0.62） | 52.44 / 52.41 | 雜訊內（標準誤 0.045）。來源向量訓練後長度只有 0.02～0.22，時間向量是 7.8：最佳 epoch 1～3 就停，來源向量沒學動，所以這輪沒有測到「讓模型知道來源」。見 r27 |
| `r27b` | 來源向量起點改成隨機值，跟時間向量一樣（r27） | −0.048（32/60） | 6.407（0.38）/ 6.419（0.78） | 52.59 / 52.48 | 對 r25 −0.023（標準誤 0.105），分不出來；2026H2 預測值更大（LSTM 標準差 10.70）。見 r27 |
| `r28` | 每種來源一個可學的權重，乘在新舊權重上（r25） | +0.127（26/60） | 6.396（0.24）/ 6.391（0.65） | 52.27 / 52.03 | 標準誤 0.104，分不出來。學到同業權重偏低、大盤在 2026H2 那段偏高；2026H2 預測值沒變小。見 r28 |
| `r29a` | 同業新聞上限 30 → 15 則（r26） | +0.017（28/60） | 6.380（0.13）/ 6.366（0.40） | 52.41 / 52.10 | 標準誤 0.057，分不出來；對 r10 −0.247（49/60）。每樣本新聞 40.8 → 29.6 則。見 r29 |
| `r29b` | 同業新聞上限 30 → 50 則（r26） | +0.100（23/60） | 6.351（0.053）/ 6.347（0.067） | 52.25 / 52.16 | 標準誤 0.051，略差；對 r10 −0.164（41/60）。每樣本 54.4 則。測試最接近 r10。見 r29 |
| `r30` | 同業新聞依 2019～2022 報酬相關加權，除以平均相關（r26） | −0.004（29/60） | 6.361（0.060）/ 6.352（0.17） | 52.32 / 52.46 | 標準誤 0.036，分不出來。權重 5%～95% 只在 0.73～1.31。對 r10 −0.268（42/60）。見 r30 |
| `r31` | 相關權重改成 4 次方再正規化（r30） | **+0.080（20/60）** | 6.355（0.034）/ 6.358（0.26） | 52.44 / 52.05 | 對 r26 +0.076（標準誤 0.033，21/60），變差。權重 5%～95% 拉開到 0.22～2.21。見 r30 |
| `r32` | 同業改成 2019～2022 報酬相關最高的 5 檔，不看產業類別（r26） | −0.052（27/60） | 6.379（0.065）/ 6.381（0.66） | 52.37 / 51.91 | 標準誤 0.075，分不出來；各段方向相反（2024 兩段變差，2025H1、2026H2 變好）。對 r10 −0.316。見 r30 |
| `r33` | 股價特徵加「同產業其他股票的平均報酬」當天與 5 天（r10） | −0.076（38/60） | 6.352（0.0070）/ 6.374（0.40） | 52.01 / 52.16 | 標準誤 0.059，分不出來。只看股價的模型也重訓：驗證 +0.066（26/60），測試 LSTM 6.444（原 6.403）。見 r33 |
| `r34` | 同上，加在 r26（r26） | +0.019（30/60） | 6.382（0.065）/ 6.412（0.89） | 52.24 / 52.50 | 標準誤 0.079，分不出來。對 r33 −0.170（標準誤 0.082，39/60）：知道同業漲跌後，同業新聞仍有提升。見 r33 |
| `r35` | 同業新聞只用到今天 13:30，自己的新聞仍到隔天 09:00（r26） | **+0.349（9/60）** | 6.347（0.021）/ 6.341（0.0030） | 52.31 / 52.13 | 標準誤 0.055，12 格（2 模型 × 6 段）平均有 11 格變差。對 r10 +0.085（31/60），同業新聞的提升全部消失。測試反而是目前最低，但驗證明確變差。見 r33 |
| `r36` | 同業新聞只用今天收盤後到隔天 09:00（r26） | −0.037（36/60） | 6.358（0.040）/ 6.354（0.22） | 52.37 / 52.26 | 標準誤 0.051，分不出來。每樣本新聞 40.8 → 33.0 則。對 r10 −0.301（43/60），對 r35 −0.386（50/60）。見 r33 |

### r37～r61 追加實驗

每個編號各列一筆。除另註外，報酬誤差均為測試 MSE×10⁴，箭頭由基準指向比較方法。診斷輪列出實際計算的指標。CSV 保留各輪的其他變體與樣本數，程式欄連到該輪入口。

| Run | 比較 | 測試成績或診斷結果 | 原始數據 | 程式 |
|---|---|---|---|---|
| r37 | 現貨 Ridge／加開盤前個股詞彙 | MSE 6.432 → 6.427；DA 49.92% → 49.96% | [CSV](analysis/r37_local_ridge.csv) | [Python](../scripts/analysis/r37_local_ridge.py) |
| r38 | 純現貨／臺指期夜盤／加 Nasdaq 與個股反應 | MSE 6.432／5.824／5.671 | [CSV](analysis/r38_overnight.csv) | [Python](../scripts/analysis/r38_overnight.py) |
| r39 | 盤前完整行情 Ridge 與 Logistic | Ridge MSE 5.393；精簡 Logistic DA 60.80% | [CSV](analysis/r39_preopen.csv) | [Python](../scripts/analysis/r39_preopen.py) |
| r40 | 現貨／加隔夜新聞 | MSE 6.432 → 6.406；分類 DA 50.90% → 51.62% | [FinBERT](analysis/r40_finbert/pooled.csv) · [詞彙](analysis/r40_lexical/pooled.csv) | [Python](../scripts/analysis/r40_news_ablation.py) |
| r41 | 個股相對報酬，純行情／加個股新聞 | MSE 5.310 → 5.296；Rank IC 0.1326 → 0.1476 | [CSV](analysis/r41_stock_specific/pooled.csv) | [Python](../scripts/analysis/r41_stock_specific.py) |
| r42 | 完整行情 Ridge／加個股 FinBERT | MSE 5.393 → 5.380；降 0.230% | [CSV](analysis/r42_strong_controls/pooled.csv) | [Python](../scripts/analysis/r42_strong_controls.py) |
| r43 | 新聞效果對區塊長度的敏感度 | 現貨組 MSE 降 0.410%；用 5 日區塊的 95% CI 為 0.277%～0.543% | [CSV](analysis/r43_news_evidence.csv) | [Python](../scripts/analysis/r43_news_evidence.py) |
| r44 | r41／加新聞與市況交互項 | MSE 5.296 → 5.291；Rank IC 0.1476 → 0.1509 | [CSV](analysis/r44_news_salience/pooled.csv) | [Python](../scripts/analysis/r44_news_salience.py) |
| r45 | 完整行情分類／新聞修正 | DA 60.80% → 60.69% | [CSV](analysis/r45_direction_offset/pooled.csv) | [Python](../scripts/analysis/r45_direction_offset.py) |
| r46 | 6,582 筆現股開盤診斷 | 跳空 Rank IC 0.3034 → 0.3208；跳空 DA 68.42% → 68.24% | [CSV](analysis/r46_gap_diagnostics.csv) | [Python](../scripts/analysis/r46_gap_diagnostics.py) |
| r47 | 第一段新期間的凍結排序模型 | 180 筆，Rank IC 0.3627 → 0.3011 | [CSV](analysis/r47_frozen_rank/pooled.csv) | [Python](../scripts/analysis/r47_frozen_rank.py) |
| r48 | r41 隨機投影／PCA 16／PCA 64 | Rank IC 0.1476／0.1453／0.1425 | [CSV](analysis/r48_pca_ablation/pooled.csv) | [Python](../scripts/analysis/r48_pca_ablation.py) |
| r49 | 新期間同一批 12 檔的歷史回查 | 8,150 筆，Rank IC 0.1422 → 0.1557 | [CSV](analysis/r49_population_check/pooled.csv) | [Python](../scripts/analysis/r49_population_check.py) |
| r50 | 直接預測個股排名，無／有新聞 | Rank IC 0.1463 → 0.1625 | [CSV](analysis/r50_rank_target/pooled.csv) | [Python](../scripts/analysis/r50_rank_target.py) |
| r51 | 純行情／只加基本面新聞 | MSE 5.310 → 5.305；Rank IC 0.1326 → 0.1378 | [CSV](analysis/r51_headline_types/pooled.csv) | [Python](../scripts/analysis/r51_headline_types.py) |
| r52 | 非線性排序，無／有新聞 | Rank IC 0.1421 → 0.1508 | [CSV](analysis/r52_nonlinear_rank/pooled.csv) | [Python](../scripts/analysis/r52_nonlinear_rank.py) |
| r53 | 分開訓練跳空與盤中報酬，6,582 筆 | 跳空 DA 69.12% → 69.49%；盤中 DA 50.76% → 50.67% | [CSV](analysis/r53_intraday_targets/pooled.csv) | [Python](../scripts/analysis/r53_intraday_targets.py) |
| r54 | 固定同業新聞篇數後，交換文字／正確配對 | 28,684 筆，MSE 降 0.277%；Rank IC 0.1376 → 0.1499 | [CSV](analysis/r54_sector_placebo/pooled.csv) | [Python](../scripts/analysis/r54_sector_placebo.py) |
| r55 | 逐筆預測修正案例 | 6 例。例 3661 預測 −0.58% → +0.54%，實際 +3.77% | [CSV](analysis/r55_news_examples.csv) | [Python](../scripts/analysis/r55_news_examples.py) |
| r56 | 波動率標準化後，無／有新聞 | MSE 5.468 → 5.449；Rank IC 0.1304 → 0.1451 | [CSV](analysis/r56_volatility_sensitivity/pooled.csv) | [Python](../scripts/analysis/r56_volatility_sensitivity.py) |
| r57 | 純行情／新聞截止 06:00 | MSE 5.393 → 5.381；降 0.214% | [CSV](analysis/r57_news_clock.csv) | [Python](../scripts/analysis/r57_news_clock.py) |
| r58 | r42 排除十個最有利交易日 | 剩 677 日，MSE 仍降 0.139% | [CSV](analysis/r58_outlier_check.csv) | [Python](../scripts/analysis/r58_outlier_check.py) |
| r59 | 合併兩段新期間，288 筆 | MSE 16.484 → 16.388；DA 68.93% → 68.21%；Rank IC 0.2557 → 0.1976 | [回歸與方向](analysis/r59_holdout_summary/forecast.csv) · [排序](analysis/r59_holdout_summary/ranking.csv) | [完整重跑](../scripts/analysis/run_r59_holdout.sh) · [合併](../scripts/analysis/r59_combine_holdouts.py) |
| r60 | 現貨方向分類，無／有新聞 | Log Loss 0.69638 → 0.69504；Brier 0.25157 → 0.25091 | [CSV](analysis/r60_probability_evidence.csv) | [Python](../scripts/analysis/r60_probability_evidence.py) |
| r61 | 完整行情 LightGBM，無／有新聞 | MSE 5.732 → 5.712；DA 59.74% → 60.10%；685 日 Rank IC 0.0860 → 0.1094 | [CSV](analysis/r61_lightgbm/pooled.csv) | [Python](../scripts/analysis/r61_lightgbm.py) |

### 多 seed、校準與收盤對照

下表列新聞模型的彙總測試成績。MSE 與 DA 依序為 LSTM／Transformer。

| Run | MSE×10⁴ | DA | 原始數據 |
|---|---:|---:|---|
| c10_seeds20/r00 | 6.384／6.370 | 51.08%／51.02% | [CSV](multi_seed/c10_seeds20/r00/pooled_metrics.csv) |
| c10_seeds20/r10 | 6.349／6.350 | 51.96%／52.07% | [CSV](multi_seed/c10_seeds20/r10/pooled_metrics.csv) |
| c22_seeds20/r21 | 6.389／6.373 | 52.43%／52.24% | [CSV](multi_seed/c22_seeds20/r21/pooled_metrics.csv) |
| c22_seeds20/r22 | 6.405／6.387 | 52.53%／52.59% | [CSV](multi_seed/c22_seeds20/r22/pooled_metrics.csv) |
| c25_seeds20/r25 | 6.394／6.420 | 52.62%／52.54% | [CSV](multi_seed/c25_seeds20/r25/pooled_metrics.csv) |
| c26_calib/r10c | 6.386／6.375 | 51.65%／51.51% | [CSV](multi_seed/c26_calib/r10c/pooled_metrics.csv) |
| c26_calib/r25c | 6.393／6.415 | 52.39%／52.26% | [CSV](multi_seed/c26_calib/r25c/pooled_metrics.csv) |
| k_close/k10 | 6.376／6.371 | 51.40%／51.20% | [CSV](multi_seed/k_close/k10/pooled_metrics.csv) |
| k_close/k25 | 6.385／6.403 | 51.42%／51.38% | [CSV](multi_seed/k_close/k25/pooled_metrics.csv) |
| c27/r26（20 seeds） | 6.360／6.358 | 52.38%／52.26% | [原始詳表](ANALYSIS_HISTORY.md#c27r26-用-20-個-seed) |

隨機同業對照 c25/r25s（5 seeds）相對 r25 的驗證 MSE／零報酬 MSE 差值為 +0.515 個百分點（標準誤 0.117，贏 21/60）。隨機產業對照 r22s 的驗證分數見上表。 [歷史詳表](ANALYSIS_HISTORY.md)

<a id="experiment-index"></a>

## 6. 原始實驗索引

### r00～r36 與多 seed 確認

早期總表含原始 LSTM／Transformer、驗證配對及逐段分析。r10 的 20-seed 新聞對純股價驗證配對有 **164/240** 改善；r26 加同業新聞對 r10 的驗證 MSE／零報酬 MSE 再低 **0.233 個百分點**，合計測試 MSE 未超過 r10。[原始總表及多 seed 詳表](ANALYSIS_HISTORY.md) · [設定與 config](../EXPERIMENTS.md)

### r37～r61 追加實驗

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
