# MarketOracle 新聞消融與驗證

[回實驗總表](ANALYSIS.md) · [全部圖表](FIGURES.md) · [正反案例](#case-studies) · [重跑](#reproduce)

本頁提供配對消融的設計、控制實驗與新期間分析。報告和簡報的主要數字可從實驗總表取用。

## 研究問題與對照方式

- 預測目標為今天收盤對上一交易日收盤的調整 log 報酬。09:00 版讀取前一收盤後到開盤前可取得的標題，沿用六段 walk-forward、34,092 筆樣本、687 個日期，並在驗證期選正則化。MSE 用全部樣本；方向準確率依原定義排除零報酬。股票集合沿用原專案固定的 50 檔。實驗不把前一日 13:30 版本的輸入與隔日 09:00 版本混作同一組比較。
- 主要比較固定臺指期、Nasdaq 及現貨特徵。r42 直接重建 r39 完整 Ridge 的 5.393，配對時只改新聞輸入。r41 用共用行情模型預測當日平均回報，再以個股特徵預測相對平均回報。Rank IC 是每個交易日計算預測與實現報酬的 Spearman 相關，再跨日期平均。
- 拿到適當時間的 FinMind 個股標題後，清理並去重；時間精度不明的整點標題沿原專案規則延後。標題使用事前定義的事件詞、固定 FinBERT 語氣與固定隨機投影，越晚接近開盤權重越高。r42 另外把新聞截止提早至 08:45，以確認最後十五分鐘不是結果的唯一來源。 [FinMind 新聞資料](https://finmind.github.io/v3/tutor/TaiwanMarket/Others/) · [FinBERT 模型卡](https://huggingface.co/yiyanghkust/finbert-tone-chinese) · [期交所交易時間](https://www.taifex.com.tw/cht/3/futDailyMarketReport) · [FRED Nasdaq 收盤資料](https://fred.stlouisfed.org/series/NASDAQCOM)
- 95% 區間對**相同日期的模型差**做配對，按原六段分層，以連續五個交易日為抽樣區塊，共 4,000 次。另檢查 1、10、20 日區塊、分年和移除 2026H2。既有六段曾用於研究探索，這些區間反映該回測的變動範圍，多組探索比較沒有做多重校正。 [敏感度原表](analysis/r43_news_evidence.csv)

## 相同模型加入新聞後的分數

| 基準與加入資訊 | 指標 | 無新聞 | 有新聞 | 增益與 95% 區間 |
|---|---|---:|---:|---|
| 只控制現貨，加入隔夜個股新聞（r40） | 方向準確率 | 50.90% | **51.62%** | +0.72 個百分點 [0.38, 1.06] |
| 只控制現貨，加入隔夜個股新聞（r40） | MSE×10⁴ | 6.432 | **6.406** | 降低 0.410% [0.277%, 0.543%] |
| 控制完整開盤前行情，加入個股標題（r42） | MSE×10⁴ | 5.393 | **5.380** | 降低 0.230% [0.083%, 0.372%] |
| 同一完整行情，新聞提早至 08:45 截止（r42） | MSE×10⁴ | 5.393 | **5.384** | 降低 0.170% [0.065%, 0.278%] |
| 相同市場預測與個股模型，加入個股標題（r41） | Rank IC | 0.1326 | **0.1476** | +0.0151 [0.0110, 0.0192] |
| 相同市場預測與個股模型，加入個股標題（r41） | MSE×10⁴ | 5.310 | **5.296** | 降低 0.268% [0.168%, 0.374%] |
| 最強無新聞方向分類器，加驗證期選出的新聞方向修正（r45） | 方向準確率 | **60.80%** | 60.69% | −0.11 個百分點 [−0.28, 0.06] |

現貨基準下，前一交易日 **13:30** 的個股標題帶來 0.079% 的 MSE 降幅，低於 09:00 版隔夜新聞的 0.410%。這兩列測試目標相同，新聞可見窗口不同。r44 額外加入語氣極值、早晚分段與弱市況交互項，測試 MSE 再降到 5.291。 [r40](analysis/r40_finbert/pooled.csv) · [r41](analysis/r41_stock_specific/pooled.csv) · [r42](analysis/r42_strong_controls/pooled.csv) · [r44](analysis/r44_news_salience/pooled.csv) · [r45](analysis/r45_direction_offset/pooled.csv)

![控制現貨特徵的新聞消融](figures/marketoracle/05_cash_news_pair.png)

## 為什麼可以把小幅增益歸到新聞內容

| r41 各組同用行情基準 | Rank IC | MSE×10⁴ |
|---|---:|---:|
| 不用新聞 | 0.13256 | 5.31035 |
| 只看新聞篇數和衰減後篇數 | 0.13404 | 5.30951 |
| 同日把個股新聞配給其他股票 | 0.13167 | 5.31144 |
| 沿用同檔股票前一交易日的新聞 | 0.13202 | 5.31223 |
| 正確配對當期個股標題 | **0.14762** | **5.29611** |

r42 的語氣版直接比較篇數版，MSE 低 **0.161%**（區間 0.059%～0.265%）；比較同日打亂配對版，低 **0.176%**（0.068%～0.284%）。這兩個對照在行情、樣本與決策時點相同的情況下，分別測量內容和股票配對的作用。 [逐段 Rank IC](analysis/r41_stock_specific/folds.csv) · [r42 配對對照](analysis/r42_strong_controls/pooled.csv)

| 歷史測試段 | 無新聞 IC | 加個股新聞 IC | 增量 |
|---|---:|---:|---:|
| 2024H1 | 0.0838 | 0.0887 | +0.0049 |
| 2024H2 | 0.0712 | 0.0920 | +0.0208 |
| 2025H1 | 0.1566 | 0.1618 | +0.0053 |
| 2025H2 | 0.1584 | 0.1754 | +0.0171 |
| 2026H1 | 0.2134 | 0.2267 | +0.0133 |
| 2026H2 | 0.1085 | 0.1418 | +0.0332 |

臺指期開盤相對前一日收盤的絕對變動 **≤0.5%** 的 282 日，r41 方向準確率多 **+0.55 個百分點**（0.11～1.02），Rank IC 增量 **+0.0241**。其餘 405 日的方向增量為 +0.08 個百分點，區間跨零，Rank IC 增量為 +0.0088。這支持新聞在行情方向較不明確時補充個股資訊的解讀。 [r44 分組](analysis/r44_news_salience/pooled.csv)

原專案的 20-seed 實驗也給出獨立的模型架構對照。r10 在 240 組驗證配對中有 164 組低於同架構純股價模型，平均的驗證 MSE／零報酬 MSE 低 0.268 個百分點。r26 的同業新聞相對 r10 又使驗證 MSE／零報酬 MSE 低 0.233 個百分點，合併測試 MSE 則沒有超過 r10。 [r10 20-seed](multi_seed/c10_seeds20/r10/compare_c10.md) · [r26 20-seed](multi_seed/c27_seeds20/compare_20seeds.txt)

更嚴格的同業對照（r54）固定日期、產業及每檔股票原本的篇數，只交換文字內容。只比較 28,684 筆有同業可換的測試資料，正確個股配對相對同業內容交換，Rank IC 由 0.1376 升至 **0.1499**（+0.0123，區間 0.0082～0.0163），MSE 低 **0.277%**（0.177%～0.378%）。若連同篇數一併交換，正確配對的 MSE 同樣低 0.261%。 [同業交換對照](analysis/r54_sector_placebo/pooled.csv)

只在 50 檔股票都有有效樣本的 516 天評分，r41 的 Rank IC 仍多 **+0.0135**（0.0091～0.0183），MSE 仍低 **0.248%**（0.134%～0.372%）。用 20 日區塊重抽，r42 正確配對相對全市場打亂的 MSE 降幅區間為 0.065%～0.292%。 [完整股票日對照](analysis/r49_population_check/pooled.csv) · [區塊長度敏感度](analysis/r43_news_evidence.csv)

![同產業文字交換對照](figures/marketoracle/09_sector_content_control.png)

[篇數、錯配與舊聞對照](figures/marketoracle/08_placebos.png) · [股票範圍與排序增益](figures/marketoracle/14_historical_population.png)

## 替代模型與新聞類型

改為直接預測每一天的個股標準化排名（r50），同一個線性模型不用新聞的 Rank IC 為 0.1463，加上個股標題與分段語氣強度後為 **0.1625**，增量 **+0.0162**（區間 0.0109～0.0213）。淺層梯度提升樹（r52）也由 0.1421 升到 0.1508，同日打亂則為 0.1400。用第一折訓練期的 39,395 則標題固定 PCA 投影（r48）後，沒有超過原隨機投影的排序成績。 [r50](analysis/r50_rank_target/pooled.csv) · [r52](analysis/r52_nonlinear_rank/pooled.csv) · [r48](analysis/r48_pca_ablation/pooled.csv)

| r51 標題篩選 | Rank IC | 相對同一無新聞基準的 MSE 降幅 |
|---|---:|---:|
| 不用新聞 | 0.1326 | — |
| 全部個股標題 | 0.1476 | 0.268% |
| 移除股價、漲跌、開收盤等回顧詞的標題 | 0.1415 | 0.117% [0.030%, 0.208%] |
| 僅留財報、營收、訂單、併購等基本面標題，並排除回顧及論壇 | 0.1378 | 0.096% [0.012%, 0.184%] |
| 僅留行情回顧類標題 | 0.1410 | 0.327% [0.175%, 0.476%] |

基本面組涵蓋的股票日較少（27.25%，全新聞為 67.07%），仍有正向增益。行情回顧也有訊號，因此完整標題的增益包含多種內容。詞彙規則只用於消融，無法精確辨識每篇新聞的敘事。 [新聞類型得分](analysis/r51_headline_types/pooled.csv) · [覆蓋率](analysis/r51_headline_types/coverage.csv)

[不同模型的排序增量](figures/marketoracle/24_learner_rank_comparison.png) · [標題類型](figures/marketoracle/10_headline_types.png)

## 穩健性補查

- 保留同一行情模型，新聞截止提前到 06:00，MSE 仍低 **0.214%**（區間 0.093%～0.335%）。進一步提前到目標日 00:00，降幅為 0.085%，區間 −0.014%～0.185%。[逐截止時間](analysis/r57_news_clock.csv)
- 排除實現報酬波動最大的 5% 交易日，r42 降幅為 **0.275%**。就算刻意移除對新聞最有利的十天，仍低 **0.139%**。r41 在這兩項檢查分別低 0.314%、0.188%。[異常日敏感度](analysis/r58_outlier_check.csv)
- 若先以各股已知的 20 日波動率標準化個股殘差，新聞加語氣強度仍改善同一標準化模型（Rank IC 0.1304 → 0.1486，MSE 降 0.477%），整體 MSE 5.442 高於 r44 的 5.291。[波動率敏感度](analysis/r56_volatility_sensitivity/pooled.csv)
- 用機率分數取代硬方向，現貨基準下加新聞的 Log Loss 低 0.193%（區間 0.101%～0.292%），Brier 低 0.262%。在完整期貨及 Nasdaq 分類器上，兩項損失都未見穩定改善。[機率分數](analysis/r60_probability_evidence.csv)

- 以同一參考價換算收盤價，r41 的平均相對價格絕對誤差從 1.57240% 降至 1.57085%，r42 從 1.58972% 降至 1.58922%。這提供與 log 報酬 MSE 同方向、幅度很小的價格尺度核對。[價格誤差](analysis/r58_outlier_check.csv)
- 歷史樣本排除半導體股後，r41 的 Rank IC 仍由 0.1221 升至 0.1371（增量 +0.0149，區間 0.0106～0.0195），MSE 仍低 0.217%。只排除台積電亦保有 +0.0152 的 IC 增量。這些是既定 50 檔股票內的分組核對。[產業與樣本敏感度](analysis/r49_population_check/pooled.csv)

[新聞截止](figures/marketoracle/11_headline_cutoff.png) · [排除特殊日期](figures/marketoracle/12_outlier_sensitivity.png) · [區塊長度](figures/marketoracle/13_bootstrap_blocks.png)

## 隔夜跳空與盤中診斷

固定每五個交易日抽一日，取得證交所官方開、收盤價。共 138 日、6,582 筆有效的上市股票樣本。用原本訓練來預測收盤對收盤的 r41 分數，在這批樣本分別核對兩段實際報酬。開盤價僅供計算結果。

| 核對的報酬 | 無新聞 Rank IC | 有新聞 Rank IC | 增量與區間 |
|---|---:|---:|---:|
| 收盤到收盤 | 0.1029 | 0.1192 | +0.0163 [0.0077, 0.0255] |
| 前一收盤到開盤 | 0.3034 | 0.3208 | +0.0174 [0.0097, 0.0258] |
| 開盤到當天收盤 | −0.0379 | −0.0272 | +0.0107 [0.0025, 0.0193] |

原收盤對收盤分數對開盤跳空的排序較強。它和盤中報酬的相關即使加新聞仍為負，因此這裡的增益不能當成盤中交易成績。這張表按連續三個抽樣日重抽區間，每個抽樣日約相隔五個交易日。 [開盤分解](analysis/r46_gap_diagnostics.csv)

r53 另外抓取 2023 年按相同步距抽出的 48 個交易日，為「隔夜跳空」與「開盤到收盤」分別重訓。兩組都維持相同開盤前行情輸入，股票開盤價只出現在目標值。

| 直接訓練的目標 | MSE×10⁴ 無新聞 → 有新聞 | 方向準確率 無新聞 → 有新聞 | Rank IC 無新聞 → 有新聞 |
|---|---:|---:|---:|
| 隔夜跳空 | 1.3130 → 1.3138 | **69.12% → 69.49%** | 0.3019 → 0.3079 |
| 開盤到收盤 | 4.3272 → 4.3370 | 50.76% → 50.67% | 0.0609 → 0.0590 |

直接預測跳空時，新聞方向增益為 +0.37 個百分點（區間 +0.05～+0.73），排序增量 +0.0060（0.0013～0.0109），MSE 持平。改以盤中報酬為目標後，這組新聞特徵沒有帶來增益。據此，主要結論限定在本文的**開盤前收盤對收盤預測**。 [分開重訓與同日打亂對照](analysis/r53_intraday_targets/pooled.csv)

![分開預測跳空與盤中報酬](figures/marketoracle/19_retrained_horizons.png)

<a id="fresh-evidence"></a>

## 新期間檢查

凍結最後一折的訓練、驗證與正則化。股票依 2026 年第一季標題量選取同 12 檔；兩段的參數與驗證分數相同。第一段下載遇到 API 額度，之後補齊第二段，兩段合計 24 個交易日、288 筆。 [整合表](ANALYSIS.md#holdout) · [證交所日報](https://www.twse.com.tw/zh/exchangeReport/MI_INDEX?response=html) · [FinMind 額度](https://finmind.github.io/Pricing/)

| 新期間 | 股票日 | r40 回歸 MSE 相對降幅 | r40 方向分類 DA 變化 | r41 Rank IC 變化 |
|---|---:|---:|---:|---:|
| 11/09～11/27 | 180 | +0.801% | 0.00 個百分點 | −0.0615 |
| 11/30～12/10 | 108 | −0.146% | −1.90 個百分點 | −0.0524 |
| **合計** | **288** | **+0.586%** | **−0.71 個百分點** | **−0.0581** |

MSE 欄正值代表誤差下降。第一段 r40 的 MSE 降幅區間為 0.205%～1.731%，第二段跨零。r41 合計排序差的五日區塊區間為 −0.1219～−0.0041；24 日中有 8 日排序改善。同樣 12 檔在歷史期的排序差則為 +0.0135（0.0040～0.0231）。第一段逐次排除任一日，排序差的點估計仍為負。這些結果顯示，歷史排序增益在這 24 日沒有重現。 [回歸與方向](analysis/r59_holdout_summary/forecast.csv) · [排序區間](analysis/r59_holdout_summary/ranking.csv) · [同股票歷史比較](analysis/r49_population_check/pooled.csv)

![同 12 檔股票的歷史與新期間排序](figures/marketoracle/21_fresh_rank_intervals.png)

<a id="case-studies"></a>

## 報告可用的兩個例子

下表從 r41 成對預測中，分別選取新聞帶來最大向上修正且改善、最大向下修正但失準的案例。摘要是當時可見的部分標題，模型使用的是整個窗口的聚合特徵。 [案例及可見時間](analysis/r55_news_examples.csv)

| 目標日、股票 | 當時可見的新聞摘要 | 無新聞預測 | 加新聞預測 | 實際 log 報酬 |
|---|---|---:|---:|---:|
| 2026-09-10 世芯-KY（3661） | 05:08 有關 N3 出貨放量及 8 月營收成長的新聞 | −0.58% | +0.54% | +3.77% |
| 2026-08-18 富邦金（2881） | 前一晚有關 7 月轉虧和營收年減的新聞 | +0.02% | −0.63% | +3.14% |

[六個新聞修正實例圖](figures/marketoracle/23_case_examples.png)

## 報告措辭

本研究的證據關於**預測上的額外資訊**，以同模型、同資訊截止與同樣本的消融衡量。可以主張隔夜個股新聞對預測誤差及股票相對排序有小幅增益，並說明最強方向準確率仍由行情分類器取得。關於公司新聞文字含有股價相關資訊的解讀，可與 Tetlock、Saar-Tsechansky、Macskassy 的個股新聞研究對照。 [Tetlock 等，Journal of Finance，2008](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1540-6261.2008.01362.x)

<a id="reproduce"></a>

## 重跑與核對

從 MarketOracle 根目錄執行。歷史行情與新期間資料均隨分支提供，檔案用途見[資料清單](DATASETS.md)。可直接使用已提交的編碼。GPU 只用於預先編碼，匹配的回歸與分類在 CPU 上可重跑。

```bash
PUBLIC=data/raw/Dataset/external
EMB=outputs/r40_finbert/headlines.npz
# 如需從原始標題重新編碼，可執行下列指令。
# python scripts/analysis/r40_encode_headlines.py --out "$EMB"
python scripts/analysis/r40_news_ablation.py --public "$PUBLIC" --representations "$EMB" --out reports/analysis/r40_finbert --scratch outputs/r40_finbert
python scripts/analysis/r41_stock_specific.py --public "$PUBLIC" --emb "$EMB" --out reports/analysis/r41_stock_specific --scratch outputs/r41_stock_specific
python scripts/analysis/r42_strong_controls.py --public "$PUBLIC" --emb "$EMB" --out reports/analysis/r42_strong_controls --scratch outputs/r42_strong_controls
python scripts/dev/check_news_ablation.py
```

時間檢查涵蓋 13:30、08:45、09:00 邊界、整點時間延後、同業重複與移除未來新聞。亦核對原六段樣本數及 r39 基準回放。


新期間的固定資料快照位於 `outputs/r40_public`。使用已提交的快照即可重跑，以下下載指令供補抓資料時使用。455 個 FinMind 股票日期請求可分段執行，下載器會跳過已有檔案。24 日樣本的有效股價由 TWSE 日報核對，編碼與模型仍用相同設定。 [FinMind 額度說明](https://finmind.github.io/Pricing/)

```bash
for group in cash related corporate; do
  python scripts/analysis/r40_fetch_holdout.py --out outputs/r40_public "$group"
done
python scripts/analysis/r40_fetch_news.py --raw data/raw/Dataset/external --out outputs/r40_public/news_daily --end 2026-12-10
python scripts/analysis/r40_frozen_holdout.py --public "$PUBLIC" --fresh outputs/r40_public --representations "$EMB" --first-target 2026-11-30 --last-target 2026-12-10 --out reports/analysis/r59_fresh_finbert.csv
python scripts/analysis/r47_frozen_rank.py --public "$PUBLIC" --fresh outputs/r40_public --emb "$EMB" --first-target 2026-11-30 --last-target 2026-12-10 --out reports/analysis/r59_fresh_rank
python scripts/analysis/r59_combine_holdouts.py --reports reports/analysis --out reports/analysis/r59_holdout_summary
```
