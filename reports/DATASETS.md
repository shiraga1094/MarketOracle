# MarketOracle 資料與重現指南

從 [實驗總表](ANALYSIS.md) 可查閱結果與逐輪索引。[新聞增量證據](NEWS_EVIDENCE.md#reproduce) 收錄主要模型重跑方式，[圖件索引](FIGURES.md) 收錄英文圖與中文圖說。

| 路徑 | 內容與用途 |
| --- | --- |
| `data/raw/Dataset/external/` | 歷史個股行情、公司行動、個股與市場新聞。r38 起另用 `taifex/TX/` 的臺灣期交所日夜盤成交資料及 `fred/NASDAQCOM.csv` 的 Nasdaq 綜合指數。 |
| `outputs/r40_public/` | 新期間公開資料固定快照。包含證交所行情、櫃買、期交所、公司事件、FRED 與 FinMind 新聞。股票名單見 `news_daily/universe.json`，合併評估期為 2026-11-09 至 2026-12-10。 |
| `outputs/r46_cash_open/`、`outputs/r53_cash_train/` | 按日期儲存的證交所現股開收盤快照及採樣日期表，供跳空與盤中目標分析。 |
| `outputs/r40_finbert/*.npz`、`outputs/r48_pca/*.npz` | 歷史及新期間的標題編碼、情緒特徵與 PCA 消融輸入。 |
| `outputs/r40_finbert/predictions.csv.gz`、`outputs/r40_lexical/predictions.csv.gz`、`outputs/r41_stock_specific/predictions.csv.gz`、`outputs/r42_strong_controls/predictions.csv.gz` | 歷史樣本的逐筆預測，供配對檢定、案例核對與重算部分圖表。 |
| `reports/analysis/` | 逐輪彙總 CSV、配對差值及新期間評估結果。 |
| `scripts/analysis/` | r37–r60 實驗、下載、編碼與製圖程式。 |

## 從 Git checkout 核對

在 repo 根目錄使用已安裝 [requirements.txt](../requirements.txt) 依賴的 Python 執行。以下指令使用分支內的資料，並把驗證結果寫到暫存目錄。

```bash
python scripts/dev/check_news_ablation.py
workdir=$(mktemp -d)
python scripts/analysis/r39_preopen.py --public data/raw/Dataset/external --out "$workdir/r39.csv"
python scripts/analysis/r59_combine_holdouts.py --reports reports/analysis --out "$workdir/r59"
```

r39 結果對照 [歷史基準](analysis/r39_preopen.csv)。新期間合併結果對照 [r59 匯總資料](analysis/r59_holdout_summary/)。
