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
| `scripts/analysis/` | r37–r61 實驗、下載、編碼與製圖程式。 |

## 從 Git checkout 核對

在 repo 根目錄使用已安裝 [requirements.txt](../requirements.txt) 依賴的 Python 執行。以下指令使用分支內的資料，並把驗證結果寫到暫存目錄。

```bash
python scripts/dev/check_news_ablation.py
workdir=$(mktemp -d)
python scripts/analysis/r39_preopen.py --public data/raw/Dataset/external --out "$workdir/r39.csv"
python scripts/analysis/r59_combine_holdouts.py --reports reports/analysis --out "$workdir/r59"
```

r39 結果對照 [歷史基準](analysis/r39_preopen.csv)。新期間合併結果對照 [r59 匯總資料](analysis/r59_holdout_summary/)。

## LightGBM 外部基準

使用 [NeurIPS 2017 的 LightGBM](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) 在台股資料重訓。兩組沿用完整 r39 行情輸入、原六折與 09:00 資訊截止，新聞組另加入個股標題詞彙、FinBERT 情緒機率及新聞量特徵。兩組共用模型設定，各折用驗證集早停。回歸使用 MSE，方向分類使用二元交叉熵，Rank IC 使用回歸分數計算。

```bash
python -m pip install lightgbm==4.7.0
python scripts/analysis/r61_lightgbm.py --public data/raw/Dataset/external --emb outputs/r40_finbert/headlines.npz --out reports/analysis/r61_lightgbm
```

## 早期 LLM 標註與新期間重跑

r21、r22、r22v、r23 及採用大盤新聞的衍生設定需要原始 LLM 分類或公司關聯標註。原始 `pairing/out` CSV 目前未找到。歷史成績與設定仍在 repo。若重建這些輸入，依 [標註流程](../pairing/DESIGN.md) 執行對應的 [分類](../pairing/cls_taiwan.sh)、[驗證](../pairing/ver_taiwan.sh) 及 [公司關聯標註](../pairing/lab_taiwan.sh)。r26 等只用股票代號配對同業新聞的設定可跳過 LLM 分類。

從已提交的資料重算兩段新期間與合併結果，輸出到指定資料夾。

```bash
PYTHON=python bash scripts/analysis/run_r59_holdout.sh ./outputs/r59_reproduction
```
