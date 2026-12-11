# 實驗 r00～r36

這個分支在組員的 MarketOracle 上做了 r00～r36 的實驗，改動都合進 `marketoracle/`。每個新功能都有 config 開關，預設關閉；不打開時，行為跟原本的 MarketOracle 相同。

- 預測目標：下一個交易日收盤對收盤的 log 報酬。
- 切分：6 段 walk-forward 測試（2024H1～2026H2），每段之前 3 個月是驗證期。
- 比較方式：同 seed、同段、同 backbone 配對，算驗證 MSE 的差異。測試看 MSE、DM 檢定和方向正確率。

[實驗總表](reports/ANALYSIS.md#run-scores)逐輪列出 r00～r61 的成績。r00～r36 的歷史分析見[歷史詳表](reports/ANALYSIS_HISTORY.md)。新聞消融、新期間測試與基準重跑方式見[新聞證據](reports/NEWS_EVIDENCE.md)和[資料與重現指南](reports/DATASETS.md)。

## 目錄
| 路徑 | 內容 |
|---|---|
| `marketoracle/` | 資料、模型、訓練（合併版） |
| `configs/experiments/<實驗>/` | 每個實驗的 config。輸出寫到 `outputs/<實驗>/results_<名稱>/` |
| `scripts/run_exp.sh` | 跑一個 config：準備資料、訓練、測試報告、跟 parent 的驗證比較 |
| `scripts/` | `run_experiments.py`（訓練）、`analyze.py`（測試報告）、`compare_val.py`（驗證配對比較，任意 seed 數）、`decide_validation.py`、`encode_news.py`（bge-m3 編碼，r03／r13） |
| `scripts/analysis/` | 各輪的額外分析：DA 檢定、預測值大小、逐段測試表（`rNN_test.py`）、新聞時間與加權的線性探針。輸出路徑預設讀 `outputs/`（環境變數 `PL_EXP`） |
| `scripts/dev/` | 合併時的檢查：用合併版重建 19 個實驗的資料快取、7 個實驗的模型初始參數和輸出，跟各實驗原本的程式逐值比對，結果在 `*.out`（全部相同）。這些腳本要讀原本每個實驗各自的 clone，所以只留作紀錄 |
| `pairing/` | LLM 新聞配對（Llama-3-Taiwan-8B，vLLM）：分層（`classify.py`）、公司簡介（`profiles.py`）、候選（`retrieve.py`）、標註（`label.py`）、產業二次確認（`verify_sector.py`）。`*.sh` 是實際跑的指令，`DESIGN.md` 是設計 |
| `patches/<實驗>/` | 沒合進來的早期支線（r01、r02、r04、r14、r17），各自的 config 和程式改動 `code.patch`（對當時的程式；結果都沒有提升） |
| `reports/` | 每輪的測試報告、驗證比較、圖，和 `ANALYSIS.md` |

## 資料
實驗用的原始資料在 `data/raw/Dataset/external/`：新聞（`news/`、`news_market/`，FinMind TaiwanStockNews）、證交所每日資料（`twse/`）、除權息與減資調整（`corp_actions/`）、前 50 大股票清單（`top50_info.csv`）。第一次跑 `run_exp.sh` 時會產生 `data/processed/`（股價表、`news.pkl`、FinBERT embedding、各實驗的樣本快取）。

r21、r22、r22v、r23 及使用大盤新聞的衍生設定需用 LLM 的新聞分層結果 `pairing/out/classify/all_taiwan/`（r23 另外要 `pairing/out/label/all_taiwan/`，r22v 要 `pairing/out/classify_verified/all_taiwan.csv`）。這些檔案不在 repo 裡，用 `pairing/cls_taiwan.sh`、`lab_taiwan.sh`、`ver_taiwan.sh` 產生（要 GPU，套件見 `requirements-pairing.txt`）。

## 跑一個實驗
```bash
pip install -r requirements.txt
bash scripts/run_exp.sh configs/experiments/r10_hl025/r10.yaml outputs/r00_baseline/results_r00
# 只訓練新聞模型，股價模型和 baseline 沿用 r00 的：
PRICE_FROM=outputs/r00_baseline/results_r00 bash scripts/run_exp.sh configs/experiments/r26_peers_only/r26.yaml outputs/r25_peers/results_r25
# 20 個 seed：
SEEDS="$(seq 0 19)" bash scripts/run_exp.sh configs/experiments/c27_seeds20/c27_r26.yaml
```
第二個參數是 parent 的結果資料夾，有給就把驗證比較寫到 `compare_parent.txt`。

## 實驗列表
每個實驗只比 parent 多改一個地方。5 個 seed，c 開頭和 k_close 另外註明。

| 實驗 | config | parent | 改了什麼 |
|---|---|---|---|
| r00_baseline | r00 | — | 組員的 `tuned.yaml`：新聞用到當天 13:30，一週內新聞平均 |
| r03_bge_m3 | r03 | r00 | 新聞編碼器 FinBERT → bge-m3（先跑 `encode_news.py`） |
| r05_no_forum | r05 | r00 | 拿掉論壇貼文和網誌 |
| r06_next_open | r06 | r00 | 新聞用到隔天 09:00 |
| r07_news_1d | r07 | r06 | 只用 09:00 前 24 小時的新聞 |
| r08_no_forum_1d | r08 | r07 | 拿掉論壇貼文和網誌 |
| r09_halflife | r09 | r07 | 回到 7 天的新聞，依新舊加權，半衰期 0.5 天 |
| r10_hl025 | r10 | r09 | 半衰期 0.25 天 |
| r11_hl1 | r11 | r09 | 半衰期 1 天 |
| r12_no_forum | r12 | r10 | 拿掉論壇貼文和網誌 |
| r13_bge | r13 | r10 | 新聞編碼器 FinBERT → bge-m3 |
| r15_maxnews100 | r15 | r10 | 每個樣本最多 100 則新聞（原 50） |
| r16_dropout02 | r16 | r10 | dropout 0.2（原 0.4） |
| r18_dmodel128 | r18 | r10 | 寬度 128（原 64） |
| r19_ohl05 | r19 | r10 | 加上開、高、低價的輔助損失，權重 0.5 |
| r20_lr1e3 | r20 | r10 | 學習率 1e-3（原 3e-4） |
| r21_macro | r21 | r10 | 加 LLM 分出的大盤新聞，每樣本最多 20 則 |
| r22_sector | r22 | r21 | 加 LLM 分出的同產業新聞，最多 30 則 |
| r22v_sector_verified | r22v | r22 | 產業新聞只留二次確認過的 |
| r23_related | r23 | r22 | 加 LLM 標成相關公司的新聞，最多 30 則 |
| r25_peers | r25 | r21 | 加同一證交所產業類別其他股票的新聞，最多 30 則（不用 LLM） |
| r26_peers_only | r26 | r25 | 拿掉大盤新聞，只留同業新聞 |
| r27_source | r27 | r25 | 每種新聞來源一個可學的向量（初始為 0） |
| r27b_source_init | r27b | r27 | 來源向量改用隨機初始 |
| r28_source_weight | r28 | r25 | 每種新聞來源一個可學的權重 |
| r29a_peers15／r29b_peers50 | r29a／r29b | r26 | 同業新聞上限 15／50 則 |
| r30_peer_corr | r30 | r26 | 同業新聞依 2019～2022 報酬相關加權 |
| r31_corr_pow4 | r31 | r30 | 相關取 4 次方 |
| r32_corr_peers | r32 | r26 | 同業改成報酬相關最高的 5 檔 |
| r33_peer_price_r10 | r33 | r10 | 股價特徵加同業平均報酬（當天、5 天） |
| r34_peer_price_r26 | r34 | r26 | 同上，加在 r26 |
| r35_peer_close | r35 | r26 | 同業新聞只用到當天 13:30 |
| r36_peer_after_close | r36 | r26 | 同業新聞只用當天 13:30 到隔天 09:00 |
| c10_seeds20 | c10_r00、c10_r10 | — | r00、r10 各 20 個 seed |
| c22_seeds20 | c22_r21、c22_r22、c22_r22s | — | r21、r22 各 20 個 seed；r22s 把產業新聞換成隨機另一類別的（對照，5 個 seed） |
| c25_seeds20 | c25_r25、c25_r25s | — | r25 20 個 seed；r25s 把同業換成隨機另一類別的股票（對照） |
| c26_calib | c26_r10c、c26_r25c | c10_r10、c25_r25 | 用驗證期縮放預測值，20 個 seed |
| c27_seeds20 | c27_r26 | — | r26 20 個 seed |
| k_close | k_k10、k_k25 | r10、r25 | 新聞截止改回當天 13:30 |

## config 開關
`data.*` 會改變樣本快取的 key（`data/processed/bank_<md5>.pkl`），`model.*`、`train.*` 不會。

| 開關 | 實驗 | 作用 |
|---|---|---|
| `data.news_filter: no_forum` | r05、r08、r12 | 拿掉論壇貼文和網誌 |
| `data.news_cutoff: next_open` | r06 起 | 新聞用到隔天 09:00（預設 `close` = 當天 13:30） |
| `model.news_halflife` | r09 起 | 依新舊加權，半衰期（天） |
| `data.extra_news.macro / sector / related` | r21、r22、r23 | LLM 分出的大盤、產業、相關公司新聞，每樣本上限 |
| `data.extra_news.peers` | r25 起 | 同產業類別其他股票的新聞，每樣本上限 |
| `data.extra_news.corr_peers`, `corr_k` | r32 | 改用報酬相關最高的 k 檔當同業 |
| `data.extra_news.sector_shuffle / peers_shuffle / sector_verified` | r22s、r25s、r22v | 對照組和二次確認 |
| `data.news_source` | r27 起 | 記錄每則新聞的來源（自己、大盤、產業、相關、同業） |
| `model.news_source`, `news_source_init` | r27、r27b | 每種來源一個可學的向量 |
| `model.news_source_weight`, `train.source_weight_lr` | r28 | 每種來源一個可學的權重 |
| `model.peer_corr_weight`, `peer_corr_power` | r30、r31 | 同業新聞依報酬相關加權 |
| `data.peer_price` | r33、r34 | 股價特徵加同業平均報酬 |
| `data.extra_cutoff: close` | r35 | 同業新聞只用到當天 13:30 |
| `data.extra_window: after_close` | r36 | 同業新聞只用當天 13:30 到隔天 09:00 |
| `train.calibrate` | c26 | 用驗證期縮放預測值 |
