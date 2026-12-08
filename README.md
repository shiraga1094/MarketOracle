# MarketOracle — From Headlines to Market Movements

Implementation of the proposal *"MarketOracle: The Role of News in Stock Price Prediction"*
(NTNU CSIE, Predictive Learning final project). The model predicts each TW top-50 stock's
**next-day price** from its recent price history plus **up to 50 news headlines from the past
week**, and is compared against an identical **price-only** model.

```
news   -> FinBERT (frozen) -> Linear --------------------------+
                                 |                             |
                                 v                             v
stocks -> Normalization -> Linear -> Cross Attention -> Concatenation -> LSTM / Transformer
                              |                             ^                 |
                              +-----------------------------+   Linear+ReLU -> Dropout -> Linear -> next-day price
```

## What is implemented

| Proposal item | Implementation |
|---|---|
| News (Taiwanese financial news, with timestamps) | `data/raw/Dataset/external/news/<stock>.csv`, 2023-01 … 2026-11; 361k rows -> **224,684** headlines after de-duplicating syndicated copies (214k unique texts) |
| Stock prices (FinMind / yfinance) | Official TWSE closes (`twse/pe`) + FinMind for the 2 TPEx stocks, adjusted for dividends / capital reductions / par-value changes with `corp_actions/price_adjust_events.csv`; yfinance supplies the candlestick shape (open/high/low) and volume |
| Information available up to today's close | A headline is used for day *t* only if published before 13:30 Taipei on *t*. Timestamps are UTC in the raw files; date-only items are pushed to 23:59 of their date |
| Input: 50 news in a week + stock info | per (stock, day): 20-day window x 14 features (returns, volatility, MA gaps, TAIEX return, candle body/shadows, volume surprise) and the ≤50 newest headlines of the previous 7 days |
| FinBERT | `yiyanghkust/finbert-tone-chinese` (Chinese FinBERT), frozen; [CLS] vector (768-d) per headline, pre-computed once |
| Cross attention | each window day is a query over the week's headlines (+ a learnable "no news" key) |
| Organise news in time (research aim) | headline *age* embedding + causal mask: day *j* only sees headlines public before close *j* |
| LSTM / Transformer | `model.backbone=lstm|transformer` |
| Output: next-day price | the network predicts the whole next-day candle (open/high/low/close as log-ratios to today's reference price; high/low are built so the candle is always valid); close price = close_t · e^r̂. `model.target=close` predicts only the close |
| Metrics: MSE, DA, Sharpe | return MSE (+ price RMSE/MAPE, out-of-sample R²), directional accuracy, annualised Sharpe of a daily equal-weight long/short strategy (and long-only, buy & hold benchmark), rank IC |
| Outcome 1: news beats price-only | pooled 2024-01 … 2026-11 test, Diebold–Mariano test on daily MSE, McNemar on direction hits |
| Outcome 2: gain in every period | walk-forward folds 2024H1 … 2026H2 (expanding training window, 3-month validation), sign test across folds, 5 seeds each |

Ablations (`--ablations`): **sentiment** — every headline reduced to FinBERT's
positive/neutral/negative probabilities (the "tweet → sentiment score" approach of Suriya 2023);
**news_untimed** — same headlines without the age embedding and causal mask (news not organised in time).

### Differences from the proposal (driven by the data we have)

* The news files cover **2023-01 … 2026-11**, not 2018–2025, so all models (including price-only)
  are trained and tested on that range; prices from 2019 are only used to warm up rolling features.
* yfinance alone was not used for returns: compared with the exchange's own closes it has ~160
  bad days for these stocks (stale prices, shifted dates, moves beyond the ±10% limit).
* Headlines only (no article bodies) are available, which suits FinBERT's 64-token input.

## Layout

```
configs/default.yaml        all settings (paths, window, K=50 news, model, training, folds)
marketoracle/
  data/prices.py            price panel (local / yfinance / hybrid) + TAIEX
  data/news.py              news loading, cleaning, UTC->Taipei, leakage-safe lookup
  data/embed.py             frozen FinBERT encoder
  data/dataset.py           features + (stock, day) sample bank
  models/oracle.py          MarketOracle network
  train.py                  walk-forward split, GPU training loop, early stopping
  baselines.py              naive random walk / historical mean / Ridge regression
  metrics.py                MSE / DA / Sharpe / IC / Diebold–Mariano
  pipeline.py               prepare + cached loading
scripts/
  prepare_data.py           raw -> data/processed (prices, news, FinBERT embeddings, samples)
  train.py                  one model, one fold
  run_experiments.py        full grid (variants x backbones x folds x seeds)
  analyze.py                report.md + figures (both proposed outcomes)
  predict.py                next-day forecast for a date + most attended headlines
  plot_kline.py             predicted vs actual K-line chart of one stock
  plot_loss.py              train / validation loss curves of every fold
  show_splits.py            train / validation / test dates and sample counts of every fold
```

## Reproduce

```bash
cd MarketOracle
conda env create -f environment.yml          # creates the "marketoracle" env (Python 3.12, PyTorch+CUDA)
conda activate marketoracle
# raw data: extract the needed parts of ../datasets_2026-11-06.7z into data/raw/
7z x ../datasets_2026-11-06.7z -odata/raw 'datasets_2026-11-06/Dataset/external/news/*' \
  'datasets_2026-11-06/Dataset/external/news_market/*' 'datasets_2026-11-06/Dataset/external/top50_info.csv' \
  'datasets_2026-11-06/Dataset/external/twse/index/*' 'datasets_2026-11-06/Dataset/external/twse/pe/*' \
  'datasets_2026-11-06/Dataset/external/corp_actions/finmind/*.csv' \
  'datasets_2026-11-06/Dataset/external/corp_actions/price_adjust_events.csv'
mv data/raw/datasets_2026-11-06/* data/raw/ && rmdir data/raw/datasets_2026-11-06

python scripts/prepare_data.py                 # ~2 min on an RTX 3090 (FinBERT on 214k headlines)
python scripts/run_experiments.py --ablations --seeds 0 1 2 3 4   # baselines + 240 runs, ~20 min
python scripts/analyze.py                      # -> results/report.md, results/figures/
python scripts/show_splits.py                  # -> results/splits.csv, results/figures/splits.png
python scripts/plot_loss.py                    # -> results/figures/loss_curve_{lstm,transformer}.png
python scripts/plot_kline.py --stock 2330 --model news_lstm   # -> results/figures/kline_2330_news_lstm.png
python scripts/predict.py --run results/runs/news_lstm/s0/2026H2 --date 2026-11-04 --stock 2330
```

Any config value can be overridden on the command line, e.g.
`scripts/train.py --fold 2025H1 model.backbone=transformer data.max_news=20 model.use_news=false`.
Without network access use `data.price_source=local` (close-only features).

## Baselines

| baseline | definition |
|---|---|
| **Price-only LSTM / Transformer** (main baseline) | the MarketOracle network with the news branch removed, i.e. the "price-only models" of the proposal (Kumari 2024, Sahu 2023). Same features, training and folds, so the only difference is the news |
| Naive random walk | tomorrow's close = today's close (r̂ = 0); the standard floor for daily prices |
| Historical mean | r̂ = mean daily return of the training period (drift) |
| Ridge regression | linear autoregression on the same flattened 20 x 14 price window, predicting O/H/L/C; alpha chosen on validation |

## Train / validation / test split

Walk-forward (expanding window), split **by date, never at random**, so no future information leaks into training:

* every fold tests on one half-year (2024H1 … 2026H2: 6 folds, 2024-01-02 … 2026-11-05 in total);
* **validation** = the 3 months right before the test period (early stopping);
* **training** = everything from 2023-01-03 (news start) up to the validation period, so the training set grows each fold;
* one trading day is purged at each boundary, because the target of day *t* is the return of day *t+1*;
* feature normalisation and target scaling use statistics of the training part only.

| fold | train | validation | test | train / val / test samples |
|---|---|---|---|---|
| 2024H1 | 2023-01-03 – 2023-09-27 | 2023-10-02 – 2023-12-28 | 2024-01-02 – 2024-06-28 | 8,750 / 3,100 / 5,850 |
| 2024H2 | 2023-01-03 – 2024-03-28 | 2024-04-01 – 2024-06-27 | 2024-07-01 – 2024-12-31 | 14,700 / 3,000 / 6,209 |
| 2025H1 | 2023-01-03 – 2024-09-27 | 2024-10-01 – 2024-12-30 | 2025-01-02 – 2025-06-30 | 20,873 / 3,037 / 5,800 |
| 2025H2 | 2023-01-03 – 2025-03-28 | 2025-04-01 – 2025-06-27 | 2025-07-01 – 2025-12-31 | 26,709 / 3,000 / 6,212 |
| 2026H1 | 2023-01-03 – 2025-09-26 | 2025-10-01 – 2025-12-30 | 2026-01-02 – 2026-06-30 | 32,935 / 2,989 / 5,769 |
| 2026H2 | 2023-01-03 – 2026-03-30 | 2026-04-01 – 2026-06-29 | 2026-07-01 – 2026-11-05 | 38,690 / 3,000 / 4,252 |

(a sample = one stock on one day; dates are the decision day *t*). See `results/figures/splits.png`.

## Results

See `results/report.md` (generated) — summary below.

Walk-forward test 2024-01 … 2026-11 (34,092 stock-days), 5 seeds per neural model, seed-averaged predictions.

| model | return MSE ×1e4 | DA % | Sharpe (L/S) | close MAPE % |
|---|---|---|---|---|
| Naive random walk (tomorrow = today) | 6.384 | — | — | 1.699 |
| Historical mean | 6.374 | 51.17 | 1.76 | 1.706 |
| Ridge regression | 6.389 | 50.90 | 1.57 | 1.713 |
| Price-only LSTM (main baseline) | 6.529 | 51.18 | 1.54 | 1.722 |
| **News + price LSTM (MarketOracle)** | 6.415 | 51.33 | 1.63 | 1.710 |
| Price-only Transformer (main baseline) | 6.420 | 51.46 | 1.41 | 1.710 |
| **News + price Transformer (MarketOracle)** | 6.384 | 51.41 | 1.60 | 1.708 |
| News + price Transformer, not time-organised | 6.371 | 51.73 | 1.73 | 1.705 |

* **Outcome 1 (news adds information beyond prices): supported against the price-only baseline.**
  Adding news significantly lowers the MSE (Diebold–Mariano p = 0.002 for LSTM, 0.013 for Transformer) and
  raises the Sharpe ratio. The direction accuracy gain is not significant (McNemar p > 0.1).
* **But no model significantly beats the naive random walk** (all DM p > 0.46). The news model mainly
  fixes the price-only network's overfitting rather than adding real predictive power, and the
  historical mean return is just as good on MSE.
* **Outcome 2 (gain in every period): not supported.** News lowers MSE in 4/6 half-years for both
  backbones (sign test p = 0.34); a large part of the LSTM gain comes from 2026H2 (−6.8%).
* Organising news in time (age embedding + causal mask) did not beat the untimed variant, and a
  FinBERT sentiment score was about as good as the full embedding.
* DA ≈ 51%, and the Sharpe ratios are before trading costs (Taiwan round-trip cost ≈ 0.4%).

### Improvement search (`scripts/tune.py`, chosen on validation only)

Every candidate was trained on all 6 folds x 4 models x 2 seeds. The score is the validation MSE
divided by the naive forecast's MSE (seed noise ≈ 0.24%). Only the chosen setting was then run on the
test periods, once.

| change vs default | val MSE / naive | wins vs default (fold x seed x model) |
|---|---|---|
| stronger regularisation (dropout 0.4, wd 1e-2) | −0.15% | 30/48 |
| smaller model (d 64, 1 layer) | −0.13% | 29/48 |
| close-only loss (`ohl_weight 0`) | −0.09% | 28/48 |
| **all three combined → `configs/tuned.yaml`** | **−0.34%** | **36/48** |
| calibration, Huber loss, lower lr, 10-day window | −0.07 … +0.14% | ≤ 25/48 |
| fewer headlines (K=20) / shorter news window (3 days) | +0.11% / +0.25% | 9/24 / 5/24 |
| add market-wide headlines | +0.77% | 4/24 |
| extra data on top of tuned (`data.exog`): margin / SBL / day-trading, institutional flows, futures OI, put/call ratio, NASDAQ | −0.14 … +0.05% | ≤ 21/48 |

Test results with `configs/tuned.yaml` (5 seeds, `results_tuned/report.md`):

| model | MSE ×1e4 default → tuned | R²oos % (tuned) |
|---|---|---|
| Price-only LSTM | 6.529 → 6.399 | −0.24 |
| News LSTM | 6.415 → 6.389 | −0.08 |
| Price-only Transformer | 6.420 → 6.372 | +0.19 |
| **News Transformer** | 6.384 → **6.363** | **+0.32** (best model; DM vs naive p = 0.38) |
| LSTM + Transformer average (news) | 6.385 → 6.371 | +0.20 |

The tuned setting helps every model, the price-only ones most. Because of that, the news-vs-price
gap gets smaller (DM p = 0.11 for LSTM, 0.20 for Transformer). Much of the default news gain was a
regularisation effect on an overfitting price-only network. With `ohl_weight 0` the open/high/low
outputs are not trained, so draw K-line charts with the default models.

Figures in `results/figures/`: `splits.png`, `loss_curve_{lstm,transformer}.png`,
`kline_<stock>_<model>.png` (predicted vs actual K-line), `cumulative_return_*.png`, `per_period_gain.png`.
The predicted candles are one-day-ahead and very small. The models predict moves close to zero, so
the predicted candle sits near yesterday's close and trails the real price by about one day.
In the loss curves, training loss keeps falling while validation loss is flat or rising after 1–5
epochs, so early stopping keeps an early epoch (the signal in daily returns is weak).

## Experiments r00–r36 (this branch)

Follow-up experiments on top of this code (news cutoff and recency weighting, LLM-paired macro / sector news,
same-industry peers' news, ...) are documented in [`EXPERIMENTS.md`](EXPERIMENTS.md) (Chinese): one config per
experiment in `configs/experiments/`, run with `scripts/run_exp.sh`; reports and the analysis are in
[`reports/ANALYSIS.md`](reports/ANALYSIS.md).
