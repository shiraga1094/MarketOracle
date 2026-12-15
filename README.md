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
| on top of tuned: train from 2019 (pre-2023 days have no news, `evaluation.first_data_day`) | +0.04% | 24/48 |
| on top of tuned: learn the return over the TAIEX (`train.excess_target`) | +0.24% | 13/48 |
| on top of tuned: 2019 start + excess target | −0.22% | 17/48 (gain from a few folds only) |
| on top of tuned: per-stock embedding (`model.stock_embedding`) | +0.31% | 14/48 |

Averaging 10 seeds instead of 5 did not help on test either (news Transformer: 6.363 → 6.366).

Ranking objectives were also tried: a pairwise ranking loss within each day (Feng et al. 2019,
`train.rank_weight`) and early stopping on validation IC (`train.select_metric=ic`). Both made the
validation IC lower or less stable and the MSE worse.

### Analyses (`scripts/feature_importance.py`, `per_stock.py`, `news_timing.py`)

* **Feature importance** (permutation on validation, 30 runs): candle shadows (`lower_shadow`,
  `upper_shadow`) matter most for the daily ranking (IC). Removing all headlines raises validation
  MSE by 1.1% but leaves IC unchanged. `vol_ratio20` and `ret5` add nothing to the news model.
* **Per industry / stock**: no industry shows a significant news gain (|t| < 1.7), and the best
  single-stock t-statistic is 2.0 out of 50 stocks. The higher DA of financials (~54%) comes from
  their steady uptrend.
* **News timing**: 50% of headlines are published after the 13:30 close, 15% before the 09:00 open
  and 13% on non-trading days. A forecast made at the close can not use them, but they carry most
  of the signal: the FinBERT tone of after-close news has a daily IC of 0.076 (t = 11) with the
  next-day return, against 0.027 for headlines published during the session.

### Open-decision variant (`configs/tuned_open.yaml`, `data.decision=open`)

The forecast is made at the 09:00 open of *t+1* instead of the close of *t*. It uses all headlines
up to 09:00 and the opening gap, and predicts the open→close return of *t+1* (buy at the open,
sell at the close). Test 2024-01 … 2026-11, 5 seeds (`results_open/report.md`):

| model | MSE ×1e4 | R²oos % | DA % | IC | L/S Sharpe, no cost | L/S Sharpe, 0.24% day-trade cost |
|---|---|---|---|---|---|---|
| Naive (open→close = 0) | 4.236 | 0 | – | – | – | – |
| price | 4.223 | +0.31 | 52.30 | 0.076 | 3.30 | −1.88 |
| price+LSTM | **4.205** | **+0.75** (DM vs naive p = 0.02) | **53.04** | 0.084 | 3.53 | −1.58 |
| price+Transformer | 4.218 | +0.42 | 51.74 | 0.074 | 3.38 | −1.78 |
| price+news+LSTM | 4.215 | +0.50 (p = 0.03) | 52.50 | 0.081 | **4.30** | −1.07 |
| price+news+Transformer | 4.230 | +0.14 | 52.43 | 0.081 | 4.16 | **−0.97** |

L/S = long the 10 highest and short the 10 lowest forecasts every day. Both legs are day trades,
so the cost is paid twice a day.

* In this variant the networks beat the random walk significantly for the first time. Most of the
  gain comes from the opening gap: the gap tends to reverse during the day.
* News does not lower the MSE here. It does improve direction and stock ranking: DA is higher for
  the news Transformer (McNemar p = 0.006), and the L/S return is higher (paired t = +2.1 for the
  Transformer, +2.4 for the untimed-news LSTM). At the close, news did not help the ranking
  (t ≈ −1.4). So news helps when it is used at the right time.
* After Taiwan day-trade costs every strategy loses money. The gross L/S edge is about 0.4% a day,
  less than the about 0.48% a day it costs.

#### Making the news branch learn more (open-decision, `configs/tuned_open_tone.yaml`)

The news branch learns only from the next-day return, which is a weak signal. A headline's FinBERT
tone matches the same-day return much better (rank IC 0.315, t = 35, `results/news_timing.csv`).
Four news-only options were added (all off by default) and chosen on the validation periods only:

| option | what it does | val MSE/naive vs base (open) | (close) |
|---|---|---|---|
| `train.aux_weight` = 0.3 / 1 / 3 | every encoded headline also predicts the return of the day it became public | −0.34 / −0.33 / −0.29 % | +0.05 / +0.11 / +0.17 % |
| `model.tone_features: true` | per-day mean FinBERT tone (P(pos) − P(neg)) and log(1 + headlines) added to the price features | −0.44 % | −0.11 % |
| `model.fusion: residual` | the sequence model sees prices only; a news head adds a zero-initialised correction | −0.64 % | +0.20 % |
| residual + tone | both | **−0.73 %** | −0.06 % |

Seed noise is about 0.24 %. In close mode nothing helps, which fits the timing result that most
headlines arrive after the close. In open mode most of the validation gain comes from one fold
(2024H1, validated on Oct–Dec 2023). On test, residual + tone (`configs/tuned_open_rt.yaml`) did
**not** beat tone alone, so the validation gain from residual fusion did not carry over.
Test results with tone features (5 seeds each, `results_open_tone/report.md`):

| model | MSE ×1e4 | R²oos % | DA % | IC | L/S Sharpe, no cost | L/S Sharpe, 0.24% cost |
|---|---|---|---|---|---|---|
| price | 4.223 | +0.31 | 52.30 | 0.076 | 3.30 | −1.88 |
| price+news (Ridge with tone) | 4.222 | +0.33 | 52.32 | 0.078 | – | – |
| price+LSTM | **4.205** | **+0.75** | 53.04 | 0.084 | 3.53 | −1.58 |
| price+Transformer | 4.218 | +0.42 | 51.74 | 0.074 | 3.38 | −1.78 |
| price+news+LSTM | 4.209 | +0.65 (DM vs naive p = 0.015) | **53.14** | **0.087** | **4.51** | **−0.90** |
| price+news+Transformer | 4.222 | +0.34 | 52.24 | 0.083 | 4.19 | −1.12 |

Paired news-minus-price tests on daily values (t-statistic, and the number of the 6 test periods in which news is better):

| backbone | MSE | DA | IC | L/S return |
|---|---|---|---|---|
| LSTM, tone | t = −0.65, 1/6 | +0.08, 3/6 | +0.55, 4/6 | +1.90, 4/6 |
| Transformer, tone | −0.30, 3/6 | +1.45, 3/6 (McNemar p = 0.02) | +1.57, 5/6 | +1.73, 5/6 |
| LSTM, no tone (before) | −1.15, 1/6 | −1.81, 1/6 | −0.48, 3/6 | +1.49, 3/6 |
| Transformer, no tone (before) | −1.02, 1/6 | +1.82, 4/6 | +1.20, 5/6 | +2.08, 5/6 |

* The tone features shrink the MSE gap to price-only and turn the LSTM's DA and IC from worse to
  slightly better. News still does not lower the MSE, and none of the gains is significant at 5 %
  except the Transformer's DA.
* The proposal's first outcome (news beats price) holds for ranking and Sharpe but not for MSE.
  The second (the gain holds in every period) is not met: news wins at most 5 of 6 periods.
* Permutation importance on validation (`results_open_tone/feature_importance_news_lstm.csv`):
  removing all headlines lowers the IC by 0.016 (t = 3.4) and raises the MSE by 1.0 %. That makes
  news the second most useful input after the opening gap (IC −0.023). In the close-time model,
  removing news did not change the IC.
* Architecture variants (all off by default; validation only, every model type, 3 seeds × 6 folds,
  difference in val MSE/naive vs the same setting without the option; seed noise ≈ 0.24 %):

  | option | open + tone | close (`tuned.yaml`) |
  |---|---|---|
  | `model.cross_stock` — the final state of each stock attends to the other stocks of the same day (MASTER / HIST / RSR) | +0.18 % | −0.18 % (37/72 wins) |
  | `model.market_gate` — 20-day TAIEX returns rescale every input feature (MASTER) | +0.19 % | +0.07 % |
  | cross_stock + market_gate | +0.35 % | −0.10 % |
  | `model.news_bottleneck: 16` — FinBERT 768-d → 16-d before the projection | +0.39 % | +0.09 % |

  None helps by more than seed noise, so none is used. With early stopping at epoch 1–5, the
  limit is the weak signal in daily returns, not the capacity or the structure of the network.
* Adding tone to Ridge barely changes it (IC 0.076 → 0.078): the overnight-tone signal is small
  next to the opening-gap reversal.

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
