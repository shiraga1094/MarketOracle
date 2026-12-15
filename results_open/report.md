# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34045 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 4.236 | 4.236 | +0.00 | nan | +nan | +nan | +nan | -0.81 | 1.415 |
| Historical mean return | 4.232 | 4.236 | +0.09 | 52.30 | +nan | +0.81 | +nan | -0.81 | 1.415 |
| Ridge regression (linear AR) | 4.223 | 4.236 | +0.31 | 52.30 | +0.0763 | +1.82 | +1.33 | -0.81 | 1.414 |
| Price-only LSTM (main baseline) | 4.205 | 4.236 | +0.75 | 53.04 | +0.0811 | +2.37 | +1.18 | -0.81 | 1.410 |
| Price-only TRANSFORMER (main baseline) | 4.218 | 4.236 | +0.42 | 51.74 | +0.0711 | +1.57 | +0.79 | -0.81 | 1.413 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | +1.08 | 0.1390 |
| Price only (lstm) | +2.04 | 0.0207 |
| News + price (MarketOracle) (lstm) | +1.87 | 0.0304 |
| Sentiment score + price (lstm) | +2.20 | 0.0138 |
| News, not time-organised (lstm) | +1.92 | 0.0277 |
| Price only (transformer) | +1.08 | 0.1407 |
| News + price (MarketOracle) (transformer) | +0.44 | 0.3314 |
| Sentiment score + price (transformer) | +1.15 | 0.1252 |
| News, not time-organised (transformer) | +1.14 | 0.1272 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 4.205 | 4.236 | +0.75 | 53.04 | +0.0811 | +2.37 | +1.18 | -0.81 | 1.410 |
| lstm | News + price (MarketOracle) | 4.215 | 4.236 | +0.50 | 52.50 | +0.0809 | +2.33 | +0.93 | -0.81 | 1.411 |
| lstm | Sentiment score + price | 4.212 | 4.236 | +0.56 | 52.74 | +0.0759 | +2.41 | +1.19 | -0.81 | 1.411 |
| lstm | News, not time-organised | 4.211 | 4.236 | +0.59 | 52.68 | +0.0873 | +2.68 | +1.48 | -0.81 | 1.410 |
| transformer | Price only | 4.218 | 4.236 | +0.42 | 51.74 | +0.0711 | +1.57 | +0.79 | -0.81 | 1.413 |
| transformer | News + price (MarketOracle) | 4.230 | 4.236 | +0.14 | 52.43 | +0.0816 | +2.15 | +1.25 | -0.81 | 1.414 |
| transformer | Sentiment score + price | 4.220 | 4.236 | +0.37 | 51.76 | +0.0721 | +1.84 | +0.89 | -0.81 | 1.413 |
| transformer | News, not time-organised | 4.220 | 4.236 | +0.39 | 52.67 | +0.0808 | +2.12 | +1.12 | -0.81 | 1.412 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | -1.16 | 0.8761 | 0.9853 |
| lstm | Sentiment score + price | -1.00 | 0.8421 | 0.9049 |
| lstm | News, not time-organised | -1.08 | 0.8589 | 0.9385 |
| transformer | News + price (MarketOracle) | -1.03 | 0.8474 | 0.0056 |
| transformer | Sentiment score + price | -0.02 | 0.5089 | 0.4845 |
| transformer | News, not time-organised | -0.49 | 0.6884 | 0.0001 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.32 | -0.09 | +1.38 | 3.352 | 3.341 | 51.80 | 51.89 |
| lstm | 2024H2 | +0.53 | -0.53 | +0.44 | 3.325 | 3.307 | 53.65 | 54.18 |
| lstm | 2025H1 | +0.61 | -1.14 | -0.71 | 3.448 | 3.427 | 49.76 | 50.90 |
| lstm | 2025H2 | +0.56 | -1.69 | -1.74 | 3.073 | 3.056 | 51.55 | 53.24 |
| lstm | 2026H1 | -0.05 | -0.14 | +0.34 | 6.111 | 6.114 | 54.62 | 54.76 |
| lstm | 2026H2 | -0.09 | +0.81 | +0.51 | 6.832 | 6.838 | 54.02 | 53.21 |
| transformer | 2024H1 | +1.31 | -1.26 | -0.04 | 3.379 | 3.335 | 51.19 | 52.45 |
| transformer | 2024H2 | +0.16 | +1.49 | +1.38 | 3.353 | 3.348 | 53.95 | 52.46 |
| transformer | 2025H1 | +0.88 | -0.51 | +0.31 | 3.438 | 3.408 | 50.92 | 51.43 |
| transformer | 2025H2 | -0.34 | +2.40 | +1.44 | 3.084 | 3.094 | 52.14 | 49.74 |
| transformer | 2026H1 | +0.11 | +1.25 | +0.79 | 6.144 | 6.137 | 53.46 | 52.21 |
| transformer | 2026H2 | -0.10 | +0.55 | +0.21 | 6.830 | 6.836 | 52.97 | 52.43 |

- **lstm**: news wins MSE in 2/6 periods (sign-test p=0.891), DA in 1/6 (p=0.984), Sharpe in 4/6 (p=0.344).
- **transformer**: news wins MSE in 2/6 periods (sign-test p=0.891), DA in 4/6 (p=0.344), Sharpe in 5/6 (p=0.109).

### Seed variability (mean ± std over seeds, per run before ensembling)

| backbone | fold | variant | seeds | MSE×1e4 | DA % | Sharpe L/S |
|---|---|---|---|---|---|---|
| baseline | 2024H1 | mean | 1 | 3.368 ± 0.000 | 50.96 ± 0.00 | +1.33 ± 0.00 |
| baseline | 2024H1 | naive | 1 | 3.369 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H1 | ridge | 1 | 3.365 ± 0.000 | 50.72 ± 0.00 | +0.73 ± 0.00 |
| baseline | 2024H2 | mean | 1 | 3.316 ± 0.000 | 51.63 ± 0.00 | +0.39 ± 0.00 |
| baseline | 2024H2 | naive | 1 | 3.317 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H2 | ridge | 1 | 3.302 ± 0.000 | 53.59 ± 0.00 | +2.14 ± 0.00 |
| baseline | 2025H1 | mean | 1 | 3.445 ± 0.000 | 51.05 ± 0.00 | +0.07 ± 0.00 |
| baseline | 2025H1 | naive | 1 | 3.445 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H1 | ridge | 1 | 3.431 ± 0.000 | 51.36 ± 0.00 | +1.22 ± 0.00 |
| baseline | 2025H2 | mean | 1 | 3.063 ± 0.000 | 54.53 ± 0.00 | +2.35 ± 0.00 |
| baseline | 2025H2 | naive | 1 | 3.070 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H2 | ridge | 1 | 3.101 ± 0.000 | 51.81 ± 0.00 | +1.42 ± 0.00 |
| baseline | 2026H1 | mean | 1 | 6.170 ± 0.000 | 54.27 ± 0.00 | +1.63 ± 0.00 |
| baseline | 2026H1 | naive | 1 | 6.177 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H1 | ridge | 1 | 6.150 ± 0.000 | 53.28 ± 0.00 | +2.51 ± 0.00 |
| baseline | 2026H2 | mean | 1 | 6.899 ± 0.000 | 50.93 ± 0.00 | -0.12 ± 0.00 |
| baseline | 2026H2 | naive | 1 | 6.907 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H2 | ridge | 1 | 6.842 ± 0.000 | 53.23 ± 0.00 | +2.79 ± 0.00 |
| lstm | 2024H1 | news | 5 | 3.380 ± 0.015 | 51.57 ± 0.93 | +3.33 ± 1.00 |
| lstm | 2024H1 | news_untimed | 5 | 3.341 ± 0.011 | 51.35 ± 0.86 | +2.86 ± 1.14 |
| lstm | 2024H1 | price | 5 | 3.346 ± 0.009 | 51.71 ± 0.62 | +2.10 ± 0.71 |
| lstm | 2024H1 | sentiment | 5 | 3.361 ± 0.013 | 51.45 ± 0.44 | +2.61 ± 0.57 |
| lstm | 2024H2 | news | 5 | 3.340 ± 0.023 | 53.32 ± 0.54 | +2.68 ± 0.56 |
| lstm | 2024H2 | news_untimed | 5 | 3.355 ± 0.024 | 53.18 ± 1.25 | +2.11 ± 0.50 |
| lstm | 2024H2 | price | 5 | 3.312 ± 0.017 | 54.00 ± 1.05 | +2.68 ± 1.04 |
| lstm | 2024H2 | sentiment | 5 | 3.314 ± 0.012 | 52.99 ± 1.07 | +2.78 ± 1.49 |
| lstm | 2025H1 | news | 5 | 3.455 ± 0.009 | 50.63 ± 0.86 | +0.80 ± 0.71 |
| lstm | 2025H1 | news_untimed | 5 | 3.453 ± 0.018 | 50.72 ± 0.98 | +1.04 ± 0.70 |
| lstm | 2025H1 | price | 5 | 3.447 ± 0.023 | 50.86 ± 0.62 | +0.70 ± 0.35 |
| lstm | 2025H1 | sentiment | 5 | 3.459 ± 0.019 | 50.51 ± 0.59 | +0.68 ± 0.44 |
| lstm | 2025H2 | news | 5 | 3.093 ± 0.037 | 51.46 ± 1.77 | +2.12 ± 1.57 |
| lstm | 2025H2 | news_untimed | 5 | 3.071 ± 0.011 | 51.21 ± 1.67 | +1.63 ± 1.18 |
| lstm | 2025H2 | price | 5 | 3.059 ± 0.006 | 52.51 ± 1.19 | +2.34 ± 0.86 |
| lstm | 2025H2 | sentiment | 5 | 3.072 ± 0.014 | 52.43 ± 1.16 | +3.67 ± 1.40 |
| lstm | 2026H1 | news | 5 | 6.118 ± 0.006 | 54.27 ± 0.54 | +3.44 ± 0.69 |
| lstm | 2026H1 | news_untimed | 5 | 6.114 ± 0.014 | 54.50 ± 0.83 | +3.23 ± 0.37 |
| lstm | 2026H1 | price | 5 | 6.119 ± 0.005 | 54.56 ± 0.32 | +3.13 ± 0.29 |
| lstm | 2026H1 | sentiment | 5 | 6.129 ± 0.007 | 54.15 ± 0.55 | +3.18 ± 0.20 |
| lstm | 2026H2 | news | 5 | 6.838 ± 0.021 | 53.20 ± 0.36 | +3.27 ± 0.51 |
| lstm | 2026H2 | news_untimed | 5 | 6.844 ± 0.016 | 53.24 ± 0.28 | +3.30 ± 0.40 |
| lstm | 2026H2 | price | 5 | 6.841 ± 0.012 | 53.30 ± 0.98 | +3.20 ± 0.50 |
| lstm | 2026H2 | sentiment | 5 | 6.840 ± 0.006 | 53.46 ± 0.71 | +3.07 ± 0.31 |
| transformer | 2024H1 | news | 5 | 3.425 ± 0.032 | 51.13 ± 1.18 | +3.39 ± 1.38 |
| transformer | 2024H1 | news_untimed | 5 | 3.332 ± 0.034 | 52.18 ± 0.73 | +3.79 ± 1.03 |
| transformer | 2024H1 | price | 5 | 3.347 ± 0.010 | 52.10 ± 0.95 | +2.86 ± 1.63 |
| transformer | 2024H1 | sentiment | 5 | 3.344 ± 0.019 | 52.05 ± 0.52 | +4.01 ± 1.04 |
| transformer | 2024H2 | news | 5 | 3.368 ± 0.023 | 53.07 ± 0.74 | +2.18 ± 0.58 |
| transformer | 2024H2 | news_untimed | 5 | 3.377 ± 0.027 | 52.72 ± 0.72 | +1.80 ± 1.82 |
| transformer | 2024H2 | price | 5 | 3.356 ± 0.014 | 52.43 ± 0.45 | +1.13 ± 0.42 |
| transformer | 2024H2 | sentiment | 5 | 3.389 ± 0.054 | 51.38 ± 1.18 | +1.23 ± 0.96 |
| transformer | 2025H1 | news | 5 | 3.447 ± 0.015 | 50.98 ± 0.74 | +1.11 ± 0.46 |
| transformer | 2025H1 | news_untimed | 5 | 3.446 ± 0.019 | 50.77 ± 0.18 | +0.90 ± 0.24 |
| transformer | 2025H1 | price | 5 | 3.421 ± 0.027 | 51.22 ± 0.87 | +1.21 ± 0.40 |
| transformer | 2025H1 | sentiment | 5 | 3.444 ± 0.007 | 49.90 ± 0.78 | +0.34 ± 0.64 |
| transformer | 2025H2 | news | 5 | 3.095 ± 0.018 | 51.56 ± 1.26 | +1.21 ± 1.07 |
| transformer | 2025H2 | news_untimed | 5 | 3.099 ± 0.008 | 50.55 ± 1.40 | +0.99 ± 1.44 |
| transformer | 2025H2 | price | 5 | 3.101 ± 0.005 | 49.86 ± 2.11 | -0.19 ± 1.31 |
| transformer | 2025H2 | sentiment | 5 | 3.097 ± 0.019 | 49.68 ± 1.52 | -0.23 ± 1.06 |
| transformer | 2026H1 | news | 5 | 6.160 ± 0.029 | 53.38 ± 0.27 | +2.44 ± 0.61 |
| transformer | 2026H1 | news_untimed | 5 | 6.140 ± 0.012 | 54.01 ± 0.40 | +2.46 ± 0.59 |
| transformer | 2026H1 | price | 5 | 6.145 ± 0.020 | 52.92 ± 1.56 | +2.06 ± 0.75 |
| transformer | 2026H1 | sentiment | 5 | 6.137 ± 0.024 | 53.31 ± 1.10 | +2.45 ± 0.72 |
| transformer | 2026H2 | news | 5 | 6.836 ± 0.024 | 52.54 ± 1.19 | +2.93 ± 0.76 |
| transformer | 2026H2 | news_untimed | 5 | 6.837 ± 0.010 | 52.51 ± 1.21 | +2.72 ± 1.48 |
| transformer | 2026H2 | price | 5 | 6.845 ± 0.012 | 52.00 ± 0.41 | +2.70 ± 0.31 |
| transformer | 2026H2 | sentiment | 5 | 6.825 ± 0.023 | 53.21 ± 0.86 | +3.26 ± 0.70 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1230 | +0.34 | -1.46 |
| lstm | 1–9 | 12641 | +0.37 | -1.05 |
| lstm | 10–29 | 13398 | +0.17 | -0.16 |
| lstm | 30–49 | 3629 | +0.01 | +0.22 |
| lstm | 50 (cap) | 3147 | +0.38 | -0.44 |
| transformer | 0 | 1230 | +2.39 | +1.06 |
| transformer | 1–9 | 12641 | +0.48 | +0.28 |
| transformer | 10–29 | 13398 | +0.26 | +0.60 |
| transformer | 30–49 | 3629 | -0.13 | +1.79 |
| transformer | 50 (cap) | 3147 | -0.08 | +1.14 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
