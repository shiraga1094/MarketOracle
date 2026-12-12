# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34045 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 4.236 | 4.236 | +0.00 | nan | +nan | +nan | +nan | -0.81 | 1.415 |
| Historical mean return | 4.232 | 4.236 | +0.09 | 52.30 | +nan | +0.81 | +nan | -0.81 | 1.415 |
| Ridge regression (linear AR) | 4.223 | 4.236 | +0.31 | 52.30 | +0.0763 | +1.82 | +1.33 | -0.81 | 1.414 |
| Ridge + FinBERT tone (linear price+news) | 4.222 | 4.236 | +0.33 | 52.32 | +0.0782 | +1.86 | +1.41 | -0.81 | 1.414 |
| Price-only LSTM (main baseline) | 4.205 | 4.236 | +0.75 | 53.04 | +0.0811 | +2.37 | +1.18 | -0.81 | 1.410 |
| Price-only TRANSFORMER (main baseline) | 4.218 | 4.236 | +0.42 | 51.74 | +0.0711 | +1.57 | +0.79 | -0.81 | 1.413 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | +1.08 | 0.1390 |
| Ridge + FinBERT tone (linear price+news) | +1.15 | 0.1256 |
| Price only (lstm) | +2.04 | 0.0207 |
| News + price (MarketOracle) (lstm) | +2.18 | 0.0148 |
| Sentiment score + price (lstm) | +2.63 | 0.0042 |
| News, not time-organised (lstm) | +2.04 | 0.0207 |
| Price only (transformer) | +1.08 | 0.1407 |
| News + price (MarketOracle) (transformer) | +1.11 | 0.1341 |
| Sentiment score + price (transformer) | +0.64 | 0.2616 |
| News, not time-organised (transformer) | +1.48 | 0.0696 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 4.205 | 4.236 | +0.75 | 53.04 | +0.0811 | +2.37 | +1.18 | -0.81 | 1.410 |
| lstm | News + price (MarketOracle) | 4.209 | 4.236 | +0.65 | 53.14 | +0.0877 | +2.72 | +1.10 | -0.81 | 1.410 |
| lstm | Sentiment score + price | 4.211 | 4.236 | +0.58 | 52.30 | +0.0754 | +2.35 | +1.30 | -0.81 | 1.412 |
| lstm | News, not time-organised | 4.210 | 4.236 | +0.62 | 52.72 | +0.0833 | +2.67 | +1.61 | -0.81 | 1.410 |
| transformer | Price only | 4.218 | 4.236 | +0.42 | 51.74 | +0.0711 | +1.57 | +0.79 | -0.81 | 1.413 |
| transformer | News + price (MarketOracle) | 4.222 | 4.236 | +0.34 | 52.24 | +0.0807 | +2.40 | +1.12 | -0.81 | 1.415 |
| transformer | Sentiment score + price | 4.231 | 4.236 | +0.12 | 51.57 | +0.0710 | +1.59 | +0.58 | -0.81 | 1.416 |
| transformer | News, not time-organised | 4.218 | 4.236 | +0.43 | 52.33 | +0.0859 | +2.34 | +0.97 | -0.81 | 1.412 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | -0.65 | 0.7415 | 0.3510 |
| lstm | Sentiment score + price | -0.91 | 0.8181 | 0.9981 |
| lstm | News, not time-organised | -0.83 | 0.7960 | 0.9079 |
| transformer | News + price (MarketOracle) | -0.30 | 0.6169 | 0.0215 |
| transformer | Sentiment score + price | -1.44 | 0.9257 | 0.7582 |
| transformer | News, not time-organised | +0.13 | 0.4485 | 0.0115 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.16 | +0.59 | +1.49 | 3.347 | 3.341 | 52.48 | 51.89 |
| lstm | 2024H2 | +0.08 | -0.05 | +0.56 | 3.310 | 3.307 | 54.13 | 54.18 |
| lstm | 2025H1 | +0.45 | -0.21 | -0.23 | 3.442 | 3.427 | 50.69 | 50.90 |
| lstm | 2025H2 | +0.45 | -0.84 | -0.62 | 3.070 | 3.056 | 52.39 | 53.24 |
| lstm | 2026H1 | -0.02 | +0.12 | +0.04 | 6.113 | 6.114 | 54.88 | 54.76 |
| lstm | 2026H2 | -0.25 | +1.38 | +1.49 | 6.821 | 6.838 | 54.59 | 53.21 |
| transformer | 2024H1 | +0.39 | -0.21 | +0.81 | 3.348 | 3.335 | 52.24 | 52.45 |
| transformer | 2024H2 | +0.26 | +0.33 | +1.27 | 3.356 | 3.348 | 52.78 | 52.46 |
| transformer | 2025H1 | +0.85 | -0.21 | +0.84 | 3.437 | 3.408 | 51.22 | 51.43 |
| transformer | 2025H2 | -0.31 | -0.17 | +0.69 | 3.085 | 3.094 | 49.58 | 49.74 |
| transformer | 2026H1 | -0.16 | +1.81 | +0.94 | 6.128 | 6.137 | 54.02 | 52.21 |
| transformer | 2026H2 | -0.23 | +1.81 | +0.81 | 6.821 | 6.836 | 54.23 | 52.43 |

- **lstm**: news wins MSE in 2/6 periods (sign-test p=0.891), DA in 3/6 (p=0.656), Sharpe in 4/6 (p=0.344).
- **transformer**: news wins MSE in 3/6 periods (sign-test p=0.656), DA in 3/6 (p=0.656), Sharpe in 6/6 (p=0.016).

### Seed variability (mean ± std over seeds, per run before ensembling)

| backbone | fold | variant | seeds | MSE×1e4 | DA % | Sharpe L/S |
|---|---|---|---|---|---|---|
| baseline | 2024H1 | mean | 1 | 3.368 ± 0.000 | 50.96 ± 0.00 | +1.33 ± 0.00 |
| baseline | 2024H1 | naive | 1 | 3.369 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H1 | ridge | 1 | 3.365 ± 0.000 | 50.72 ± 0.00 | +0.73 ± 0.00 |
| baseline | 2024H1 | ridge_news | 1 | 3.365 ± 0.000 | 50.66 ± 0.00 | +0.75 ± 0.00 |
| baseline | 2024H2 | mean | 1 | 3.316 ± 0.000 | 51.63 ± 0.00 | +0.39 ± 0.00 |
| baseline | 2024H2 | naive | 1 | 3.317 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H2 | ridge | 1 | 3.302 ± 0.000 | 53.59 ± 0.00 | +2.14 ± 0.00 |
| baseline | 2024H2 | ridge_news | 1 | 3.301 ± 0.000 | 53.56 ± 0.00 | +2.13 ± 0.00 |
| baseline | 2025H1 | mean | 1 | 3.445 ± 0.000 | 51.05 ± 0.00 | +0.07 ± 0.00 |
| baseline | 2025H1 | naive | 1 | 3.445 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H1 | ridge | 1 | 3.431 ± 0.000 | 51.36 ± 0.00 | +1.22 ± 0.00 |
| baseline | 2025H1 | ridge_news | 1 | 3.431 ± 0.000 | 51.80 ± 0.00 | +1.36 ± 0.00 |
| baseline | 2025H2 | mean | 1 | 3.063 ± 0.000 | 54.53 ± 0.00 | +2.35 ± 0.00 |
| baseline | 2025H2 | naive | 1 | 3.070 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H2 | ridge | 1 | 3.101 ± 0.000 | 51.81 ± 0.00 | +1.42 ± 0.00 |
| baseline | 2025H2 | ridge_news | 1 | 3.099 ± 0.000 | 51.73 ± 0.00 | +1.53 ± 0.00 |
| baseline | 2026H1 | mean | 1 | 6.170 ± 0.000 | 54.27 ± 0.00 | +1.63 ± 0.00 |
| baseline | 2026H1 | naive | 1 | 6.177 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H1 | ridge | 1 | 6.150 ± 0.000 | 53.28 ± 0.00 | +2.51 ± 0.00 |
| baseline | 2026H1 | ridge_news | 1 | 6.148 ± 0.000 | 53.09 ± 0.00 | +2.48 ± 0.00 |
| baseline | 2026H2 | mean | 1 | 6.899 ± 0.000 | 50.93 ± 0.00 | -0.12 ± 0.00 |
| baseline | 2026H2 | naive | 1 | 6.907 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H2 | ridge | 1 | 6.842 ± 0.000 | 53.23 ± 0.00 | +2.79 ± 0.00 |
| baseline | 2026H2 | ridge_news | 1 | 6.842 ± 0.000 | 53.33 ± 0.00 | +2.83 ± 0.00 |
| lstm | 2024H1 | news | 5 | 3.414 ± 0.046 | 51.58 ± 0.93 | +3.41 ± 1.76 |
| lstm | 2024H1 | news_untimed | 3 | 3.338 ± 0.007 | 51.71 ± 0.55 | +3.73 ± 0.43 |
| lstm | 2024H1 | price | 5 | 3.346 ± 0.009 | 51.71 ± 0.62 | +2.10 ± 0.71 |
| lstm | 2024H1 | sentiment | 3 | 3.360 ± 0.010 | 51.04 ± 0.20 | +1.65 ± 0.49 |
| lstm | 2024H2 | news | 5 | 3.319 ± 0.017 | 53.27 ± 0.29 | +2.81 ± 0.77 |
| lstm | 2024H2 | news_untimed | 3 | 3.343 ± 0.040 | 53.02 ± 0.53 | +1.59 ± 0.38 |
| lstm | 2024H2 | price | 5 | 3.312 ± 0.017 | 54.00 ± 1.05 | +2.68 ± 1.04 |
| lstm | 2024H2 | sentiment | 3 | 3.309 ± 0.002 | 52.52 ± 0.13 | +1.92 ± 0.22 |
| lstm | 2025H1 | news | 5 | 3.447 ± 0.007 | 50.82 ± 1.05 | +0.91 ± 0.74 |
| lstm | 2025H1 | news_untimed | 3 | 3.437 ± 0.013 | 51.21 ± 0.47 | +1.24 ± 0.38 |
| lstm | 2025H1 | price | 5 | 3.447 ± 0.023 | 50.86 ± 0.62 | +0.70 ± 0.35 |
| lstm | 2025H1 | sentiment | 3 | 3.449 ± 0.017 | 51.18 ± 0.35 | +1.26 ± 0.27 |
| lstm | 2025H2 | news | 5 | 3.084 ± 0.028 | 51.72 ± 0.97 | +2.13 ± 0.84 |
| lstm | 2025H2 | news_untimed | 3 | 3.078 ± 0.022 | 51.55 ± 1.73 | +1.90 ± 1.32 |
| lstm | 2025H2 | price | 5 | 3.059 ± 0.006 | 52.51 ± 1.19 | +2.34 ± 0.86 |
| lstm | 2025H2 | sentiment | 3 | 3.073 ± 0.026 | 51.62 ± 1.34 | +2.91 ± 1.10 |
| lstm | 2026H1 | news | 5 | 6.124 ± 0.008 | 54.69 ± 0.71 | +3.50 ± 0.70 |
| lstm | 2026H1 | news_untimed | 3 | 6.118 ± 0.008 | 54.59 ± 0.23 | +3.44 ± 0.14 |
| lstm | 2026H1 | price | 5 | 6.119 ± 0.005 | 54.56 ± 0.32 | +3.13 ± 0.29 |
| lstm | 2026H1 | sentiment | 3 | 6.131 ± 0.016 | 53.21 ± 1.07 | +3.07 ± 0.91 |
| lstm | 2026H2 | news | 5 | 6.829 ± 0.026 | 54.29 ± 0.96 | +4.25 ± 0.31 |
| lstm | 2026H2 | news_untimed | 3 | 6.851 ± 0.013 | 53.86 ± 1.36 | +3.69 ± 0.88 |
| lstm | 2026H2 | price | 5 | 6.841 ± 0.012 | 53.30 ± 0.98 | +3.20 ± 0.50 |
| lstm | 2026H2 | sentiment | 3 | 6.831 ± 0.015 | 53.73 ± 1.07 | +3.05 ± 2.08 |
| transformer | 2024H1 | news | 5 | 3.379 ± 0.019 | 51.99 ± 0.49 | +3.62 ± 0.71 |
| transformer | 2024H1 | news_untimed | 3 | 3.338 ± 0.016 | 51.67 ± 0.46 | +2.95 ± 0.62 |
| transformer | 2024H1 | price | 5 | 3.347 ± 0.010 | 52.10 ± 0.95 | +2.86 ± 1.63 |
| transformer | 2024H1 | sentiment | 3 | 3.359 ± 0.007 | 51.20 ± 0.82 | +2.48 ± 0.22 |
| transformer | 2024H2 | news | 5 | 3.370 ± 0.030 | 52.30 ± 0.75 | +2.18 ± 0.71 |
| transformer | 2024H2 | news_untimed | 3 | 3.353 ± 0.010 | 53.17 ± 1.18 | +2.25 ± 0.90 |
| transformer | 2024H2 | price | 5 | 3.356 ± 0.014 | 52.43 ± 0.45 | +1.13 ± 0.42 |
| transformer | 2024H2 | sentiment | 3 | 3.397 ± 0.043 | 51.95 ± 0.76 | +1.49 ± 0.35 |
| transformer | 2025H1 | news | 5 | 3.444 ± 0.010 | 50.76 ± 0.57 | +1.36 ± 0.52 |
| transformer | 2025H1 | news_untimed | 3 | 3.447 ± 0.010 | 51.04 ± 0.40 | +1.28 ± 0.73 |
| transformer | 2025H1 | price | 5 | 3.421 ± 0.027 | 51.22 ± 0.87 | +1.21 ± 0.40 |
| transformer | 2025H1 | sentiment | 3 | 3.436 ± 0.011 | 50.47 ± 0.63 | +0.48 ± 0.53 |
| transformer | 2025H2 | news | 5 | 3.094 ± 0.006 | 49.27 ± 1.34 | +0.30 ± 1.13 |
| transformer | 2025H2 | news_untimed | 3 | 3.084 ± 0.008 | 49.97 ± 1.81 | +1.09 ± 1.81 |
| transformer | 2025H2 | price | 5 | 3.101 ± 0.005 | 49.86 ± 2.11 | -0.19 ± 1.31 |
| transformer | 2025H2 | sentiment | 3 | 3.106 ± 0.014 | 49.67 ± 1.02 | -0.20 ± 1.15 |
| transformer | 2026H1 | news | 5 | 6.146 ± 0.033 | 53.60 ± 0.44 | +2.62 ± 0.49 |
| transformer | 2026H1 | news_untimed | 3 | 6.157 ± 0.031 | 54.63 ± 0.05 | +2.58 ± 0.11 |
| transformer | 2026H1 | price | 5 | 6.145 ± 0.020 | 52.92 ± 1.56 | +2.06 ± 0.75 |
| transformer | 2026H1 | sentiment | 3 | 6.147 ± 0.007 | 52.47 ± 1.38 | +2.33 ± 0.43 |
| transformer | 2026H2 | news | 5 | 6.826 ± 0.018 | 53.90 ± 1.12 | +3.82 ± 1.03 |
| transformer | 2026H2 | news_untimed | 3 | 6.845 ± 0.024 | 53.11 ± 0.62 | +2.72 ± 1.71 |
| transformer | 2026H2 | price | 5 | 6.845 ± 0.012 | 52.00 ± 0.41 | +2.70 ± 0.31 |
| transformer | 2026H2 | sentiment | 3 | 6.836 ± 0.005 | 52.83 ± 1.12 | +3.00 ± 0.94 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1230 | +0.74 | +0.41 |
| lstm | 1–9 | 12641 | +0.35 | -0.56 |
| lstm | 10–29 | 13398 | -0.13 | +0.62 |
| lstm | 30–49 | 3629 | -0.10 | +0.61 |
| lstm | 50 (cap) | 3147 | +0.27 | -0.19 |
| transformer | 0 | 1230 | +1.32 | +0.65 |
| transformer | 1–9 | 12641 | +0.16 | +0.39 |
| transformer | 10–29 | 13398 | +0.05 | +0.52 |
| transformer | 30–49 | 3629 | -0.11 | +0.88 |
| transformer | 50 (cap) | 3147 | -0.04 | +0.22 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
