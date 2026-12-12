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
| News + price (MarketOracle) (lstm) | +1.43 | 0.0757 |
| Sentiment score + price (lstm) | +2.40 | 0.0082 |
| News, not time-organised (lstm) | +1.92 | 0.0276 |
| Price only (transformer) | +1.08 | 0.1407 |
| News + price (MarketOracle) (transformer) | +0.39 | 0.3487 |
| Sentiment score + price (transformer) | +1.38 | 0.0841 |
| News, not time-organised (transformer) | +0.77 | 0.2214 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 4.205 | 4.236 | +0.75 | 53.04 | +0.0811 | +2.37 | +1.18 | -0.81 | 1.410 |
| lstm | News + price (MarketOracle) | 4.215 | 4.236 | +0.50 | 53.14 | +0.0851 | +2.60 | +1.19 | -0.81 | 1.412 |
| lstm | Sentiment score + price | 4.207 | 4.236 | +0.68 | 52.87 | +0.0854 | +2.47 | +1.34 | -0.81 | 1.411 |
| lstm | News, not time-organised | 4.208 | 4.236 | +0.67 | 52.73 | +0.0852 | +2.63 | +1.44 | -0.81 | 1.411 |
| transformer | Price only | 4.218 | 4.236 | +0.42 | 51.74 | +0.0711 | +1.57 | +0.79 | -0.81 | 1.413 |
| transformer | News + price (MarketOracle) | 4.233 | 4.236 | +0.08 | 52.52 | +0.0814 | +2.05 | +1.12 | -0.81 | 1.415 |
| transformer | Sentiment score + price | 4.215 | 4.236 | +0.49 | 52.30 | +0.0768 | +2.04 | +1.10 | -0.81 | 1.413 |
| transformer | News, not time-organised | 4.223 | 4.236 | +0.31 | 52.39 | +0.0787 | +2.24 | +1.18 | -0.81 | 1.414 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | -1.15 | 0.8744 | 0.3358 |
| lstm | Sentiment score + price | -0.43 | 0.6675 | 0.7701 |
| lstm | News, not time-organised | -0.94 | 0.8262 | 0.9231 |
| transformer | News + price (MarketOracle) | -1.11 | 0.8675 | 0.0010 |
| transformer | Sentiment score + price | +0.30 | 0.3824 | 0.0116 |
| transformer | News, not time-organised | -0.53 | 0.7018 | 0.0038 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.86 | -0.52 | +0.67 | 3.370 | 3.341 | 51.36 | 51.89 |
| lstm | 2024H2 | +0.09 | +0.99 | +0.99 | 3.310 | 3.307 | 55.17 | 54.18 |
| lstm | 2025H1 | +0.57 | +0.84 | +0.69 | 3.446 | 3.427 | 51.75 | 50.90 |
| lstm | 2025H2 | +0.62 | -0.98 | -1.10 | 3.075 | 3.056 | 52.26 | 53.24 |
| lstm | 2026H1 | +0.12 | -0.39 | -0.37 | 6.121 | 6.114 | 54.37 | 54.76 |
| lstm | 2026H2 | -0.33 | +0.88 | +0.69 | 6.815 | 6.838 | 54.09 | 53.21 |
| transformer | 2024H1 | +2.19 | -0.49 | +0.74 | 3.408 | 3.335 | 51.96 | 52.45 |
| transformer | 2024H2 | +0.25 | +1.53 | +1.38 | 3.356 | 3.348 | 53.98 | 52.46 |
| transformer | 2025H1 | +0.64 | -0.42 | -0.01 | 3.430 | 3.408 | 51.01 | 51.43 |
| transformer | 2025H2 | +0.21 | +1.41 | +0.62 | 3.101 | 3.094 | 51.15 | 49.74 |
| transformer | 2026H1 | -0.18 | +1.93 | +0.72 | 6.126 | 6.137 | 54.14 | 52.21 |
| transformer | 2026H2 | -0.31 | +0.57 | +0.10 | 6.815 | 6.836 | 53.00 | 52.43 |

- **lstm**: news wins MSE in 1/6 periods (sign-test p=0.984), DA in 3/6 (p=0.656), Sharpe in 4/6 (p=0.344).
- **transformer**: news wins MSE in 2/6 periods (sign-test p=0.891), DA in 4/6 (p=0.344), Sharpe in 5/6 (p=0.109).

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
| lstm | 2024H1 | news | 5 | 3.404 ± 0.033 | 51.41 ± 0.42 | +3.05 ± 0.30 |
| lstm | 2024H1 | news_untimed | 3 | 3.347 ± 0.010 | 51.89 ± 1.09 | +3.39 ± 1.32 |
| lstm | 2024H1 | price | 5 | 3.346 ± 0.009 | 51.71 ± 0.62 | +2.10 ± 0.71 |
| lstm | 2024H1 | sentiment | 3 | 3.358 ± 0.007 | 50.95 ± 0.19 | +1.91 ± 0.23 |
| lstm | 2024H2 | news | 5 | 3.325 ± 0.019 | 54.01 ± 0.72 | +2.64 ± 0.90 |
| lstm | 2024H2 | news_untimed | 3 | 3.328 ± 0.034 | 53.05 ± 0.85 | +2.33 ± 0.69 |
| lstm | 2024H2 | price | 5 | 3.312 ± 0.017 | 54.00 ± 1.05 | +2.68 ± 1.04 |
| lstm | 2024H2 | sentiment | 3 | 3.309 ± 0.011 | 54.16 ± 0.32 | +2.75 ± 0.31 |
| lstm | 2025H1 | news | 5 | 3.452 ± 0.013 | 51.35 ± 0.41 | +1.49 ± 0.17 |
| lstm | 2025H1 | news_untimed | 3 | 3.440 ± 0.015 | 51.78 ± 0.31 | +1.75 ± 0.19 |
| lstm | 2025H1 | price | 5 | 3.447 ± 0.023 | 50.86 ± 0.62 | +0.70 ± 0.35 |
| lstm | 2025H1 | sentiment | 3 | 3.435 ± 0.006 | 51.10 ± 0.32 | +1.01 ± 0.36 |
| lstm | 2025H2 | news | 5 | 3.085 ± 0.020 | 52.21 ± 1.33 | +1.99 ± 0.21 |
| lstm | 2025H2 | news_untimed | 3 | 3.083 ± 0.012 | 52.03 ± 1.13 | +1.51 ± 0.63 |
| lstm | 2025H2 | price | 5 | 3.059 ± 0.006 | 52.51 ± 1.19 | +2.34 ± 0.86 |
| lstm | 2025H2 | sentiment | 3 | 3.064 ± 0.010 | 52.51 ± 0.64 | +2.47 ± 0.66 |
| lstm | 2026H1 | news | 5 | 6.126 ± 0.003 | 54.07 ± 0.62 | +2.86 ± 0.39 |
| lstm | 2026H1 | news_untimed | 3 | 6.126 ± 0.006 | 54.04 ± 0.48 | +2.71 ± 0.51 |
| lstm | 2026H1 | price | 5 | 6.119 ± 0.005 | 54.56 ± 0.32 | +3.13 ± 0.29 |
| lstm | 2026H1 | sentiment | 3 | 6.126 ± 0.006 | 53.73 ± 0.39 | +3.10 ± 0.22 |
| lstm | 2026H2 | news | 5 | 6.821 ± 0.012 | 54.18 ± 0.53 | +3.95 ± 0.54 |
| lstm | 2026H2 | news_untimed | 3 | 6.834 ± 0.006 | 53.65 ± 0.51 | +3.81 ± 0.90 |
| lstm | 2026H2 | price | 5 | 6.841 ± 0.012 | 53.30 ± 0.98 | +3.20 ± 0.50 |
| lstm | 2026H2 | sentiment | 3 | 6.832 ± 0.008 | 54.01 ± 1.02 | +4.02 ± 0.81 |
| transformer | 2024H1 | news | 5 | 3.443 ± 0.023 | 52.04 ± 0.29 | +3.98 ± 0.48 |
| transformer | 2024H1 | news_untimed | 3 | 3.345 ± 0.008 | 52.11 ± 0.23 | +4.44 ± 0.50 |
| transformer | 2024H1 | price | 5 | 3.347 ± 0.010 | 52.10 ± 0.95 | +2.86 ± 1.63 |
| transformer | 2024H1 | sentiment | 3 | 3.357 ± 0.005 | 51.52 ± 0.19 | +2.75 ± 0.84 |
| transformer | 2024H2 | news | 5 | 3.385 ± 0.042 | 53.60 ± 0.37 | +2.61 ± 0.43 |
| transformer | 2024H2 | news_untimed | 3 | 3.409 ± 0.054 | 52.17 ± 0.83 | +1.54 ± 0.11 |
| transformer | 2024H2 | price | 5 | 3.356 ± 0.014 | 52.43 ± 0.45 | +1.13 ± 0.42 |
| transformer | 2024H2 | sentiment | 3 | 3.354 ± 0.042 | 52.70 ± 1.22 | +2.01 ± 0.80 |
| transformer | 2025H1 | news | 5 | 3.441 ± 0.014 | 51.17 ± 0.85 | +1.20 ± 0.80 |
| transformer | 2025H1 | news_untimed | 3 | 3.431 ± 0.002 | 51.21 ± 0.99 | +1.21 ± 0.83 |
| transformer | 2025H1 | price | 5 | 3.421 ± 0.027 | 51.22 ± 0.87 | +1.21 ± 0.40 |
| transformer | 2025H1 | sentiment | 3 | 3.435 ± 0.016 | 51.12 ± 0.38 | +1.08 ± 0.70 |
| transformer | 2025H2 | news | 5 | 3.115 ± 0.036 | 50.64 ± 1.15 | +0.53 ± 1.15 |
| transformer | 2025H2 | news_untimed | 3 | 3.090 ± 0.016 | 51.36 ± 1.90 | +1.30 ± 2.09 |
| transformer | 2025H2 | price | 5 | 3.101 ± 0.005 | 49.86 ± 2.11 | -0.19 ± 1.31 |
| transformer | 2025H2 | sentiment | 3 | 3.093 ± 0.021 | 50.71 ± 0.48 | +0.60 ± 0.20 |
| transformer | 2026H1 | news | 5 | 6.135 ± 0.019 | 54.31 ± 0.38 | +2.55 ± 0.32 |
| transformer | 2026H1 | news_untimed | 3 | 6.143 ± 0.024 | 54.37 ± 0.30 | +2.48 ± 0.14 |
| transformer | 2026H1 | price | 5 | 6.145 ± 0.020 | 52.92 ± 1.56 | +2.06 ± 0.75 |
| transformer | 2026H1 | sentiment | 3 | 6.139 ± 0.019 | 53.48 ± 0.67 | +2.87 ± 0.20 |
| transformer | 2026H2 | news | 5 | 6.826 ± 0.018 | 53.11 ± 0.53 | +3.27 ± 0.50 |
| transformer | 2026H2 | news_untimed | 3 | 6.842 ± 0.004 | 52.65 ± 0.16 | +3.16 ± 0.62 |
| transformer | 2026H2 | price | 5 | 6.845 ± 0.012 | 52.00 ± 0.41 | +2.70 ± 0.31 |
| transformer | 2026H2 | sentiment | 3 | 6.825 ± 0.018 | 53.05 ± 0.22 | +2.70 ± 1.41 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1230 | +1.62 | -0.57 |
| lstm | 1–9 | 12641 | +0.45 | -0.35 |
| lstm | 10–29 | 13398 | +0.22 | +0.29 |
| lstm | 30–49 | 3629 | -0.16 | +0.55 |
| lstm | 50 (cap) | 3147 | +0.06 | +0.83 |
| transformer | 0 | 1230 | +0.85 | -0.41 |
| transformer | 1–9 | 12641 | +0.56 | +0.40 |
| transformer | 10–29 | 13398 | +0.35 | +0.65 |
| transformer | 30–49 | 3629 | -0.03 | +2.59 |
| transformer | 50 (cap) | 3147 | +0.17 | +1.05 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
