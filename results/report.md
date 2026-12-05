# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.90 | +0.0016 | +1.57 | +1.82 | +1.76 | 1.713 |
| Price-only LSTM (main baseline) | 6.529 | 6.384 | -2.28 | 51.18 | +0.0254 | +1.54 | +1.77 | +1.76 | 1.722 |
| Price-only TRANSFORMER (main baseline) | 6.420 | 6.384 | -0.56 | 51.46 | +0.0385 | +1.41 | +1.93 | +1.76 | 1.710 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.31 | 0.6199 |
| Price only (lstm) | -1.58 | 0.9433 |
| News + price (MarketOracle) (lstm) | -0.52 | 0.6997 |
| Sentiment score + price (lstm) | -0.26 | 0.6011 |
| News, not time-organised (lstm) | -1.11 | 0.8659 |
| Price only (transformer) | -0.57 | 0.7167 |
| News + price (MarketOracle) (transformer) | -0.09 | 0.5339 |
| Sentiment score + price (transformer) | -0.06 | 0.5240 |
| News, not time-organised (transformer) | +0.09 | 0.4651 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.529 | 6.384 | -2.28 | 51.18 | +0.0254 | +1.54 | +1.77 | +1.76 | 1.722 |
| lstm | News + price (MarketOracle) | 6.415 | 6.384 | -0.48 | 51.33 | +0.0190 | +1.63 | +1.74 | +1.76 | 1.710 |
| lstm | Sentiment score + price | 6.394 | 6.384 | -0.16 | 51.22 | +0.0151 | +1.73 | +1.77 | +1.76 | 1.708 |
| lstm | News, not time-organised | 6.472 | 6.384 | -1.38 | 51.39 | +0.0297 | +1.77 | +1.84 | +1.76 | 1.714 |
| transformer | Price only | 6.420 | 6.384 | -0.56 | 51.46 | +0.0385 | +1.41 | +1.93 | +1.76 | 1.710 |
| transformer | News + price (MarketOracle) | 6.384 | 6.384 | -0.01 | 51.41 | +0.0378 | +1.60 | +2.02 | +1.76 | 1.708 |
| transformer | Sentiment score + price | 6.380 | 6.384 | +0.06 | 51.69 | +0.0449 | +1.73 | +1.74 | +1.76 | 1.707 |
| transformer | News, not time-organised | 6.371 | 6.384 | +0.21 | 51.73 | +0.0560 | +1.73 | +1.87 | +1.76 | 1.705 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +2.88 | 0.0020 | 0.2516 |
| lstm | Sentiment score + price | +2.37 | 0.0090 | 0.4434 |
| lstm | News, not time-organised | +2.42 | 0.0077 | 0.1342 |
| transformer | News + price (MarketOracle) | +2.22 | 0.0132 | 0.6048 |
| transformer | Sentiment score + price | +2.03 | 0.0211 | 0.1676 |
| transformer | News, not time-organised | +2.93 | 0.0017 | 0.1088 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.64 | -0.35 | -0.04 | 4.560 | 4.530 | 51.35 | 51.70 |
| lstm | 2024H2 | -0.15 | +0.02 | -0.26 | 5.070 | 5.078 | 50.57 | 50.56 |
| lstm | 2025H1 | -0.29 | +0.85 | +0.63 | 6.828 | 6.848 | 52.47 | 51.62 |
| lstm | 2025H2 | +0.42 | +0.76 | -1.43 | 4.083 | 4.066 | 50.61 | 49.84 |
| lstm | 2026H1 | -1.68 | -0.97 | -0.99 | 9.135 | 9.290 | 52.28 | 53.25 |
| lstm | 2026H2 | -6.81 | +0.67 | +1.27 | 10.081 | 10.818 | 50.56 | 49.89 |
| transformer | 2024H1 | +0.27 | -0.39 | -0.46 | 4.533 | 4.521 | 51.94 | 52.33 |
| transformer | 2024H2 | +0.07 | -0.35 | -0.41 | 5.095 | 5.092 | 50.76 | 51.11 |
| transformer | 2025H1 | -0.85 | +0.78 | +0.49 | 6.833 | 6.892 | 52.45 | 51.67 |
| transformer | 2025H2 | -0.17 | -0.16 | +0.62 | 4.091 | 4.098 | 50.38 | 50.54 |
| transformer | 2026H1 | -0.83 | +0.42 | +1.04 | 9.224 | 9.301 | 52.32 | 51.90 |
| transformer | 2026H2 | -1.14 | -0.82 | -0.09 | 9.698 | 9.810 | 50.43 | 51.25 |

- **lstm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 4/6 (p=0.344), Sharpe in 2/6 (p=0.891).
- **transformer**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 2/6 (p=0.891), Sharpe in 3/6 (p=0.656).

### Seed variability (mean ± std over seeds, per run before ensembling)

| backbone | fold | variant | seeds | MSE×1e4 | DA % | Sharpe L/S |
|---|---|---|---|---|---|---|
| baseline | 2024H1 | mean | 1 | 4.556 ± 0.000 | 51.05 ± 0.00 | +3.13 ± 0.00 |
| baseline | 2024H1 | naive | 1 | 4.575 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H1 | ridge | 1 | 4.555 ± 0.000 | 51.05 ± 0.00 | +3.13 ± 0.00 |
| baseline | 2024H2 | mean | 1 | 5.027 ± 0.000 | 50.05 ± 0.00 | +0.36 ± 0.00 |
| baseline | 2024H2 | naive | 1 | 5.008 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H2 | ridge | 1 | 5.037 ± 0.000 | 50.36 ± 0.00 | +0.41 ± 0.00 |
| baseline | 2025H1 | mean | 1 | 6.877 ± 0.000 | 52.36 ± 0.00 | +0.56 ± 0.00 |
| baseline | 2025H1 | naive | 1 | 6.869 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H1 | ridge | 1 | 6.867 ± 0.000 | 52.32 ± 0.00 | +0.54 ± 0.00 |
| baseline | 2025H2 | mean | 1 | 4.068 ± 0.000 | 50.63 ± 0.00 | +3.26 ± 0.00 |
| baseline | 2025H2 | naive | 1 | 4.083 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H2 | ridge | 1 | 4.155 ± 0.000 | 48.85 ± 0.00 | +1.36 ± 0.00 |
| baseline | 2026H1 | mean | 1 | 9.258 ± 0.000 | 52.25 ± 0.00 | +3.90 ± 0.00 |
| baseline | 2026H1 | naive | 1 | 9.311 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H1 | ridge | 1 | 9.237 ± 0.000 | 52.26 ± 0.00 | +3.92 ± 0.00 |
| baseline | 2026H2 | mean | 1 | 9.612 ± 0.000 | 50.68 ± 0.00 | +0.83 ± 0.00 |
| baseline | 2026H2 | naive | 1 | 9.610 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H2 | ridge | 1 | 9.631 ± 0.000 | 50.66 ± 0.00 | +0.82 ± 0.00 |
| lstm | 2024H1 | news | 5 | 4.567 ± 0.009 | 51.40 ± 0.32 | +3.04 ± 0.33 |
| lstm | 2024H1 | news_untimed | 5 | 4.547 ± 0.013 | 51.45 ± 0.53 | +3.29 ± 0.45 |
| lstm | 2024H1 | price | 5 | 4.538 ± 0.005 | 51.59 ± 0.38 | +3.53 ± 0.39 |
| lstm | 2024H1 | sentiment | 5 | 4.563 ± 0.012 | 51.45 ± 0.45 | +3.06 ± 0.86 |
| lstm | 2024H2 | news | 5 | 5.080 ± 0.044 | 50.42 ± 0.41 | +0.30 ± 0.22 |
| lstm | 2024H2 | news_untimed | 5 | 5.052 ± 0.025 | 50.04 ± 0.41 | +0.14 ± 0.35 |
| lstm | 2024H2 | price | 5 | 5.083 ± 0.027 | 50.40 ± 0.35 | +0.48 ± 0.19 |
| lstm | 2024H2 | sentiment | 5 | 5.086 ± 0.030 | 50.86 ± 0.26 | +0.52 ± 0.25 |
| lstm | 2025H1 | news | 5 | 6.839 ± 0.015 | 52.20 ± 0.34 | +0.75 ± 0.11 |
| lstm | 2025H1 | news_untimed | 5 | 6.826 ± 0.017 | 52.22 ± 0.47 | +0.77 ± 0.27 |
| lstm | 2025H1 | price | 5 | 6.852 ± 0.011 | 51.49 ± 0.64 | +0.10 ± 0.41 |
| lstm | 2025H1 | sentiment | 5 | 6.852 ± 0.008 | 51.53 ± 0.56 | +0.66 ± 0.35 |
| lstm | 2025H2 | news | 5 | 4.102 ± 0.017 | 50.30 ± 0.06 | +0.84 ± 1.76 |
| lstm | 2025H2 | news_untimed | 5 | 4.079 ± 0.009 | 50.49 ± 0.36 | +2.43 ± 0.78 |
| lstm | 2025H2 | price | 5 | 4.074 ± 0.012 | 50.23 ± 0.34 | +2.56 ± 0.98 |
| lstm | 2025H2 | sentiment | 5 | 4.091 ± 0.014 | 50.44 ± 0.38 | +0.99 ± 1.73 |
| lstm | 2026H1 | news | 5 | 9.192 ± 0.037 | 52.23 ± 0.57 | +4.34 ± 0.43 |
| lstm | 2026H1 | news_untimed | 5 | 9.196 ± 0.065 | 52.10 ± 0.38 | +4.19 ± 0.30 |
| lstm | 2026H1 | price | 5 | 9.555 ± 0.518 | 52.88 ± 0.78 | +4.91 ± 0.80 |
| lstm | 2026H1 | sentiment | 5 | 9.190 ± 0.026 | 51.78 ± 0.20 | +4.13 ± 0.45 |
| lstm | 2026H2 | news | 5 | 10.245 ± 0.474 | 50.64 ± 0.86 | +0.89 ± 0.90 |
| lstm | 2026H2 | news_untimed | 5 | 10.876 ± 0.627 | 50.70 ± 0.83 | +0.52 ± 0.67 |
| lstm | 2026H2 | price | 5 | 11.154 ± 1.202 | 50.08 ± 0.58 | -0.21 ± 0.81 |
| lstm | 2026H2 | sentiment | 5 | 9.919 ± 0.260 | 50.95 ± 0.47 | +0.95 ± 0.60 |
| transformer | 2024H1 | news | 5 | 4.566 ± 0.020 | 52.31 ± 0.86 | +4.11 ± 0.95 |
| transformer | 2024H1 | news_untimed | 5 | 4.547 ± 0.019 | 52.12 ± 0.48 | +3.75 ± 0.55 |
| transformer | 2024H1 | price | 5 | 4.538 ± 0.009 | 52.22 ± 0.88 | +3.46 ± 0.61 |
| transformer | 2024H1 | sentiment | 5 | 4.578 ± 0.031 | 52.13 ± 1.00 | +3.82 ± 1.10 |
| transformer | 2024H2 | news | 5 | 5.120 ± 0.034 | 50.66 ± 0.50 | +0.20 ± 0.36 |
| transformer | 2024H2 | news_untimed | 5 | 5.058 ± 0.048 | 51.25 ± 1.00 | +0.72 ± 0.44 |
| transformer | 2024H2 | price | 5 | 5.120 ± 0.067 | 51.14 ± 0.79 | +0.58 ± 0.36 |
| transformer | 2024H2 | sentiment | 5 | 5.075 ± 0.051 | 51.33 ± 0.76 | +0.62 ± 0.33 |
| transformer | 2025H1 | news | 5 | 6.880 ± 0.068 | 51.83 ± 0.83 | +0.80 ± 0.63 |
| transformer | 2025H1 | news_untimed | 5 | 6.847 ± 0.031 | 51.61 ± 0.87 | +0.64 ± 0.40 |
| transformer | 2025H1 | price | 5 | 6.968 ± 0.083 | 51.77 ± 0.94 | +0.45 ± 0.56 |
| transformer | 2025H1 | sentiment | 5 | 6.917 ± 0.084 | 52.04 ± 1.02 | +0.64 ± 0.44 |
| transformer | 2025H2 | news | 5 | 4.116 ± 0.023 | 50.22 ± 0.38 | +0.86 ± 1.62 |
| transformer | 2025H2 | news_untimed | 5 | 4.108 ± 0.009 | 50.48 ± 0.29 | +0.95 ± 1.88 |
| transformer | 2025H2 | price | 5 | 4.122 ± 0.029 | 50.29 ± 0.56 | +1.07 ± 1.25 |
| transformer | 2025H2 | sentiment | 5 | 4.106 ± 0.039 | 50.40 ± 0.77 | +1.66 ± 1.95 |
| transformer | 2026H1 | news | 5 | 9.290 ± 0.053 | 51.49 ± 0.79 | +3.00 ± 1.21 |
| transformer | 2026H1 | news_untimed | 5 | 9.295 ± 0.089 | 51.93 ± 0.73 | +3.30 ± 0.53 |
| transformer | 2026H1 | price | 5 | 9.380 ± 0.168 | 51.31 ± 0.79 | +2.50 ± 1.38 |
| transformer | 2026H1 | sentiment | 5 | 9.361 ± 0.162 | 51.77 ± 0.94 | +3.38 ± 0.89 |
| transformer | 2026H2 | news | 5 | 9.768 ± 0.182 | 51.03 ± 0.66 | +2.00 ± 0.94 |
| transformer | 2026H2 | news_untimed | 5 | 9.853 ± 0.166 | 50.89 ± 1.20 | +1.93 ± 0.72 |
| transformer | 2026H2 | price | 5 | 9.882 ± 0.192 | 51.28 ± 0.63 | +1.64 ± 0.83 |
| transformer | 2026H2 | sentiment | 5 | 9.772 ± 0.263 | 50.69 ± 0.70 | +1.36 ± 0.51 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | -0.49 | +0.33 |
| lstm | 1–9 | 12656 | -1.43 | +0.55 |
| lstm | 10–29 | 13411 | -1.95 | -0.10 |
| lstm | 30–49 | 3644 | -2.32 | -0.33 |
| lstm | 50 (cap) | 3157 | -1.72 | -0.10 |
| transformer | 0 | 1224 | +1.48 | -1.72 |
| transformer | 1–9 | 12656 | -0.35 | +0.08 |
| transformer | 10–29 | 13411 | -0.64 | +0.21 |
| transformer | 30–49 | 3644 | -1.03 | -0.96 |
| transformer | 50 (cap) | 3157 | -0.73 | +0.00 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![kline_2317_news_lstm](figures/kline_2317_news_lstm.png)
![kline_2330_news_lstm](figures/kline_2330_news_lstm.png)
![kline_2330_news_transformer](figures/kline_2330_news_transformer.png)
![kline_2330_price_lstm](figures/kline_2330_price_lstm.png)
![kline_2330_ridge_baseline](figures/kline_2330_ridge_baseline.png)
![loss_curve_lstm](figures/loss_curve_lstm.png)
![loss_curve_transformer](figures/loss_curve_transformer.png)
![per_period_gain](figures/per_period_gain.png)
![splits](figures/splits.png)
