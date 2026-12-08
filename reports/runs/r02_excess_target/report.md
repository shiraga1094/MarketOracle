# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.92 | +0.0017 | +1.58 | +1.82 | +1.76 | 1.713 |
| Price-only LSTM (main baseline) | 6.376 | 6.384 | +0.11 | 51.35 | +0.0396 | +1.95 | +1.80 | +1.76 | 1.703 |
| Price-only TRANSFORMER (main baseline) | 6.358 | 6.384 | +0.40 | 51.52 | +0.0423 | +2.05 | +2.07 | +1.76 | 1.702 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.30 | 0.6188 |
| Price only (lstm) | +0.33 | 0.3712 |
| News + price (MarketOracle) (lstm) | +0.64 | 0.2610 |
| Price only (transformer) | +1.25 | 0.1049 |
| News + price (MarketOracle) (transformer) | +1.12 | 0.1324 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.376 | 6.384 | +0.11 | 51.35 | +0.0396 | +1.95 | +1.80 | +1.76 | 1.703 |
| lstm | News + price (MarketOracle) | 6.374 | 6.384 | +0.15 | 50.49 | +0.0288 | +1.40 | +1.65 | +1.76 | 1.703 |
| transformer | Price only | 6.358 | 6.384 | +0.40 | 51.52 | +0.0423 | +2.05 | +2.07 | +1.76 | 1.702 |
| transformer | News + price (MarketOracle) | 6.361 | 6.384 | +0.35 | 50.60 | +0.0372 | +1.99 | +1.99 | +1.76 | 1.701 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +0.29 | 0.3843 | 0.9986 |
| transformer | News + price (MarketOracle) | -0.27 | 0.6062 | 0.9992 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.58 | -1.53 | -2.64 | 4.555 | 4.528 | 50.92 | 52.46 |
| lstm | 2024H2 | -0.34 | +0.57 | -0.00 | 5.026 | 5.043 | 51.80 | 51.23 |
| lstm | 2025H1 | +0.19 | -2.20 | +0.39 | 6.848 | 6.835 | 49.18 | 51.38 |
| lstm | 2025H2 | +0.19 | -0.07 | -1.16 | 4.091 | 4.083 | 50.21 | 50.28 |
| lstm | 2026H1 | +0.24 | -0.99 | -0.91 | 9.277 | 9.255 | 50.22 | 51.21 |
| lstm | 2026H2 | -0.94 | -1.12 | -0.34 | 9.594 | 9.685 | 50.58 | 51.70 |
| transformer | 2024H1 | +0.25 | -2.62 | -2.06 | 4.537 | 4.526 | 50.76 | 53.38 |
| transformer | 2024H2 | +0.46 | -1.27 | -0.38 | 5.049 | 5.026 | 50.61 | 51.87 |
| transformer | 2025H1 | +0.07 | -0.44 | +0.35 | 6.826 | 6.821 | 50.47 | 50.92 |
| transformer | 2025H2 | -0.27 | -0.61 | +0.56 | 4.085 | 4.096 | 50.90 | 51.51 |
| transformer | 2026H1 | +0.11 | -0.26 | -0.34 | 9.273 | 9.262 | 50.29 | 50.55 |
| transformer | 2026H2 | -0.31 | -0.12 | +1.03 | 9.526 | 9.556 | 50.51 | 50.63 |

- **lstm**: news wins MSE in 2/6 periods (sign-test p=0.891), DA in 1/6 (p=0.984), Sharpe in 1/6 (p=0.984).
- **transformer**: news wins MSE in 2/6 periods (sign-test p=0.891), DA in 0/6 (p=1.000), Sharpe in 3/6 (p=0.656).

### Seed variability (mean ± std over seeds, per run before ensembling)

| backbone | fold | variant | seeds | MSE×1e4 | DA % | Sharpe L/S |
|---|---|---|---|---|---|---|
| baseline | 2024H1 | mean | 1 | 4.556 ± 0.000 | 51.05 ± 0.00 | +3.13 ± 0.00 |
| baseline | 2024H1 | naive | 1 | 4.575 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H1 | ridge | 1 | 4.555 ± 0.000 | 51.05 ± 0.00 | +3.13 ± 0.00 |
| baseline | 2024H2 | mean | 1 | 5.027 ± 0.000 | 50.05 ± 0.00 | +0.36 ± 0.00 |
| baseline | 2024H2 | naive | 1 | 5.008 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2024H2 | ridge | 1 | 5.037 ± 0.000 | 50.35 ± 0.00 | +0.40 ± 0.00 |
| baseline | 2025H1 | mean | 1 | 6.877 ± 0.000 | 52.36 ± 0.00 | +0.56 ± 0.00 |
| baseline | 2025H1 | naive | 1 | 6.869 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H1 | ridge | 1 | 6.867 ± 0.000 | 52.32 ± 0.00 | +0.54 ± 0.00 |
| baseline | 2025H2 | mean | 1 | 4.068 ± 0.000 | 50.63 ± 0.00 | +3.26 ± 0.00 |
| baseline | 2025H2 | naive | 1 | 4.083 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2025H2 | ridge | 1 | 4.155 ± 0.000 | 48.97 ± 0.00 | +1.44 ± 0.00 |
| baseline | 2026H1 | mean | 1 | 9.258 ± 0.000 | 52.25 ± 0.00 | +3.90 ± 0.00 |
| baseline | 2026H1 | naive | 1 | 9.311 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H1 | ridge | 1 | 9.237 ± 0.000 | 52.26 ± 0.00 | +3.92 ± 0.00 |
| baseline | 2026H2 | mean | 1 | 9.611 ± 0.000 | 50.68 ± 0.00 | +0.83 ± 0.00 |
| baseline | 2026H2 | naive | 1 | 9.609 ± 0.000 | nan ± 0.00 | +nan ± 0.00 |
| baseline | 2026H2 | ridge | 1 | 9.631 ± 0.000 | 50.66 ± 0.00 | +0.82 ± 0.00 |
| lstm | 2024H1 | news | 5 | 4.573 ± 0.025 | 50.62 ± 0.47 | +1.70 ± 1.13 |
| lstm | 2024H1 | price | 5 | 4.539 ± 0.015 | 52.06 ± 0.79 | +2.98 ± 0.60 |
| lstm | 2024H2 | news | 5 | 5.042 ± 0.035 | 51.29 ± 0.43 | +0.66 ± 0.16 |
| lstm | 2024H2 | price | 5 | 5.057 ± 0.037 | 51.01 ± 0.61 | +0.28 ± 0.40 |
| lstm | 2025H1 | news | 5 | 6.851 ± 0.018 | 49.44 ± 0.59 | +1.47 ± 0.71 |
| lstm | 2025H1 | price | 5 | 6.836 ± 0.011 | 51.40 ± 0.77 | +1.61 ± 0.50 |
| lstm | 2025H2 | news | 5 | 4.098 ± 0.022 | 50.73 ± 0.72 | +0.62 ± 1.82 |
| lstm | 2025H2 | price | 5 | 4.085 ± 0.013 | 50.76 ± 0.41 | +2.34 ± 1.10 |
| lstm | 2026H1 | news | 5 | 9.286 ± 0.034 | 50.09 ± 0.62 | +1.38 ± 1.43 |
| lstm | 2026H1 | price | 5 | 9.260 ± 0.033 | 51.07 ± 0.23 | +2.97 ± 1.22 |
| lstm | 2026H2 | news | 5 | 9.619 ± 0.039 | 50.16 ± 0.66 | +1.32 ± 0.56 |
| lstm | 2026H2 | price | 5 | 9.705 ± 0.048 | 51.62 ± 0.63 | +2.12 ± 0.46 |
| transformer | 2024H1 | news | 5 | 4.547 ± 0.015 | 50.97 ± 0.94 | +2.52 ± 1.44 |
| transformer | 2024H1 | price | 5 | 4.534 ± 0.007 | 51.69 ± 0.54 | +3.82 ± 0.73 |
| transformer | 2024H2 | news | 5 | 5.066 ± 0.022 | 50.81 ± 0.84 | +0.01 ± 0.69 |
| transformer | 2024H2 | price | 5 | 5.037 ± 0.038 | 51.36 ± 1.06 | +0.45 ± 0.59 |
| transformer | 2025H1 | news | 5 | 6.832 ± 0.024 | 50.53 ± 1.01 | +0.95 ± 0.39 |
| transformer | 2025H1 | price | 5 | 6.829 ± 0.042 | 50.14 ± 1.42 | +1.53 ± 1.04 |
| transformer | 2025H2 | news | 5 | 4.092 ± 0.009 | 50.35 ± 0.53 | +1.33 ± 1.80 |
| transformer | 2025H2 | price | 5 | 4.102 ± 0.011 | 50.60 ± 0.68 | +0.67 ± 1.58 |
| transformer | 2026H1 | news | 5 | 9.278 ± 0.035 | 50.20 ± 0.66 | +1.83 ± 1.43 |
| transformer | 2026H1 | price | 5 | 9.269 ± 0.024 | 50.53 ± 0.98 | +2.14 ± 1.27 |
| transformer | 2026H2 | news | 5 | 9.544 ± 0.032 | 50.05 ± 0.73 | +2.29 ± 1.42 |
| transformer | 2026H2 | price | 5 | 9.571 ± 0.021 | 50.28 ± 0.75 | +1.17 ± 1.11 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | +0.11 | -1.72 |
| lstm | 1–9 | 12656 | -0.13 | -1.02 |
| lstm | 10–29 | 13411 | -0.02 | -0.54 |
| lstm | 30–49 | 3644 | -0.15 | +0.41 |
| lstm | 50 (cap) | 3157 | +0.15 | -2.03 |
| transformer | 0 | 1224 | +1.58 | -2.37 |
| transformer | 1–9 | 12656 | +0.04 | -1.45 |
| transformer | 10–29 | 13411 | -0.07 | -0.23 |
| transformer | 30–49 | 3644 | -0.12 | -0.93 |
| transformer | 50 (cap) | 3157 | +0.22 | -0.51 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
