# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.92 | +0.0017 | +1.58 | +1.82 | +1.76 | 1.713 |
| Price-only LSTM (main baseline) | 6.403 | 6.384 | -0.30 | 51.20 | +0.0279 | +1.76 | +1.80 | +1.76 | 1.710 |
| Price-only TRANSFORMER (main baseline) | 6.374 | 6.384 | +0.15 | 51.48 | +0.0386 | +1.50 | +1.83 | +1.76 | 1.705 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.30 | 0.6188 |
| Price only (lstm) | -0.46 | 0.6785 |
| News + price (MarketOracle) (lstm) | +0.41 | 0.3408 |
| Price only (transformer) | +0.08 | 0.4684 |
| News + price (MarketOracle) (transformer) | +0.42 | 0.3385 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.403 | 6.384 | -0.30 | 51.20 | +0.0279 | +1.76 | +1.80 | +1.76 | 1.710 |
| lstm | News + price (MarketOracle) | 6.354 | 6.384 | +0.47 | 52.00 | +0.0607 | +2.73 | +2.15 | +1.76 | 1.706 |
| transformer | Price only | 6.374 | 6.384 | +0.15 | 51.48 | +0.0386 | +1.50 | +1.83 | +1.76 | 1.705 |
| transformer | News + price (MarketOracle) | 6.355 | 6.384 | +0.46 | 51.82 | +0.0649 | +2.24 | +2.00 | +1.76 | 1.706 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +2.01 | 0.0223 | 0.0004 |
| transformer | News + price (MarketOracle) | +1.26 | 0.1045 | 0.0811 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.50 | +0.44 | +0.64 | 4.523 | 4.546 | 51.50 | 51.05 |
| lstm | 2024H2 | -0.31 | +1.20 | +0.77 | 5.053 | 5.068 | 50.75 | 49.55 |
| lstm | 2025H1 | -0.47 | +0.37 | +1.29 | 6.791 | 6.823 | 52.88 | 52.51 |
| lstm | 2025H2 | -0.07 | +1.09 | +0.17 | 4.055 | 4.058 | 51.62 | 50.52 |
| lstm | 2026H1 | -0.34 | +0.60 | +1.12 | 9.149 | 9.181 | 52.90 | 52.30 |
| lstm | 2026H2 | -2.50 | +1.14 | +1.16 | 9.741 | 9.990 | 52.62 | 51.48 |
| transformer | 2024H1 | -0.00 | -0.41 | +0.02 | 4.514 | 4.515 | 51.52 | 51.92 |
| transformer | 2024H2 | -0.53 | -0.31 | +0.39 | 5.054 | 5.081 | 50.76 | 51.08 |
| transformer | 2025H1 | -0.45 | +1.18 | +0.77 | 6.790 | 6.821 | 52.40 | 51.21 |
| transformer | 2025H2 | -0.52 | +1.03 | +2.44 | 4.072 | 4.093 | 51.88 | 50.85 |
| transformer | 2026H1 | -0.07 | -0.53 | -0.29 | 9.191 | 9.198 | 52.01 | 52.54 |
| transformer | 2026H2 | -0.35 | +1.39 | +1.64 | 9.678 | 9.712 | 52.67 | 51.28 |

- **lstm**: news wins MSE in 6/6 periods (sign-test p=0.016), DA in 6/6 (p=0.016), Sharpe in 6/6 (p=0.016).
- **transformer**: news wins MSE in 6/6 periods (sign-test p=0.016), DA in 3/6 (p=0.656), Sharpe in 5/6 (p=0.109).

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
| lstm | 2024H1 | news | 5 | 4.530 ± 0.010 | 51.33 ± 0.62 | +3.92 ± 0.74 |
| lstm | 2024H1 | price | 5 | 4.548 ± 0.005 | 51.08 ± 0.11 | +3.17 ± 0.10 |
| lstm | 2024H2 | news | 5 | 5.067 ± 0.020 | 50.47 ± 0.77 | +0.56 ± 0.41 |
| lstm | 2024H2 | price | 5 | 5.074 ± 0.026 | 49.51 ± 0.20 | -0.11 ± 0.22 |
| lstm | 2025H1 | news | 5 | 6.807 ± 0.028 | 52.40 ± 0.55 | +1.71 ± 0.44 |
| lstm | 2025H1 | price | 5 | 6.826 ± 0.018 | 52.37 ± 0.24 | +0.57 ± 0.10 |
| lstm | 2025H2 | news | 5 | 4.065 ± 0.018 | 51.30 ± 0.51 | +3.65 ± 0.34 |
| lstm | 2025H2 | price | 5 | 4.061 ± 0.007 | 50.43 ± 0.35 | +2.83 ± 0.50 |
| lstm | 2026H1 | news | 5 | 9.157 ± 0.032 | 53.10 ± 0.44 | +5.35 ± 0.68 |
| lstm | 2026H1 | price | 5 | 9.185 ± 0.026 | 52.09 ± 0.55 | +3.95 ± 0.28 |
| lstm | 2026H2 | news | 5 | 9.816 ± 0.164 | 52.28 ± 0.63 | +2.60 ± 0.74 |
| lstm | 2026H2 | price | 5 | 10.123 ± 0.498 | 50.54 ± 0.70 | +1.13 ± 0.83 |
| transformer | 2024H1 | news | 5 | 4.523 ± 0.011 | 51.63 ± 0.31 | +3.67 ± 0.17 |
| transformer | 2024H1 | price | 5 | 4.523 ± 0.009 | 52.35 ± 0.73 | +3.85 ± 0.61 |
| transformer | 2024H2 | news | 5 | 5.071 ± 0.051 | 50.73 ± 0.67 | +0.66 ± 0.41 |
| transformer | 2024H2 | price | 5 | 5.092 ± 0.038 | 51.18 ± 1.04 | +0.43 ± 0.38 |
| transformer | 2025H1 | news | 5 | 6.803 ± 0.053 | 52.07 ± 1.28 | +1.03 ± 0.39 |
| transformer | 2025H1 | price | 5 | 6.838 ± 0.041 | 51.21 ± 0.59 | +0.11 ± 0.27 |
| transformer | 2025H2 | news | 5 | 4.081 ± 0.014 | 51.78 ± 0.34 | +3.82 ± 0.45 |
| transformer | 2025H2 | price | 5 | 4.101 ± 0.015 | 50.69 ± 0.31 | +1.43 ± 0.50 |
| transformer | 2026H1 | news | 5 | 9.214 ± 0.043 | 52.47 ± 0.33 | +4.56 ± 0.42 |
| transformer | 2026H1 | price | 5 | 9.218 ± 0.036 | 52.15 ± 0.67 | +4.05 ± 0.58 |
| transformer | 2026H2 | news | 5 | 9.725 ± 0.162 | 52.67 ± 0.62 | +3.46 ± 0.60 |
| transformer | 2026H2 | price | 5 | 9.793 ± 0.220 | 50.45 ± 1.02 | +1.01 ± 0.94 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | +0.83 | +0.49 |
| lstm | 1–9 | 12656 | -0.92 | +0.62 |
| lstm | 10–29 | 13411 | -0.82 | +0.73 |
| lstm | 30–49 | 3644 | -0.69 | +0.80 |
| lstm | 50 (cap) | 3157 | -0.69 | +1.39 |
| transformer | 0 | 1224 | +0.94 | +1.14 |
| transformer | 1–9 | 12656 | -0.26 | -0.72 |
| transformer | 10–29 | 13411 | -0.31 | +0.98 |
| transformer | 30–49 | 3644 | -0.53 | +0.08 |
| transformer | 50 (cap) | 3157 | -0.41 | +1.65 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
