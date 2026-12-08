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
| News + price (MarketOracle) (lstm) | +0.69 | 0.2455 |
| Price only (transformer) | +0.08 | 0.4684 |
| News + price (MarketOracle) (transformer) | +0.71 | 0.2382 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.403 | 6.384 | -0.30 | 51.20 | +0.0279 | +1.76 | +1.80 | +1.76 | 1.710 |
| lstm | News + price (MarketOracle) | 6.348 | 6.384 | +0.56 | 52.06 | +0.0548 | +2.57 | +2.13 | +1.76 | 1.707 |
| transformer | Price only | 6.374 | 6.384 | +0.15 | 51.48 | +0.0386 | +1.50 | +1.83 | +1.76 | 1.705 |
| transformer | News + price (MarketOracle) | 6.343 | 6.384 | +0.64 | 51.90 | +0.0673 | +2.33 | +2.06 | +1.76 | 1.705 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +1.93 | 0.0271 | 0.0001 |
| transformer | News + price (MarketOracle) | +2.63 | 0.0043 | 0.0433 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.34 | +0.33 | +0.40 | 4.530 | 4.546 | 51.39 | 51.05 |
| lstm | 2024H2 | +0.32 | +1.68 | +1.00 | 5.085 | 5.068 | 51.23 | 49.55 |
| lstm | 2025H1 | -0.31 | +0.26 | +0.93 | 6.802 | 6.823 | 52.76 | 52.51 |
| lstm | 2025H2 | -0.07 | +0.90 | +0.09 | 4.055 | 4.058 | 51.43 | 50.52 |
| lstm | 2026H1 | -0.36 | +0.84 | +0.73 | 9.148 | 9.181 | 53.14 | 52.30 |
| lstm | 2026H2 | -3.63 | +1.14 | +1.07 | 9.628 | 9.990 | 52.62 | 51.48 |
| transformer | 2024H1 | -0.01 | -0.20 | +0.20 | 4.514 | 4.515 | 51.72 | 51.92 |
| transformer | 2024H2 | -0.69 | -0.09 | +0.49 | 5.046 | 5.081 | 50.99 | 51.08 |
| transformer | 2025H1 | -0.37 | +1.66 | +1.12 | 6.796 | 6.821 | 52.88 | 51.21 |
| transformer | 2025H2 | -0.53 | +0.61 | +1.82 | 4.072 | 4.093 | 51.46 | 50.85 |
| transformer | 2026H1 | -0.49 | -0.07 | +0.03 | 9.152 | 9.198 | 52.47 | 52.54 |
| transformer | 2026H2 | -0.73 | +0.72 | +0.84 | 9.641 | 9.712 | 52.00 | 51.28 |

- **lstm**: news wins MSE in 5/6 periods (sign-test p=0.109), DA in 6/6 (p=0.016), Sharpe in 6/6 (p=0.016).
- **transformer**: news wins MSE in 6/6 periods (sign-test p=0.016), DA in 3/6 (p=0.656), Sharpe in 6/6 (p=0.016).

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
| lstm | 2024H1 | news | 5 | 4.535 ± 0.006 | 51.10 ± 0.60 | +3.67 ± 0.35 |
| lstm | 2024H1 | price | 5 | 4.548 ± 0.005 | 51.08 ± 0.11 | +3.17 ± 0.10 |
| lstm | 2024H2 | news | 5 | 5.108 ± 0.066 | 50.71 ± 0.62 | +0.58 ± 0.24 |
| lstm | 2024H2 | price | 5 | 5.074 ± 0.026 | 49.51 ± 0.20 | -0.11 ± 0.22 |
| lstm | 2025H1 | news | 5 | 6.812 ± 0.019 | 51.99 ± 0.76 | +1.46 ± 0.32 |
| lstm | 2025H1 | price | 5 | 6.826 ± 0.018 | 52.37 ± 0.24 | +0.57 ± 0.10 |
| lstm | 2025H2 | news | 5 | 4.074 ± 0.030 | 51.75 ± 0.27 | +3.99 ± 0.38 |
| lstm | 2025H2 | price | 5 | 4.061 ± 0.007 | 50.43 ± 0.35 | +2.83 ± 0.50 |
| lstm | 2026H1 | news | 5 | 9.156 ± 0.043 | 53.52 ± 0.42 | +5.24 ± 0.90 |
| lstm | 2026H1 | price | 5 | 9.185 ± 0.026 | 52.09 ± 0.55 | +3.95 ± 0.28 |
| lstm | 2026H2 | news | 5 | 9.665 ± 0.064 | 52.29 ± 0.91 | +2.50 ± 0.52 |
| lstm | 2026H2 | price | 5 | 10.123 ± 0.498 | 50.54 ± 0.70 | +1.13 ± 0.83 |
| transformer | 2024H1 | news | 5 | 4.528 ± 0.006 | 51.63 ± 0.88 | +3.81 ± 0.72 |
| transformer | 2024H1 | price | 5 | 4.523 ± 0.009 | 52.35 ± 0.73 | +3.85 ± 0.61 |
| transformer | 2024H2 | news | 5 | 5.063 ± 0.038 | 50.97 ± 0.95 | +0.90 ± 0.64 |
| transformer | 2024H2 | price | 5 | 5.092 ± 0.038 | 51.18 ± 1.04 | +0.43 ± 0.38 |
| transformer | 2025H1 | news | 5 | 6.817 ± 0.020 | 52.21 ± 1.29 | +1.32 ± 0.38 |
| transformer | 2025H1 | price | 5 | 6.838 ± 0.041 | 51.21 ± 0.59 | +0.11 ± 0.27 |
| transformer | 2025H2 | news | 5 | 4.082 ± 0.024 | 51.24 ± 1.03 | +3.08 ± 1.10 |
| transformer | 2025H2 | price | 5 | 4.101 ± 0.015 | 50.69 ± 0.31 | +1.43 ± 0.50 |
| transformer | 2026H1 | news | 5 | 9.176 ± 0.034 | 52.33 ± 0.33 | +4.36 ± 0.25 |
| transformer | 2026H1 | price | 5 | 9.218 ± 0.036 | 52.15 ± 0.67 | +4.05 ± 0.58 |
| transformer | 2026H2 | news | 5 | 9.710 ± 0.157 | 51.82 ± 0.49 | +2.35 ± 0.80 |
| transformer | 2026H2 | price | 5 | 9.793 ± 0.220 | 50.45 ± 1.02 | +1.01 ± 0.94 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | +0.98 | +0.57 |
| lstm | 1–9 | 12656 | -1.04 | +0.42 |
| lstm | 10–29 | 13411 | -0.76 | +0.85 |
| lstm | 30–49 | 3644 | -0.91 | +1.21 |
| lstm | 50 (cap) | 3157 | -1.00 | +1.74 |
| transformer | 0 | 1224 | +1.06 | +1.72 |
| transformer | 1–9 | 12656 | -0.49 | -0.54 |
| transformer | 10–29 | 13411 | -0.52 | +1.05 |
| transformer | 30–49 | 3644 | -0.57 | +0.19 |
| transformer | 50 (cap) | 3157 | -0.65 | +1.05 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
