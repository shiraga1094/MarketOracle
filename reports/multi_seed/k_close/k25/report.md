# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 20 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.92 | +0.0017 | +1.58 | +1.82 | +1.76 | 1.713 |
| Price-only LSTM (main baseline) | 6.414 | 6.384 | -0.48 | 50.99 | +0.0324 | +1.68 | +1.80 | +1.76 | 1.711 |
| Price-only TRANSFORMER (main baseline) | 6.371 | 6.384 | +0.20 | 51.07 | +0.0406 | +1.50 | +1.64 | +1.76 | 1.706 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.30 | 0.6188 |
| Price only (lstm) | -0.56 | 0.7114 |
| News + price (MarketOracle) (lstm) | -0.19 | 0.5747 |
| Price only (transformer) | +0.12 | 0.4523 |
| News + price (MarketOracle) (transformer) | -0.37 | 0.6443 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.414 | 6.384 | -0.48 | 50.99 | +0.0324 | +1.68 | +1.80 | +1.76 | 1.711 |
| lstm | News + price (MarketOracle) | 6.385 | 6.384 | -0.02 | 51.42 | +0.0256 | +2.00 | +1.78 | +1.76 | 1.710 |
| transformer | Price only | 6.371 | 6.384 | +0.20 | 51.07 | +0.0406 | +1.50 | +1.64 | +1.76 | 1.706 |
| transformer | News + price (MarketOracle) | 6.403 | 6.384 | -0.30 | 51.38 | +0.0407 | +1.89 | +1.85 | +1.76 | 1.711 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +1.22 | 0.1103 | 0.0173 |
| transformer | News + price (MarketOracle) | -0.95 | 0.8278 | 0.0630 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.12 | -0.37 | +0.06 | 4.527 | 4.533 | 50.67 | 51.03 |
| lstm | 2024H2 | -0.37 | +0.17 | +0.34 | 5.049 | 5.068 | 49.91 | 49.74 |
| lstm | 2025H1 | +0.20 | +1.63 | +0.70 | 6.816 | 6.803 | 54.12 | 52.49 |
| lstm | 2025H2 | +0.24 | -0.68 | -1.41 | 4.073 | 4.064 | 49.67 | 50.35 |
| lstm | 2026H1 | -0.15 | +1.37 | +0.86 | 9.159 | 9.173 | 53.25 | 51.88 |
| lstm | 2026H2 | -2.11 | +0.57 | +0.42 | 9.917 | 10.131 | 50.96 | 50.38 |
| transformer | 2024H1 | -0.12 | +0.31 | +0.79 | 4.505 | 4.511 | 51.94 | 51.63 |
| transformer | 2024H2 | -0.90 | +0.30 | +0.40 | 5.042 | 5.088 | 50.14 | 49.84 |
| transformer | 2025H1 | -0.60 | +1.57 | +0.62 | 6.785 | 6.826 | 53.47 | 51.90 |
| transformer | 2025H2 | +0.19 | -0.31 | +0.37 | 4.099 | 4.091 | 50.02 | 50.33 |
| transformer | 2026H1 | +0.11 | -0.09 | -0.14 | 9.200 | 9.190 | 51.68 | 51.77 |
| transformer | 2026H2 | +3.78 | +0.05 | +0.13 | 10.052 | 9.687 | 51.13 | 51.08 |

- **lstm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 4/6 (p=0.344), Sharpe in 5/6 (p=0.109).
- **transformer**: news wins MSE in 3/6 periods (sign-test p=0.656), DA in 4/6 (p=0.344), Sharpe in 5/6 (p=0.109).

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
| lstm | 2024H1 | news | 5 | 4.533 ± 0.007 | 50.88 ± 0.52 | +3.33 ± 0.43 |
| lstm | 2024H1 | price | 20 | 4.540 ± 0.016 | 51.14 ± 0.44 | +3.16 ± 0.26 |
| lstm | 2024H2 | news | 5 | 5.060 ± 0.028 | 50.62 ± 0.66 | +0.50 ± 0.18 |
| lstm | 2024H2 | price | 20 | 5.076 ± 0.026 | 49.74 ± 0.34 | +0.01 ± 0.23 |
| lstm | 2025H1 | news | 5 | 6.821 ± 0.015 | 53.63 ± 0.85 | +1.35 ± 0.47 |
| lstm | 2025H1 | price | 20 | 6.813 ± 0.029 | 52.27 ± 0.35 | +0.57 ± 0.16 |
| lstm | 2025H2 | news | 5 | 4.094 ± 0.037 | 50.35 ± 0.27 | +2.20 ± 0.21 |
| lstm | 2025H2 | price | 20 | 4.070 ± 0.021 | 50.41 ± 0.40 | +2.73 ± 0.58 |
| lstm | 2026H1 | news | 5 | 9.168 ± 0.035 | 52.91 ± 0.47 | +4.50 ± 0.29 |
| lstm | 2026H1 | price | 20 | 9.180 ± 0.018 | 52.06 ± 0.50 | +4.01 ± 0.50 |
| lstm | 2026H2 | news | 5 | 10.069 ± 0.442 | 51.33 ± 0.55 | +1.68 ± 0.20 |
| lstm | 2026H2 | price | 20 | 10.270 ± 0.469 | 50.65 ± 0.53 | +1.20 ± 0.68 |
| transformer | 2024H1 | news | 5 | 4.517 ± 0.017 | 52.01 ± 0.96 | +4.18 ± 0.85 |
| transformer | 2024H1 | price | 20 | 4.521 ± 0.010 | 51.90 ± 0.60 | +3.63 ± 0.50 |
| transformer | 2024H2 | news | 5 | 5.058 ± 0.032 | 50.09 ± 0.43 | +0.47 ± 0.26 |
| transformer | 2024H2 | price | 20 | 5.104 ± 0.043 | 50.49 ± 1.02 | +0.28 ± 0.35 |
| transformer | 2025H1 | news | 5 | 6.799 ± 0.030 | 53.34 ± 0.26 | +1.02 ± 0.14 |
| transformer | 2025H1 | price | 20 | 6.841 ± 0.037 | 51.59 ± 0.70 | +0.35 ± 0.44 |
| transformer | 2025H2 | news | 5 | 4.119 ± 0.049 | 50.01 ± 0.47 | +1.97 ± 0.96 |
| transformer | 2025H2 | price | 20 | 4.106 ± 0.030 | 50.41 ± 0.41 | +1.79 ± 0.88 |
| transformer | 2026H1 | news | 5 | 9.217 ± 0.031 | 51.76 ± 0.39 | +3.92 ± 0.09 |
| transformer | 2026H1 | price | 20 | 9.213 ± 0.032 | 51.79 ± 0.57 | +3.77 ± 0.57 |
| transformer | 2026H2 | news | 5 | 10.170 ± 0.296 | 51.12 ± 0.53 | +1.75 ± 0.80 |
| transformer | 2026H2 | price | 20 | 9.759 ± 0.156 | 50.61 ± 0.85 | +1.35 ± 0.86 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1223 | +0.03 | +0.33 |
| lstm | 1–9 | 12648 | -0.44 | +0.18 |
| lstm | 10–29 | 13452 | -0.54 | +0.43 |
| lstm | 30–49 | 3625 | +0.03 | +0.36 |
| lstm | 50 (cap) | 3144 | -0.78 | +1.24 |
| transformer | 0 | 1223 | -0.08 | +0.82 |
| transformer | 1–9 | 12648 | +0.58 | +0.10 |
| transformer | 10–29 | 13452 | +0.43 | +0.57 |
| transformer | 30–49 | 3625 | -0.09 | +0.06 |
| transformer | 50 (cap) | 3144 | +1.19 | -0.13 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
