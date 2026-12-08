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
| News + price (MarketOracle) (lstm) | +0.04 | 0.4842 |
| Price only (transformer) | +0.12 | 0.4523 |
| News + price (MarketOracle) (transformer) | +0.13 | 0.4487 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.414 | 6.384 | -0.48 | 50.99 | +0.0324 | +1.68 | +1.80 | +1.76 | 1.711 |
| lstm | News + price (MarketOracle) | 6.376 | 6.384 | +0.12 | 51.40 | +0.0322 | +1.93 | +1.86 | +1.76 | 1.708 |
| transformer | Price only | 6.371 | 6.384 | +0.20 | 51.07 | +0.0406 | +1.50 | +1.64 | +1.76 | 1.706 |
| transformer | News + price (MarketOracle) | 6.371 | 6.384 | +0.20 | 51.20 | +0.0430 | +1.73 | +1.80 | +1.76 | 1.708 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +1.33 | 0.0926 | 0.0199 |
| transformer | News + price (MarketOracle) | +0.10 | 0.4584 | 0.2488 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.18 | +0.46 | +0.54 | 4.541 | 4.533 | 51.50 | 51.03 |
| lstm | 2024H2 | +0.42 | +0.49 | -0.05 | 5.089 | 5.068 | 50.23 | 49.74 |
| lstm | 2025H1 | +0.16 | +0.02 | +0.43 | 6.814 | 6.803 | 52.51 | 52.49 |
| lstm | 2025H2 | +0.38 | +0.10 | -0.79 | 4.079 | 4.064 | 50.45 | 50.35 |
| lstm | 2026H1 | +0.09 | +0.51 | +0.44 | 9.181 | 9.173 | 52.39 | 51.88 |
| lstm | 2026H2 | -3.95 | +1.07 | +0.27 | 9.731 | 10.131 | 51.45 | 50.38 |
| transformer | 2024H1 | +0.36 | -0.30 | +0.18 | 4.527 | 4.511 | 51.33 | 51.63 |
| transformer | 2024H2 | +0.12 | +0.19 | +0.24 | 5.094 | 5.088 | 50.03 | 49.84 |
| transformer | 2025H1 | -0.67 | +0.22 | +0.13 | 6.780 | 6.826 | 52.12 | 51.90 |
| transformer | 2025H2 | -0.02 | -0.09 | +0.75 | 4.090 | 4.091 | 50.24 | 50.33 |
| transformer | 2026H1 | -0.29 | +0.75 | +0.13 | 9.164 | 9.190 | 52.52 | 51.77 |
| transformer | 2026H2 | +0.74 | -0.05 | +0.01 | 9.758 | 9.687 | 51.03 | 51.08 |

- **lstm**: news wins MSE in 1/6 periods (sign-test p=0.984), DA in 6/6 (p=0.016), Sharpe in 4/6 (p=0.344).
- **transformer**: news wins MSE in 3/6 periods (sign-test p=0.656), DA in 3/6 (p=0.656), Sharpe in 6/6 (p=0.016).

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
| lstm | 2024H1 | news | 5 | 4.548 ± 0.003 | 51.27 ± 0.37 | +3.50 ± 0.51 |
| lstm | 2024H1 | price | 20 | 4.540 ± 0.016 | 51.14 ± 0.44 | +3.16 ± 0.26 |
| lstm | 2024H2 | news | 5 | 5.109 ± 0.047 | 50.24 ± 0.36 | +0.04 ± 0.34 |
| lstm | 2024H2 | price | 20 | 5.076 ± 0.026 | 49.74 ± 0.34 | +0.01 ± 0.23 |
| lstm | 2025H1 | news | 5 | 6.823 ± 0.016 | 52.48 ± 0.73 | +1.21 ± 0.66 |
| lstm | 2025H1 | price | 20 | 6.813 ± 0.029 | 52.27 ± 0.35 | +0.57 ± 0.16 |
| lstm | 2025H2 | news | 5 | 4.093 ± 0.042 | 50.43 ± 0.64 | +1.93 ± 0.76 |
| lstm | 2025H2 | price | 20 | 4.070 ± 0.021 | 50.41 ± 0.40 | +2.73 ± 0.58 |
| lstm | 2026H1 | news | 5 | 9.186 ± 0.023 | 52.28 ± 0.33 | +4.30 ± 0.31 |
| lstm | 2026H1 | price | 20 | 9.180 ± 0.018 | 52.06 ± 0.50 | +4.01 ± 0.50 |
| lstm | 2026H2 | news | 5 | 9.811 ± 0.248 | 51.28 ± 0.68 | +1.80 ± 0.82 |
| lstm | 2026H2 | price | 20 | 10.270 ± 0.469 | 50.65 ± 0.53 | +1.20 ± 0.68 |
| transformer | 2024H1 | news | 5 | 4.538 ± 0.006 | 51.35 ± 0.29 | +3.60 ± 0.35 |
| transformer | 2024H1 | price | 20 | 4.521 ± 0.010 | 51.90 ± 0.60 | +3.63 ± 0.50 |
| transformer | 2024H2 | news | 5 | 5.110 ± 0.040 | 50.26 ± 0.76 | +0.26 ± 0.27 |
| transformer | 2024H2 | price | 20 | 5.104 ± 0.043 | 50.49 ± 1.02 | +0.28 ± 0.35 |
| transformer | 2025H1 | news | 5 | 6.793 ± 0.051 | 52.18 ± 0.22 | +0.72 ± 0.40 |
| transformer | 2025H1 | price | 20 | 6.841 ± 0.037 | 51.59 ± 0.70 | +0.35 ± 0.44 |
| transformer | 2025H2 | news | 5 | 4.099 ± 0.020 | 50.21 ± 0.40 | +2.16 ± 0.59 |
| transformer | 2025H2 | price | 20 | 4.106 ± 0.030 | 50.41 ± 0.41 | +1.79 ± 0.88 |
| transformer | 2026H1 | news | 5 | 9.187 ± 0.021 | 52.03 ± 0.33 | +3.95 ± 0.35 |
| transformer | 2026H1 | price | 20 | 9.213 ± 0.032 | 51.79 ± 0.57 | +3.77 ± 0.57 |
| transformer | 2026H2 | news | 5 | 9.798 ± 0.144 | 51.06 ± 0.29 | +1.59 ± 0.56 |
| transformer | 2026H2 | price | 20 | 9.759 ± 0.156 | 50.61 ± 0.85 | +1.35 ± 0.86 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1223 | +0.82 | +0.98 |
| lstm | 1–9 | 12648 | -0.81 | +0.43 |
| lstm | 10–29 | 13452 | -0.52 | +0.39 |
| lstm | 30–49 | 3625 | -0.03 | +0.28 |
| lstm | 50 (cap) | 3144 | -1.14 | +0.10 |
| transformer | 0 | 1223 | +1.26 | +0.49 |
| transformer | 1–9 | 12648 | +0.25 | -0.33 |
| transformer | 10–29 | 13452 | -0.18 | +0.65 |
| transformer | 30–49 | 3625 | -0.18 | +0.30 |
| transformer | 50 (cap) | 3144 | -0.07 | -0.70 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
