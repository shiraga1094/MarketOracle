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
| News + price (MarketOracle) (lstm) | -0.24 | 0.5952 |
| Price only (transformer) | +0.12 | 0.4523 |
| News + price (MarketOracle) (transformer) | -0.08 | 0.5324 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.414 | 6.384 | -0.48 | 50.99 | +0.0324 | +1.68 | +1.80 | +1.76 | 1.711 |
| lstm | News + price (MarketOracle) | 6.405 | 6.384 | -0.33 | 52.53 | +0.0481 | +2.83 | +1.78 | +1.76 | 1.715 |
| transformer | Price only | 6.371 | 6.384 | +0.20 | 51.07 | +0.0406 | +1.50 | +1.64 | +1.76 | 1.706 |
| transformer | News + price (MarketOracle) | 6.387 | 6.384 | -0.06 | 52.59 | +0.0567 | +2.72 | +1.83 | +1.76 | 1.710 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +0.88 | 0.1895 | 0.0000 |
| transformer | News + price (MarketOracle) | -0.30 | 0.6171 | 0.0000 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | +0.17 | -0.85 | -0.26 | 4.540 | 4.533 | 50.18 | 51.03 |
| lstm | 2024H2 | -0.09 | +2.33 | +1.50 | 5.064 | 5.068 | 52.07 | 49.74 |
| lstm | 2025H1 | -0.28 | +0.89 | +0.47 | 6.784 | 6.803 | 53.38 | 52.49 |
| lstm | 2025H2 | -0.54 | +0.90 | +0.64 | 4.042 | 4.064 | 51.25 | 50.35 |
| lstm | 2026H1 | -1.24 | +4.04 | +3.15 | 9.059 | 9.173 | 55.92 | 51.88 |
| lstm | 2026H2 | +1.31 | +2.01 | +1.67 | 10.263 | 10.131 | 52.40 | 50.38 |
| transformer | 2024H1 | +0.20 | -1.13 | -0.30 | 4.520 | 4.511 | 50.50 | 51.63 |
| transformer | 2024H2 | -0.07 | +2.69 | +1.79 | 5.085 | 5.088 | 52.53 | 49.84 |
| transformer | 2025H1 | -0.85 | +1.92 | +0.70 | 6.768 | 6.826 | 53.82 | 51.90 |
| transformer | 2025H2 | -0.92 | +0.59 | +1.88 | 4.053 | 4.091 | 50.92 | 50.33 |
| transformer | 2026H1 | -1.21 | +3.51 | +2.38 | 9.079 | 9.190 | 55.28 | 51.77 |
| transformer | 2026H2 | +4.25 | +1.46 | +1.01 | 10.098 | 9.687 | 52.54 | 51.08 |

- **lstm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 5/6 (p=0.109), Sharpe in 5/6 (p=0.109).
- **transformer**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 5/6 (p=0.109), Sharpe in 5/6 (p=0.109).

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
| lstm | 2024H1 | news | 20 | 4.548 ± 0.011 | 50.31 ± 0.33 | +3.03 ± 0.33 |
| lstm | 2024H1 | price | 20 | 4.540 ± 0.016 | 51.14 ± 0.44 | +3.16 ± 0.26 |
| lstm | 2024H2 | news | 20 | 5.098 ± 0.050 | 51.52 ± 0.55 | +1.15 ± 0.38 |
| lstm | 2024H2 | price | 20 | 5.076 ± 0.026 | 49.74 ± 0.34 | +0.01 ± 0.23 |
| lstm | 2025H1 | news | 20 | 6.799 ± 0.046 | 53.10 ± 0.59 | +1.48 ± 0.90 |
| lstm | 2025H1 | price | 20 | 6.813 ± 0.029 | 52.27 ± 0.35 | +0.57 ± 0.16 |
| lstm | 2025H2 | news | 20 | 4.058 ± 0.021 | 51.15 ± 0.49 | +3.59 ± 0.37 |
| lstm | 2025H2 | price | 20 | 4.070 ± 0.021 | 50.41 ± 0.40 | +2.73 ± 0.58 |
| lstm | 2026H1 | news | 20 | 9.088 ± 0.046 | 55.07 ± 0.81 | +6.58 ± 1.06 |
| lstm | 2026H1 | price | 20 | 9.180 ± 0.018 | 52.06 ± 0.50 | +4.01 ± 0.50 |
| lstm | 2026H2 | news | 20 | 10.474 ± 0.468 | 52.37 ± 0.92 | +3.23 ± 1.28 |
| lstm | 2026H2 | price | 20 | 10.270 ± 0.469 | 50.65 ± 0.53 | +1.20 ± 0.68 |
| transformer | 2024H1 | news | 20 | 4.532 ± 0.013 | 50.68 ± 0.64 | +3.49 ± 0.64 |
| transformer | 2024H1 | price | 20 | 4.521 ± 0.010 | 51.90 ± 0.60 | +3.63 ± 0.50 |
| transformer | 2024H2 | news | 20 | 5.129 ± 0.078 | 51.65 ± 0.72 | +1.17 ± 0.31 |
| transformer | 2024H2 | price | 20 | 5.104 ± 0.043 | 50.49 ± 1.02 | +0.28 ± 0.35 |
| transformer | 2025H1 | news | 20 | 6.818 ± 0.070 | 53.01 ± 0.61 | +1.25 ± 0.57 |
| transformer | 2025H1 | price | 20 | 6.841 ± 0.037 | 51.59 ± 0.70 | +0.35 ± 0.44 |
| transformer | 2025H2 | news | 20 | 4.065 ± 0.022 | 51.07 ± 0.46 | +3.32 ± 0.62 |
| transformer | 2025H2 | price | 20 | 4.106 ± 0.030 | 50.41 ± 0.41 | +1.79 ± 0.88 |
| transformer | 2026H1 | news | 20 | 9.132 ± 0.082 | 54.29 ± 0.98 | +5.74 ± 0.87 |
| transformer | 2026H1 | price | 20 | 9.213 ± 0.032 | 51.79 ± 0.57 | +3.77 ± 0.57 |
| transformer | 2026H2 | news | 20 | 10.271 ± 0.569 | 52.49 ± 0.86 | +2.98 ± 1.31 |
| transformer | 2026H2 | price | 20 | 9.759 ± 0.156 | 50.61 ± 0.85 | +1.35 ± 0.86 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1223 | -0.40 | +1.31 |
| lstm | 1–9 | 12648 | +0.19 | +0.83 |
| lstm | 10–29 | 13452 | -0.52 | +1.57 |
| lstm | 30–49 | 3625 | -0.16 | +2.48 |
| lstm | 50 (cap) | 3144 | +0.16 | +2.16 |
| transformer | 0 | 1223 | -0.45 | -0.08 |
| transformer | 1–9 | 12648 | +0.68 | +0.95 |
| transformer | 10–29 | 13452 | +0.19 | +1.88 |
| transformer | 30–49 | 3625 | -0.57 | +2.43 |
| transformer | 50 (cap) | 3144 | +0.50 | +0.73 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
