# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.92 | +0.0017 | +1.58 | +1.82 | +1.76 | 1.713 |
| Price-only LGBM (main baseline) | 6.371 | 6.384 | +0.19 | 51.05 | +0.0088 | +1.61 | +1.83 | +1.76 | 1.707 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.30 | 0.6188 |
| Price only (lgbm) | +0.80 | 0.2117 |
| News + price (MarketOracle) (lgbm) | +0.89 | 0.1880 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lgbm | Price only | 6.371 | 6.384 | +0.19 | 51.05 | +0.0088 | +1.61 | +1.83 | +1.76 | 1.707 |
| lgbm | News + price (MarketOracle) | 6.371 | 6.384 | +0.20 | 51.15 | +0.0044 | +1.69 | +1.75 | +1.76 | 1.707 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lgbm | News + price (MarketOracle) | +0.27 | 0.3942 | 0.0746 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lgbm | 2024H1 | +0.02 | +0.24 | +0.25 | 4.540 | 4.540 | 50.98 | 50.74 |
| lgbm | 2024H2 | +0.02 | +0.00 | +0.00 | 5.029 | 5.028 | 50.05 | 50.05 |
| lgbm | 2025H1 | -0.03 | +0.00 | +0.00 | 6.876 | 6.878 | 52.36 | 52.36 |
| lgbm | 2025H2 | -0.00 | +0.00 | +0.00 | 4.068 | 4.068 | 50.63 | 50.63 |
| lgbm | 2026H1 | -0.03 | +0.35 | +0.18 | 9.256 | 9.259 | 52.15 | 51.81 |
| lgbm | 2026H2 | -0.00 | +0.00 | +0.00 | 9.611 | 9.611 | 50.68 | 50.68 |

- **lgbm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 2/6 (p=0.891), Sharpe in 2/6 (p=0.891).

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
| lgbm | 2024H1 | news | 5 | 4.541 ± 0.002 | 51.02 ± 0.20 | +3.14 ± 0.12 |
| lgbm | 2024H1 | price | 5 | 4.540 ± 0.002 | 51.12 ± 0.35 | +3.42 ± 0.42 |
| lgbm | 2024H2 | news | 5 | 5.029 ± 0.002 | 50.05 ± 0.00 | +0.36 ± 0.00 |
| lgbm | 2024H2 | price | 5 | 5.028 ± 0.001 | 50.05 ± 0.00 | +0.36 ± 0.00 |
| lgbm | 2025H1 | news | 5 | 6.876 ± 0.005 | 52.04 ± 0.57 | +0.46 ± 0.19 |
| lgbm | 2025H1 | price | 5 | 6.878 ± 0.003 | 52.12 ± 0.68 | +0.47 ± 0.21 |
| lgbm | 2025H2 | news | 5 | 4.068 ± 0.001 | 50.60 ± 0.05 | +3.31 ± 0.10 |
| lgbm | 2025H2 | price | 5 | 4.068 ± 0.001 | 50.61 ± 0.08 | +3.27 ± 0.02 |
| lgbm | 2026H1 | news | 5 | 9.257 ± 0.004 | 52.17 ± 0.50 | +3.55 ± 0.31 |
| lgbm | 2026H1 | price | 5 | 9.259 ± 0.006 | 52.00 ± 0.58 | +3.34 ± 0.42 |
| lgbm | 2026H2 | news | 5 | 9.611 ± 0.000 | 50.68 ± 0.00 | +0.83 ± 0.00 |
| lgbm | 2026H2 | price | 5 | 9.611 ± 0.001 | 50.68 ± 0.00 | +0.83 ± 0.00 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lgbm | 0 | 1224 | +0.05 | -0.08 |
| lgbm | 1–9 | 12656 | -0.00 | +0.02 |
| lgbm | 10–29 | 13411 | -0.01 | +0.16 |
| lgbm | 30–49 | 3644 | -0.02 | -0.05 |
| lgbm | 50 (cap) | 3157 | -0.01 | +0.32 |

## Figures

![cumulative_return_lgbm](figures/cumulative_return_lgbm.png)
![per_period_gain](figures/per_period_gain.png)
