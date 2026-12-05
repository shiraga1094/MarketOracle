# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.90 | +0.0016 | +1.57 | +1.82 | +1.76 | 1.713 |
| Price-only LSTM (main baseline) | 6.399 | 6.384 | -0.24 | 51.15 | +0.0293 | +1.74 | +1.78 | +1.76 | 1.709 |
| Price-only TRANSFORMER (main baseline) | 6.372 | 6.384 | +0.19 | 51.61 | +0.0447 | +1.76 | +1.78 | +1.76 | 1.706 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.31 | 0.6199 |
| Price only (lstm) | -0.42 | 0.6617 |
| News + price (MarketOracle) (lstm) | -0.19 | 0.5759 |
| Price only (transformer) | +0.06 | 0.4774 |
| News + price (MarketOracle) (transformer) | +0.30 | 0.3814 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.399 | 6.384 | -0.24 | 51.15 | +0.0293 | +1.74 | +1.78 | +1.76 | 1.709 |
| lstm | News + price (MarketOracle) | 6.389 | 6.384 | -0.08 | 51.08 | +0.0273 | +1.80 | +1.81 | +1.76 | 1.708 |
| transformer | Price only | 6.372 | 6.384 | +0.19 | 51.61 | +0.0447 | +1.76 | +1.78 | +1.76 | 1.706 |
| transformer | News + price (MarketOracle) | 6.363 | 6.384 | +0.32 | 51.15 | +0.0344 | +1.76 | +1.82 | +1.76 | 1.706 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +1.24 | 0.1071 | 0.6376 |
| transformer | News + price (MarketOracle) | +0.85 | 0.1970 | 0.9657 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.07 | -0.18 | -0.08 | 4.543 | 4.546 | 50.87 | 51.05 |
| lstm | 2024H2 | +0.22 | +0.54 | +0.21 | 5.079 | 5.068 | 50.00 | 49.46 |
| lstm | 2025H1 | +0.03 | -0.30 | +0.34 | 6.813 | 6.811 | 52.01 | 52.30 |
| lstm | 2025H2 | +0.25 | -0.36 | -1.32 | 4.068 | 4.058 | 50.12 | 50.49 |
| lstm | 2026H1 | -0.16 | +0.27 | +0.01 | 9.166 | 9.181 | 52.57 | 52.30 |
| lstm | 2026H2 | -0.92 | -0.50 | -0.01 | 9.884 | 9.976 | 51.03 | 51.53 |
| transformer | 2024H1 | +0.07 | -0.15 | -0.02 | 4.523 | 4.520 | 51.52 | 51.66 |
| transformer | 2024H2 | +0.10 | -1.37 | -0.06 | 5.080 | 5.075 | 49.97 | 51.34 |
| transformer | 2025H1 | -0.15 | +0.39 | +0.32 | 6.799 | 6.809 | 52.34 | 51.95 |
| transformer | 2025H2 | -0.87 | -0.85 | +0.37 | 4.071 | 4.106 | 49.95 | 50.80 |
| transformer | 2026H1 | +0.13 | -0.58 | -0.68 | 9.191 | 9.179 | 52.05 | 52.63 |
| transformer | 2026H2 | -0.29 | +0.02 | -0.37 | 9.687 | 9.715 | 51.28 | 51.25 |

- **lstm**: news wins MSE in 3/6 periods (sign-test p=0.656), DA in 2/6 (p=0.891), Sharpe in 3/6 (p=0.656).
- **transformer**: news wins MSE in 3/6 periods (sign-test p=0.656), DA in 2/6 (p=0.891), Sharpe in 2/6 (p=0.891).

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
| lstm | 2024H1 | news | 5 | 4.547 ± 0.003 | 51.37 ± 0.43 | +3.49 ± 0.41 |
| lstm | 2024H1 | price | 5 | 4.548 ± 0.005 | 51.08 ± 0.11 | +3.17 ± 0.10 |
| lstm | 2024H2 | news | 5 | 5.093 ± 0.035 | 50.30 ± 0.31 | +0.10 ± 0.18 |
| lstm | 2024H2 | price | 5 | 5.074 ± 0.025 | 49.52 ± 0.14 | -0.13 ± 0.21 |
| lstm | 2025H1 | news | 5 | 6.830 ± 0.019 | 52.38 ± 0.60 | +1.41 ± 0.52 |
| lstm | 2025H1 | price | 5 | 6.816 ± 0.028 | 52.30 ± 0.25 | +0.57 ± 0.12 |
| lstm | 2025H2 | news | 5 | 4.073 ± 0.007 | 50.07 ± 0.22 | +1.96 ± 0.45 |
| lstm | 2025H2 | price | 5 | 4.061 ± 0.007 | 50.51 ± 0.34 | +2.94 ± 0.37 |
| lstm | 2026H1 | news | 5 | 9.174 ± 0.027 | 52.59 ± 0.33 | +4.18 ± 0.18 |
| lstm | 2026H1 | price | 5 | 9.185 ± 0.026 | 52.06 ± 0.55 | +3.96 ± 0.25 |
| lstm | 2026H2 | news | 5 | 9.977 ± 0.357 | 50.87 ± 0.56 | +1.46 ± 0.48 |
| lstm | 2026H2 | price | 5 | 10.101 ± 0.473 | 50.66 ± 0.63 | +1.22 ± 0.69 |
| transformer | 2024H1 | news | 5 | 4.533 ± 0.008 | 51.66 ± 0.50 | +3.71 ± 0.40 |
| transformer | 2024H1 | price | 5 | 4.526 ± 0.005 | 52.14 ± 0.69 | +3.79 ± 0.40 |
| transformer | 2024H2 | news | 5 | 5.096 ± 0.021 | 50.08 ± 0.31 | +0.27 ± 0.15 |
| transformer | 2024H2 | price | 5 | 5.091 ± 0.043 | 51.41 ± 0.85 | +0.47 ± 0.24 |
| transformer | 2025H1 | news | 5 | 6.807 ± 0.040 | 51.98 ± 0.82 | +0.70 ± 0.30 |
| transformer | 2025H1 | price | 5 | 6.833 ± 0.038 | 51.67 ± 0.60 | +0.42 ± 0.29 |
| transformer | 2025H2 | news | 5 | 4.076 ± 0.008 | 50.25 ± 0.25 | +2.16 ± 0.57 |
| transformer | 2025H2 | price | 5 | 4.115 ± 0.021 | 50.40 ± 0.70 | +1.48 ± 1.43 |
| transformer | 2026H1 | news | 5 | 9.208 ± 0.025 | 51.97 ± 0.29 | +3.88 ± 0.21 |
| transformer | 2026H1 | price | 5 | 9.194 ± 0.014 | 51.84 ± 0.88 | +4.01 ± 0.48 |
| transformer | 2026H2 | news | 5 | 9.750 ± 0.161 | 51.05 ± 0.71 | +1.38 ± 0.15 |
| transformer | 2026H2 | price | 5 | 9.807 ± 0.224 | 51.14 ± 0.26 | +1.73 ± 0.38 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | +1.15 | +0.74 |
| lstm | 1–9 | 12656 | -0.08 | +0.16 |
| lstm | 10–29 | 13411 | -0.26 | -0.16 |
| lstm | 30–49 | 3644 | -0.57 | -0.63 |
| lstm | 50 (cap) | 3157 | +0.03 | -0.19 |
| transformer | 0 | 1224 | +1.09 | -0.90 |
| transformer | 1–9 | 12656 | +0.05 | -0.85 |
| transformer | 10–29 | 13411 | -0.41 | +0.14 |
| transformer | 30–49 | 3644 | -0.24 | -0.85 |
| transformer | 50 (cap) | 3157 | +0.06 | -0.51 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
