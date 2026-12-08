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
| News + price (MarketOracle) (lstm) | +0.33 | 0.3715 |
| Price only (transformer) | +0.08 | 0.4684 |
| News + price (MarketOracle) (transformer) | +0.36 | 0.3596 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.403 | 6.384 | -0.30 | 51.20 | +0.0279 | +1.76 | +1.80 | +1.76 | 1.710 |
| lstm | News + price (MarketOracle) | 6.361 | 6.384 | +0.35 | 52.32 | +0.0558 | +2.71 | +2.18 | +1.76 | 1.709 |
| transformer | Price only | 6.374 | 6.384 | +0.15 | 51.48 | +0.0386 | +1.50 | +1.83 | +1.76 | 1.705 |
| transformer | News + price (MarketOracle) | 6.352 | 6.384 | +0.49 | 52.46 | +0.0604 | +2.71 | +2.12 | +1.76 | 1.705 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +1.55 | 0.0602 | 0.0000 |
| transformer | News + price (MarketOracle) | +0.95 | 0.1715 | 0.0001 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.65 | +0.46 | +0.98 | 4.516 | 4.546 | 51.52 | 51.05 |
| lstm | 2024H2 | +0.45 | +1.27 | +0.73 | 5.091 | 5.068 | 50.82 | 49.55 |
| lstm | 2025H1 | -0.40 | +0.26 | +1.06 | 6.795 | 6.823 | 52.76 | 52.51 |
| lstm | 2025H2 | +0.01 | +1.74 | +0.13 | 4.058 | 4.058 | 52.26 | 50.52 |
| lstm | 2026H1 | -0.27 | +1.86 | +1.60 | 9.156 | 9.181 | 54.16 | 52.30 |
| lstm | 2026H2 | -2.56 | +1.09 | +0.63 | 9.734 | 9.990 | 52.57 | 51.48 |
| transformer | 2024H1 | -0.15 | -0.26 | +0.04 | 4.508 | 4.515 | 51.66 | 51.92 |
| transformer | 2024H2 | -0.32 | +0.33 | +0.87 | 5.064 | 5.081 | 51.41 | 51.08 |
| transformer | 2025H1 | -0.72 | +2.11 | +1.47 | 6.771 | 6.821 | 53.32 | 51.21 |
| transformer | 2025H2 | -0.37 | +1.15 | +1.61 | 4.078 | 4.093 | 52.00 | 50.85 |
| transformer | 2026H1 | -0.58 | +0.82 | +0.94 | 9.144 | 9.198 | 53.36 | 52.54 |
| transformer | 2026H2 | +0.23 | +2.04 | +1.76 | 9.734 | 9.712 | 53.31 | 51.28 |

- **lstm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 6/6 (p=0.016), Sharpe in 6/6 (p=0.016).
- **transformer**: news wins MSE in 5/6 periods (sign-test p=0.109), DA in 5/6 (p=0.109), Sharpe in 6/6 (p=0.016).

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
| lstm | 2024H1 | news | 5 | 4.522 ± 0.012 | 51.30 ± 0.58 | +3.90 ± 0.25 |
| lstm | 2024H1 | price | 5 | 4.548 ± 0.005 | 51.08 ± 0.11 | +3.17 ± 0.10 |
| lstm | 2024H2 | news | 5 | 5.119 ± 0.062 | 50.82 ± 0.77 | +0.67 ± 0.40 |
| lstm | 2024H2 | price | 5 | 5.074 ± 0.026 | 49.51 ± 0.20 | -0.11 ± 0.22 |
| lstm | 2025H1 | news | 5 | 6.806 ± 0.018 | 52.05 ± 0.86 | +1.57 ± 0.34 |
| lstm | 2025H1 | price | 5 | 6.826 ± 0.018 | 52.37 ± 0.24 | +0.57 ± 0.10 |
| lstm | 2025H2 | news | 5 | 4.079 ± 0.021 | 52.10 ± 0.61 | +3.82 ± 0.40 |
| lstm | 2025H2 | price | 5 | 4.061 ± 0.007 | 50.43 ± 0.35 | +2.83 ± 0.50 |
| lstm | 2026H1 | news | 5 | 9.163 ± 0.028 | 54.30 ± 0.38 | +5.63 ± 0.59 |
| lstm | 2026H1 | price | 5 | 9.185 ± 0.026 | 52.09 ± 0.55 | +3.95 ± 0.28 |
| lstm | 2026H2 | news | 5 | 9.805 ± 0.304 | 52.54 ± 0.64 | +2.52 ± 0.67 |
| lstm | 2026H2 | price | 5 | 10.123 ± 0.498 | 50.54 ± 0.70 | +1.13 ± 0.83 |
| transformer | 2024H1 | news | 5 | 4.518 ± 0.018 | 51.74 ± 0.66 | +3.69 ± 0.34 |
| transformer | 2024H1 | price | 5 | 4.523 ± 0.009 | 52.35 ± 0.73 | +3.85 ± 0.61 |
| transformer | 2024H2 | news | 5 | 5.081 ± 0.031 | 51.27 ± 0.58 | +1.00 ± 0.43 |
| transformer | 2024H2 | price | 5 | 5.092 ± 0.038 | 51.18 ± 1.04 | +0.43 ± 0.38 |
| transformer | 2025H1 | news | 5 | 6.787 ± 0.058 | 52.62 ± 0.95 | +1.53 ± 0.57 |
| transformer | 2025H1 | price | 5 | 6.838 ± 0.041 | 51.21 ± 0.59 | +0.11 ± 0.27 |
| transformer | 2025H2 | news | 5 | 4.091 ± 0.009 | 51.65 ± 0.68 | +2.97 ± 0.93 |
| transformer | 2025H2 | price | 5 | 4.101 ± 0.015 | 50.69 ± 0.31 | +1.43 ± 0.50 |
| transformer | 2026H1 | news | 5 | 9.167 ± 0.034 | 53.42 ± 0.66 | +5.02 ± 0.37 |
| transformer | 2026H1 | price | 5 | 9.218 ± 0.036 | 52.15 ± 0.67 | +4.05 ± 0.58 |
| transformer | 2026H2 | news | 5 | 9.794 ± 0.157 | 52.57 ± 0.65 | +2.97 ± 1.31 |
| transformer | 2026H2 | price | 5 | 9.793 ± 0.220 | 50.45 ± 1.02 | +1.01 ± 0.94 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | +0.56 | -0.16 |
| lstm | 1–9 | 12656 | -0.86 | +1.06 |
| lstm | 10–29 | 13411 | -0.59 | +0.78 |
| lstm | 30–49 | 3644 | -0.49 | +1.48 |
| lstm | 50 (cap) | 3157 | -0.73 | +2.15 |
| transformer | 0 | 1224 | -0.06 | +2.70 |
| transformer | 1–9 | 12656 | -0.10 | +0.12 |
| transformer | 10–29 | 13411 | -0.44 | +1.28 |
| transformer | 30–49 | 3644 | -0.32 | +0.82 |
| transformer | 50 (cap) | 3157 | -0.62 | +1.96 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
