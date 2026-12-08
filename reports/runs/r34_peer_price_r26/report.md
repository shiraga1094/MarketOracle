# MarketOracle — results

Test period 2024-01-02 … 2026-11-05, 34092 stock-days, walk-forward folds 2024H1, 2024H2, 2025H1, 2025H2, 2026H1, 2026H2. Seeds per model: 5 (predictions averaged). Return MSE in units of 1e-4 (log-return²). Sharpe is annualised, equal-weight, 0 bps cost.

## Baselines

The main baseline is the price-only network (same architecture, no news). Naive random walk, historical mean and Ridge regression are reference floors. DA/Sharpe of the naive forecast are undefined (it never predicts a direction).

| model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|
| Naive random walk (r̂=0) | 6.384 | 6.384 | +0.00 | nan | +nan | +nan | +nan | +1.76 | 1.699 |
| Historical mean return | 6.374 | 6.384 | +0.15 | 51.17 | +nan | +1.76 | +1.76 | +1.76 | 1.706 |
| Ridge regression (linear AR) | 6.389 | 6.384 | -0.08 | 50.92 | +0.0017 | +1.58 | +1.82 | +1.76 | 1.713 |
| Price-only LSTM (main baseline) | 6.444 | 6.384 | -0.94 | 51.30 | +0.0392 | +1.81 | +1.85 | +1.76 | 1.713 |
| Price-only TRANSFORMER (main baseline) | 6.379 | 6.384 | +0.08 | 51.10 | +0.0404 | +1.63 | +1.92 | +1.76 | 1.708 |

Does any model beat the random walk on MSE? (Diebold–Mariano, positive = beats naive)

| model | DM stat | p (1-sided) |
|---|---|---|
| Ridge regression (linear AR) | -0.30 | 0.6188 |
| Price only (lstm) | -0.79 | 0.7850 |
| News + price (MarketOracle) (lstm) | -0.14 | 0.5544 |
| Price only (transformer) | -0.01 | 0.5030 |
| News + price (MarketOracle) (transformer) | -0.55 | 0.7103 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.444 | 6.384 | -0.94 | 51.30 | +0.0392 | +1.81 | +1.85 | +1.76 | 1.713 |
| lstm | News + price (MarketOracle) | 6.382 | 6.384 | +0.02 | 52.24 | +0.0542 | +2.65 | +2.17 | +1.76 | 1.710 |
| transformer | Price only | 6.379 | 6.384 | +0.08 | 51.10 | +0.0404 | +1.63 | +1.92 | +1.76 | 1.708 |
| transformer | News + price (MarketOracle) | 6.412 | 6.384 | -0.45 | 52.50 | +0.0607 | +2.74 | +2.14 | +1.76 | 1.711 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +1.51 | 0.0650 | 0.0000 |
| transformer | News + price (MarketOracle) | -1.22 | 0.8893 | 0.0000 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.41 | -0.15 | +0.69 | 4.511 | 4.529 | 51.07 | 51.22 |
| lstm | 2024H2 | -0.12 | +0.75 | +0.43 | 5.085 | 5.091 | 50.92 | 50.17 |
| lstm | 2025H1 | +0.09 | +0.41 | +1.08 | 6.822 | 6.816 | 52.95 | 52.54 |
| lstm | 2025H2 | +1.16 | +0.42 | -1.02 | 4.108 | 4.060 | 51.37 | 50.96 |
| lstm | 2026H1 | -0.30 | +1.88 | +1.17 | 9.159 | 9.187 | 54.13 | 52.25 |
| lstm | 2026H2 | -4.84 | +2.85 | +2.15 | 9.810 | 10.309 | 53.44 | 50.58 |
| transformer | 2024H1 | -0.25 | -0.61 | -0.06 | 4.495 | 4.506 | 51.40 | 52.01 |
| transformer | 2024H2 | -0.51 | +1.65 | +1.00 | 5.071 | 5.097 | 51.44 | 49.79 |
| transformer | 2025H1 | -0.97 | +1.29 | +1.43 | 6.763 | 6.830 | 53.49 | 52.19 |
| transformer | 2025H2 | -0.33 | +1.96 | +2.06 | 4.063 | 4.076 | 52.31 | 50.35 |
| transformer | 2026H1 | -0.36 | +2.41 | +1.64 | 9.147 | 9.180 | 53.60 | 51.19 |
| transformer | 2026H2 | +4.89 | +1.76 | +0.30 | 10.253 | 9.775 | 52.97 | 51.20 |

- **lstm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 5/6 (p=0.109), Sharpe in 5/6 (p=0.109).
- **transformer**: news wins MSE in 5/6 periods (sign-test p=0.109), DA in 5/6 (p=0.109), Sharpe in 5/6 (p=0.109).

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
| lstm | 2024H1 | news | 5 | 4.518 ± 0.006 | 51.74 ± 0.46 | +4.09 ± 0.35 |
| lstm | 2024H1 | price | 5 | 4.539 ± 0.019 | 51.20 ± 0.25 | +3.25 ± 0.17 |
| lstm | 2024H2 | news | 5 | 5.111 ± 0.057 | 50.98 ± 0.48 | +0.85 ± 0.44 |
| lstm | 2024H2 | price | 5 | 5.107 ± 0.053 | 50.20 ± 0.57 | +0.26 ± 0.33 |
| lstm | 2025H1 | news | 5 | 6.830 ± 0.009 | 51.98 ± 1.11 | +1.30 ± 0.28 |
| lstm | 2025H1 | price | 5 | 6.821 ± 0.033 | 52.34 ± 0.26 | +0.63 ± 0.04 |
| lstm | 2025H2 | news | 5 | 4.134 ± 0.065 | 51.74 ± 0.37 | +2.44 ± 0.68 |
| lstm | 2025H2 | price | 5 | 4.065 ± 0.012 | 51.07 ± 0.56 | +3.33 ± 0.57 |
| lstm | 2026H1 | news | 5 | 9.164 ± 0.024 | 53.86 ± 0.46 | +5.27 ± 0.48 |
| lstm | 2026H1 | price | 5 | 9.189 ± 0.011 | 52.34 ± 0.24 | +4.13 ± 0.17 |
| lstm | 2026H2 | news | 5 | 9.927 ± 0.312 | 52.70 ± 0.80 | +2.91 ± 0.60 |
| lstm | 2026H2 | price | 5 | 10.609 ± 0.771 | 50.92 ± 0.63 | +0.97 ± 0.89 |
| transformer | 2024H1 | news | 5 | 4.505 ± 0.015 | 51.78 ± 0.32 | +4.23 ± 0.31 |
| transformer | 2024H1 | price | 5 | 4.520 ± 0.020 | 52.05 ± 1.25 | +3.89 ± 0.92 |
| transformer | 2024H2 | news | 5 | 5.106 ± 0.069 | 51.66 ± 0.85 | +1.17 ± 0.38 |
| transformer | 2024H2 | price | 5 | 5.109 ± 0.042 | 50.62 ± 0.54 | +0.40 ± 0.25 |
| transformer | 2025H1 | news | 5 | 6.779 ± 0.047 | 52.07 ± 1.55 | +1.55 ± 0.76 |
| transformer | 2025H1 | price | 5 | 6.841 ± 0.028 | 51.88 ± 0.80 | +0.70 ± 0.15 |
| transformer | 2025H2 | news | 5 | 4.074 ± 0.016 | 51.45 ± 0.91 | +2.74 ± 1.76 |
| transformer | 2025H2 | price | 5 | 4.086 ± 0.032 | 51.00 ± 0.50 | +2.40 ± 1.29 |
| transformer | 2026H1 | news | 5 | 9.187 ± 0.017 | 53.29 ± 0.49 | +4.96 ± 0.45 |
| transformer | 2026H1 | price | 5 | 9.197 ± 0.023 | 51.83 ± 0.74 | +3.88 ± 0.67 |
| transformer | 2026H2 | news | 5 | 10.398 ± 0.438 | 53.20 ± 0.81 | +2.92 ± 1.01 |
| transformer | 2026H2 | price | 5 | 9.863 ± 0.291 | 50.90 ± 1.12 | +1.42 ± 0.81 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 303 | -0.49 | -0.66 |
| lstm | 1–9 | 2952 | +0.18 | +2.17 |
| lstm | 10–29 | 3584 | -1.73 | +2.18 |
| lstm | 30–49 | 17340 | -0.83 | +0.42 |
| lstm | 50 (cap) | 9913 | -1.09 | +0.88 |
| transformer | 0 | 303 | +3.05 | -0.66 |
| transformer | 1–9 | 2952 | -0.68 | +3.32 |
| transformer | 10–29 | 3584 | -0.02 | +3.52 |
| transformer | 30–49 | 17340 | +0.76 | +0.76 |
| transformer | 50 (cap) | 9913 | +0.46 | +0.96 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
