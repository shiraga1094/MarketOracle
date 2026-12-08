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
| News + price (MarketOracle) (lstm) | +0.46 | 0.3239 |
| Price only (transformer) | -0.01 | 0.5030 |
| News + price (MarketOracle) (transformer) | +0.08 | 0.4686 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.444 | 6.384 | -0.94 | 51.30 | +0.0392 | +1.81 | +1.85 | +1.76 | 1.713 |
| lstm | News + price (MarketOracle) | 6.352 | 6.384 | +0.49 | 52.01 | +0.0616 | +2.66 | +2.17 | +1.76 | 1.706 |
| transformer | Price only | 6.379 | 6.384 | +0.08 | 51.10 | +0.0404 | +1.63 | +1.92 | +1.76 | 1.708 |
| transformer | News + price (MarketOracle) | 6.374 | 6.384 | +0.16 | 52.16 | +0.0645 | +2.69 | +2.23 | +1.76 | 1.708 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +2.45 | 0.0070 | 0.0010 |
| transformer | News + price (MarketOracle) | +0.25 | 0.3998 | 0.0000 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.11 | +0.37 | +0.79 | 4.524 | 4.529 | 51.59 | 51.22 |
| lstm | 2024H2 | -0.81 | +0.87 | +0.62 | 5.049 | 5.091 | 51.04 | 50.17 |
| lstm | 2025H1 | -0.19 | +0.04 | +0.91 | 6.803 | 6.816 | 52.58 | 52.54 |
| lstm | 2025H2 | -0.06 | +0.38 | +0.15 | 4.058 | 4.060 | 51.34 | 50.96 |
| lstm | 2026H1 | -0.19 | +0.38 | +0.18 | 9.169 | 9.187 | 52.63 | 52.25 |
| lstm | 2026H2 | -6.03 | +2.71 | +2.66 | 9.687 | 10.309 | 53.29 | 50.58 |
| transformer | 2024H1 | +0.16 | +0.83 | +1.77 | 4.514 | 4.506 | 52.85 | 52.01 |
| transformer | 2024H2 | -0.71 | +1.09 | +0.57 | 5.061 | 5.097 | 50.89 | 49.79 |
| transformer | 2025H1 | -0.96 | +0.15 | +0.95 | 6.764 | 6.830 | 52.34 | 52.19 |
| transformer | 2025H2 | -0.25 | +1.36 | +1.26 | 4.066 | 4.076 | 51.70 | 50.35 |
| transformer | 2026H1 | -0.08 | +1.42 | +1.05 | 9.173 | 9.180 | 52.61 | 51.19 |
| transformer | 2026H2 | +1.19 | +1.69 | +1.75 | 9.892 | 9.775 | 52.89 | 51.20 |

- **lstm**: news wins MSE in 6/6 periods (sign-test p=0.016), DA in 6/6 (p=0.016), Sharpe in 6/6 (p=0.016).
- **transformer**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 6/6 (p=0.016), Sharpe in 6/6 (p=0.016).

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
| lstm | 2024H1 | news | 5 | 4.533 ± 0.009 | 51.46 ± 0.42 | +3.82 ± 0.35 |
| lstm | 2024H1 | price | 5 | 4.539 ± 0.019 | 51.20 ± 0.25 | +3.25 ± 0.17 |
| lstm | 2024H2 | news | 5 | 5.064 ± 0.018 | 50.92 ± 0.22 | +1.04 ± 0.35 |
| lstm | 2024H2 | price | 5 | 5.107 ± 0.053 | 50.20 ± 0.57 | +0.26 ± 0.33 |
| lstm | 2025H1 | news | 5 | 6.811 ± 0.013 | 52.52 ± 0.58 | +1.84 ± 0.66 |
| lstm | 2025H1 | price | 5 | 6.821 ± 0.033 | 52.34 ± 0.26 | +0.63 ± 0.04 |
| lstm | 2025H2 | news | 5 | 4.069 ± 0.027 | 51.41 ± 0.34 | +3.19 ± 0.56 |
| lstm | 2025H2 | price | 5 | 4.065 ± 0.012 | 51.07 ± 0.56 | +3.33 ± 0.57 |
| lstm | 2026H1 | news | 5 | 9.175 ± 0.017 | 52.66 ± 0.71 | +4.57 ± 1.00 |
| lstm | 2026H1 | price | 5 | 9.189 ± 0.011 | 52.34 ± 0.24 | +4.13 ± 0.17 |
| lstm | 2026H2 | news | 5 | 9.800 ± 0.287 | 53.03 ± 0.65 | +3.48 ± 0.49 |
| lstm | 2026H2 | price | 5 | 10.609 ± 0.771 | 50.92 ± 0.63 | +0.97 ± 0.89 |
| transformer | 2024H1 | news | 5 | 4.529 ± 0.008 | 52.27 ± 0.78 | +4.76 ± 0.45 |
| transformer | 2024H1 | price | 5 | 4.520 ± 0.020 | 52.05 ± 1.25 | +3.89 ± 0.92 |
| transformer | 2024H2 | news | 5 | 5.074 ± 0.026 | 50.64 ± 0.59 | +0.62 ± 0.16 |
| transformer | 2024H2 | price | 5 | 5.109 ± 0.042 | 50.62 ± 0.54 | +0.40 ± 0.25 |
| transformer | 2025H1 | news | 5 | 6.774 ± 0.035 | 52.15 ± 0.36 | +1.42 ± 0.35 |
| transformer | 2025H1 | price | 5 | 6.841 ± 0.028 | 51.88 ± 0.80 | +0.70 ± 0.15 |
| transformer | 2025H2 | news | 5 | 4.078 ± 0.028 | 51.34 ± 0.53 | +3.45 ± 0.60 |
| transformer | 2025H2 | price | 5 | 4.086 ± 0.032 | 51.00 ± 0.50 | +2.40 ± 1.29 |
| transformer | 2026H1 | news | 5 | 9.198 ± 0.044 | 52.63 ± 0.45 | +4.78 ± 0.48 |
| transformer | 2026H1 | price | 5 | 9.197 ± 0.023 | 51.83 ± 0.74 | +3.88 ± 0.67 |
| transformer | 2026H2 | news | 5 | 9.964 ± 0.205 | 53.46 ± 0.91 | +4.01 ± 0.49 |
| transformer | 2026H2 | price | 5 | 9.863 ± 0.291 | 50.90 ± 1.12 | +1.42 ± 0.81 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1223 | +0.52 | -0.41 |
| lstm | 1–9 | 12648 | -1.69 | +0.41 |
| lstm | 10–29 | 13452 | -1.42 | +0.90 |
| lstm | 30–49 | 3625 | -1.00 | +0.55 |
| lstm | 50 (cap) | 3144 | -1.63 | +1.15 |
| transformer | 0 | 1223 | +1.40 | +0.00 |
| transformer | 1–9 | 12648 | -0.15 | +0.70 |
| transformer | 10–29 | 13452 | -0.03 | +1.31 |
| transformer | 30–49 | 3625 | -0.30 | +0.86 |
| transformer | 50 (cap) | 3144 | -0.16 | +1.40 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
