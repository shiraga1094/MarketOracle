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
| News + price (MarketOracle) (lstm) | -0.29 | 0.6158 |
| Sentiment score + price (lstm) | -0.30 | 0.6192 |
| News, not time-organised (lstm) | +0.08 | 0.4699 |
| Price only (transformer) | +0.08 | 0.4684 |
| News + price (MarketOracle) (transformer) | +0.14 | 0.4451 |
| Sentiment score + price (transformer) | -0.21 | 0.5820 |
| News, not time-organised (transformer) | +0.24 | 0.4064 |

## Outcome 1 — does news add information beyond prices? (all test periods pooled)

| backbone | model | MSE×1e4 | zero MSE×1e4 | R²oos % | DA % | IC | Sharpe L/S | Sharpe long | Sharpe B&H | price MAPE % |
|---|---|---|---|---|---|---|---|---|---|---|
| lstm | Price only | 6.403 | 6.384 | -0.30 | 51.20 | +0.0279 | +1.76 | +1.80 | +1.76 | 1.710 |
| lstm | News + price (MarketOracle) | 6.398 | 6.384 | -0.22 | 50.97 | +0.0317 | +1.86 | +1.84 | +1.76 | 1.710 |
| lstm | Sentiment score + price | 6.394 | 6.384 | -0.16 | 51.20 | +0.0295 | +1.84 | +1.85 | +1.76 | 1.710 |
| lstm | News, not time-organised | 6.371 | 6.384 | +0.20 | 51.50 | +0.0389 | +2.17 | +2.03 | +1.76 | 1.706 |
| transformer | Price only | 6.374 | 6.384 | +0.15 | 51.48 | +0.0386 | +1.50 | +1.83 | +1.76 | 1.705 |
| transformer | News + price (MarketOracle) | 6.371 | 6.384 | +0.21 | 51.13 | +0.0453 | +1.73 | +1.91 | +1.76 | 1.707 |
| transformer | Sentiment score + price | 6.389 | 6.384 | -0.08 | 51.03 | +0.0323 | +1.69 | +1.85 | +1.76 | 1.710 |
| transformer | News, not time-organised | 6.367 | 6.384 | +0.26 | 51.12 | +0.0467 | +1.76 | +1.80 | +1.76 | 1.707 |

Diebold–Mariano test on daily cross-sectional MSE (positive = model beats price-only) and McNemar test on direction hits:

| backbone | model vs price-only | DM stat | p (1-sided) | McNemar DA p |
|---|---|---|---|---|
| lstm | News + price (MarketOracle) | +0.99 | 0.1612 | 0.8711 |
| lstm | Sentiment score + price | +1.20 | 0.1159 | 0.5000 |
| lstm | News, not time-organised | +1.83 | 0.0333 | 0.0669 |
| transformer | News + price (MarketOracle) | +0.24 | 0.4038 | 0.9319 |
| transformer | Sentiment score + price | -0.87 | 0.8088 | 0.9735 |
| transformer | News, not time-organised | +0.57 | 0.2846 | 0.9352 |

## Outcome 2 — is the gain consistent across periods?

Per-fold difference news − price-only (seed-ensemble predictions). ΔMSE % < 0 means news is more accurate.

| backbone | fold | ΔMSE % | ΔDA pp | ΔSharpe | news MSE×1e4 | price MSE×1e4 | news DA % | price DA % |
|---|---|---|---|---|---|---|---|---|
| lstm | 2024H1 | -0.07 | -0.18 | -0.07 | 4.542 | 4.546 | 50.87 | 51.05 |
| lstm | 2024H2 | +0.51 | +0.00 | +0.03 | 5.094 | 5.068 | 49.55 | 49.55 |
| lstm | 2025H1 | -0.20 | -0.39 | +0.60 | 6.809 | 6.823 | 52.12 | 52.51 |
| lstm | 2025H2 | +0.50 | -0.35 | -1.61 | 4.078 | 4.058 | 50.17 | 50.52 |
| lstm | 2026H1 | -0.23 | -0.02 | +0.07 | 9.159 | 9.181 | 52.28 | 52.30 |
| lstm | 2026H2 | -0.56 | -0.55 | +0.05 | 9.934 | 9.990 | 50.93 | 51.48 |
| transformer | 2024H1 | +0.22 | -0.72 | -0.22 | 4.525 | 4.515 | 51.20 | 51.92 |
| transformer | 2024H2 | -0.16 | -0.94 | +0.05 | 5.072 | 5.081 | 50.14 | 51.08 |
| transformer | 2025H1 | -0.37 | +1.02 | +0.45 | 6.795 | 6.821 | 52.23 | 51.21 |
| transformer | 2025H2 | -0.00 | -0.76 | +0.41 | 4.093 | 4.093 | 50.09 | 50.85 |
| transformer | 2026H1 | -0.02 | -0.60 | -0.26 | 9.196 | 9.198 | 51.94 | 52.54 |
| transformer | 2026H2 | +0.09 | +0.12 | +0.78 | 9.720 | 9.712 | 51.40 | 51.28 |

- **lstm**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 0/6 (p=1.000), Sharpe in 4/6 (p=0.344).
- **transformer**: news wins MSE in 4/6 periods (sign-test p=0.344), DA in 2/6 (p=0.891), Sharpe in 4/6 (p=0.344).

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
| lstm | 2024H1 | news | 5 | 4.547 ± 0.003 | 51.29 ± 0.33 | +3.42 ± 0.43 |
| lstm | 2024H1 | news_untimed | 5 | 4.543 ± 0.006 | 51.44 ± 0.46 | +3.43 ± 0.27 |
| lstm | 2024H1 | price | 5 | 4.548 ± 0.005 | 51.08 ± 0.11 | +3.17 ± 0.10 |
| lstm | 2024H1 | sentiment | 5 | 4.551 ± 0.004 | 51.38 ± 0.30 | +3.27 ± 0.17 |
| lstm | 2024H2 | news | 5 | 5.112 ± 0.050 | 50.24 ± 0.46 | -0.05 ± 0.06 |
| lstm | 2024H2 | news_untimed | 5 | 5.083 ± 0.045 | 50.28 ± 0.34 | +0.11 ± 0.21 |
| lstm | 2024H2 | price | 5 | 5.074 ± 0.026 | 49.51 ± 0.20 | -0.11 ± 0.22 |
| lstm | 2024H2 | sentiment | 5 | 5.125 ± 0.056 | 50.36 ± 0.72 | +0.08 ± 0.33 |
| lstm | 2025H1 | news | 5 | 6.823 ± 0.018 | 51.86 ± 1.26 | +1.50 ± 0.49 |
| lstm | 2025H1 | news_untimed | 5 | 6.794 ± 0.031 | 52.46 ± 1.17 | +1.48 ± 0.56 |
| lstm | 2025H1 | price | 5 | 6.826 ± 0.018 | 52.37 ± 0.24 | +0.57 ± 0.10 |
| lstm | 2025H1 | sentiment | 5 | 6.826 ± 0.015 | 52.44 ± 0.42 | +1.20 ± 0.27 |
| lstm | 2025H2 | news | 5 | 4.088 ± 0.040 | 50.23 ± 0.44 | +1.71 ± 0.92 |
| lstm | 2025H2 | news_untimed | 5 | 4.081 ± 0.005 | 50.24 ± 0.26 | +1.59 ± 0.45 |
| lstm | 2025H2 | price | 5 | 4.061 ± 0.007 | 50.43 ± 0.35 | +2.83 ± 0.50 |
| lstm | 2025H2 | sentiment | 5 | 4.073 ± 0.011 | 50.47 ± 0.25 | +2.68 ± 0.65 |
| lstm | 2026H1 | news | 5 | 9.168 ± 0.027 | 52.40 ± 0.29 | +4.20 ± 0.33 |
| lstm | 2026H1 | news_untimed | 5 | 9.170 ± 0.019 | 52.09 ± 0.43 | +4.27 ± 0.32 |
| lstm | 2026H1 | price | 5 | 9.185 ± 0.026 | 52.09 ± 0.55 | +3.95 ± 0.28 |
| lstm | 2026H1 | sentiment | 5 | 9.182 ± 0.018 | 52.01 ± 0.49 | +4.10 ± 0.31 |
| lstm | 2026H2 | news | 5 | 10.097 ± 0.446 | 50.68 ± 0.58 | +1.39 ± 0.67 |
| lstm | 2026H2 | news_untimed | 5 | 9.969 ± 0.451 | 51.16 ± 0.51 | +1.69 ± 0.51 |
| lstm | 2026H2 | price | 5 | 10.123 ± 0.498 | 50.54 ± 0.70 | +1.13 ± 0.83 |
| lstm | 2026H2 | sentiment | 5 | 9.961 ± 0.298 | 51.11 ± 0.51 | +1.81 ± 0.35 |
| transformer | 2024H1 | news | 5 | 4.535 ± 0.011 | 51.61 ± 0.78 | +3.52 ± 0.59 |
| transformer | 2024H1 | news_untimed | 5 | 4.536 ± 0.012 | 51.22 ± 0.21 | +3.11 ± 0.30 |
| transformer | 2024H1 | price | 5 | 4.523 ± 0.009 | 52.35 ± 0.73 | +3.85 ± 0.61 |
| transformer | 2024H1 | sentiment | 5 | 4.535 ± 0.010 | 51.82 ± 0.15 | +3.85 ± 0.52 |
| transformer | 2024H2 | news | 5 | 5.086 ± 0.025 | 50.11 ± 0.13 | +0.22 ± 0.16 |
| transformer | 2024H2 | news_untimed | 5 | 5.085 ± 0.030 | 50.05 ± 0.24 | +0.35 ± 0.09 |
| transformer | 2024H2 | price | 5 | 5.092 ± 0.038 | 51.18 ± 1.04 | +0.43 ± 0.38 |
| transformer | 2024H2 | sentiment | 5 | 5.147 ± 0.047 | 49.57 ± 0.40 | -0.28 ± 0.21 |
| transformer | 2025H1 | news | 5 | 6.808 ± 0.026 | 52.24 ± 0.58 | +0.70 ± 0.27 |
| transformer | 2025H1 | news_untimed | 5 | 6.791 ± 0.035 | 52.58 ± 0.73 | +0.82 ± 0.43 |
| transformer | 2025H1 | price | 5 | 6.838 ± 0.041 | 51.21 ± 0.59 | +0.11 ± 0.27 |
| transformer | 2025H1 | sentiment | 5 | 6.844 ± 0.019 | 52.40 ± 0.43 | +0.83 ± 0.31 |
| transformer | 2025H2 | news | 5 | 4.103 ± 0.024 | 50.09 ± 0.61 | +1.73 ± 0.65 |
| transformer | 2025H2 | news_untimed | 5 | 4.094 ± 0.026 | 50.00 ± 0.43 | +1.83 ± 0.68 |
| transformer | 2025H2 | price | 5 | 4.101 ± 0.015 | 50.69 ± 0.31 | +1.43 ± 0.50 |
| transformer | 2025H2 | sentiment | 5 | 4.097 ± 0.022 | 49.69 ± 0.19 | +1.67 ± 0.23 |
| transformer | 2026H1 | news | 5 | 9.222 ± 0.044 | 51.83 ± 0.22 | +3.76 ± 0.18 |
| transformer | 2026H1 | news_untimed | 5 | 9.208 ± 0.035 | 51.92 ± 0.55 | +3.80 ± 0.35 |
| transformer | 2026H1 | price | 5 | 9.218 ± 0.036 | 52.15 ± 0.67 | +4.05 ± 0.58 |
| transformer | 2026H1 | sentiment | 5 | 9.216 ± 0.050 | 51.96 ± 1.05 | +3.84 ± 0.66 |
| transformer | 2026H2 | news | 5 | 9.753 ± 0.051 | 50.87 ± 0.53 | +1.93 ± 0.67 |
| transformer | 2026H2 | news_untimed | 5 | 9.803 ± 0.175 | 50.88 ± 0.26 | +1.80 ± 0.36 |
| transformer | 2026H2 | price | 5 | 9.793 ± 0.220 | 50.45 ± 1.02 | +1.01 ± 0.94 |
| transformer | 2026H2 | sentiment | 5 | 9.783 ± 0.227 | 51.14 ± 0.26 | +1.83 ± 0.34 |

## Where does news help? (by number of headlines in the past week)

| backbone | headlines | samples | ΔMSE % | ΔDA pp |
|---|---|---|---|---|
| lstm | 0 | 1224 | +1.51 | +0.25 |
| lstm | 1–9 | 12656 | +0.02 | -0.35 |
| lstm | 10–29 | 13411 | -0.22 | -0.20 |
| lstm | 30–49 | 3644 | -0.45 | -0.03 |
| lstm | 50 (cap) | 3157 | +0.09 | -0.16 |
| transformer | 0 | 1224 | +1.27 | +1.06 |
| transformer | 1–9 | 12656 | +0.15 | -1.08 |
| transformer | 10–29 | 13411 | -0.27 | +0.33 |
| transformer | 30–49 | 3644 | -0.17 | -1.21 |
| transformer | 50 (cap) | 3157 | -0.06 | +0.44 |

## Figures

![cumulative_return_lstm](figures/cumulative_return_lstm.png)
![cumulative_return_transformer](figures/cumulative_return_transformer.png)
![per_period_gain](figures/per_period_gain.png)
