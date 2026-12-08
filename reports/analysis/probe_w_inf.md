# Headline-representation probe (train / validation only)

R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.

## target: excess

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.661 | -0.027 | -0.332 | -0.017 |
| 2024H2 | -0.162 | +0.032 | +0.031 | -0.117 |
| 2025H1 | +0.444 | +0.006 | +0.208 | +0.039 |
| 2025H2 | -0.045 | -0.003 | +0.046 | +0.022 |
| 2026H1 | +0.023 | +0.019 | +0.086 | +0.015 |
| 2026H2 | +0.324 | +0.104 | +0.129 | +0.231 |
| mean | -0.013 | +0.022 | +0.028 | +0.029 |

- bge_m3_cls beats tone in 3/6 folds; beats count-only in 3/6

- finbert_cls beats tone in 4/6 folds; beats count-only in 4/6

## target: raw

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.830 | -0.010 | -0.371 | -0.010 |
| 2024H2 | -0.221 | +0.005 | -0.306 | -0.028 |
| 2025H1 | +0.372 | +0.003 | +0.302 | +0.070 |
| 2025H2 | +0.246 | -0.001 | +0.134 | +0.045 |
| 2026H1 | -0.127 | -0.010 | -0.174 | -0.119 |
| 2026H2 | +0.366 | +0.026 | +0.138 | +0.340 |
| mean | -0.032 | +0.002 | -0.046 | +0.050 |

- bge_m3_cls beats tone in 3/6 folds; beats count-only in 3/6

- finbert_cls beats tone in 2/6 folds; beats count-only in 3/6

## FinBERT [CLS] vs FinBERT tone (headline level)

- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): 52.1 %, 96.8 %, -21.5 %
- share of [CLS] variance in the top 3 / top 10 principal components: 64.0 % / 72.8 %
