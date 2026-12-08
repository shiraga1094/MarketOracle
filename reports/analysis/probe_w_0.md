# Headline-representation probe (train / validation only)

R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.

## target: excess

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.474 | -0.027 | -0.039 | -0.069 |
| 2024H2 | -0.183 | +0.032 | +0.079 | +0.160 |
| 2025H1 | +0.582 | +0.006 | +0.273 | +0.082 |
| 2025H2 | +0.551 | -0.003 | +0.416 | +0.270 |
| 2026H1 | +0.089 | +0.019 | +0.227 | +0.240 |
| 2026H2 | +1.024 | +0.104 | +0.892 | +0.521 |
| mean | +0.265 | +0.022 | +0.308 | +0.201 |

- bge_m3_cls beats tone in 3/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 4/6 folds; beats count-only in 5/6

## target: raw

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.523 | -0.010 | -0.048 | -0.185 |
| 2024H2 | +0.042 | +0.005 | +0.293 | +0.208 |
| 2025H1 | +0.240 | +0.003 | -0.212 | -0.038 |
| 2025H2 | +0.262 | -0.001 | +0.240 | +0.038 |
| 2026H1 | -0.012 | -0.010 | +0.165 | +0.200 |
| 2026H2 | +1.023 | +0.026 | +0.868 | +0.583 |
| mean | +0.172 | +0.002 | +0.218 | +0.134 |

- bge_m3_cls beats tone in 3/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 4/6 folds; beats count-only in 4/6

## FinBERT [CLS] vs FinBERT tone (headline level)

- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): 52.1 %, 96.8 %, -21.5 %
- share of [CLS] variance in the top 3 / top 10 principal components: 64.0 % / 72.8 %
