# Headline-representation probe (train / validation only)

R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.

## target: excess

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.702 | -0.027 | -0.370 | -0.165 |
| 2024H2 | -0.179 | +0.032 | +0.110 | -0.012 |
| 2025H1 | +0.624 | +0.006 | +0.359 | +0.069 |
| 2025H2 | +0.249 | -0.003 | +0.378 | +0.079 |
| 2026H1 | +0.308 | +0.019 | +0.213 | +0.134 |
| 2026H2 | +0.762 | +0.104 | +0.723 | +0.407 |
| mean | +0.177 | +0.022 | +0.236 | +0.085 |

- bge_m3_cls beats tone in 4/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 5/6 folds; beats count-only in 5/6

## target: raw

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.879 | -0.010 | -0.373 | -0.017 |
| 2024H2 | -0.222 | +0.005 | +0.202 | +0.000 |
| 2025H1 | +0.408 | +0.003 | +0.171 | +0.021 |
| 2025H2 | +0.128 | -0.001 | +0.192 | +0.041 |
| 2026H1 | +0.173 | -0.010 | +0.142 | +0.097 |
| 2026H2 | +0.666 | +0.026 | +0.621 | +0.479 |
| mean | +0.046 | +0.002 | +0.159 | +0.103 |

- bge_m3_cls beats tone in 4/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 5/6 folds; beats count-only in 5/6

## FinBERT [CLS] vs FinBERT tone (headline level)

- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): 52.1 %, 96.8 %, -21.5 %
- share of [CLS] variance in the top 3 / top 10 principal components: 64.0 % / 72.8 %
