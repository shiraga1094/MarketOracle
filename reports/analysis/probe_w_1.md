# Headline-representation probe (train / validation only)

R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.

## target: excess

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.679 | -0.027 | -0.387 | -0.023 |
| 2024H2 | -0.187 | +0.032 | +0.133 | -0.051 |
| 2025H1 | +0.633 | +0.006 | +0.424 | +0.069 |
| 2025H2 | +0.108 | -0.003 | +0.301 | +0.070 |
| 2026H1 | +0.267 | +0.019 | +0.168 | +0.082 |
| 2026H2 | +0.630 | +0.104 | +0.593 | +0.354 |
| mean | +0.129 | +0.022 | +0.205 | +0.083 |

- bge_m3_cls beats tone in 4/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 5/6 folds; beats count-only in 5/6

## target: raw

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.854 | -0.010 | -0.396 | -0.015 |
| 2024H2 | -0.232 | +0.005 | +0.206 | -0.009 |
| 2025H1 | +0.483 | +0.003 | +0.287 | +0.025 |
| 2025H2 | +0.128 | -0.001 | +0.154 | +0.041 |
| 2026H1 | +0.126 | -0.010 | +0.064 | +0.047 |
| 2026H2 | +0.604 | +0.026 | +0.492 | +0.474 |
| mean | +0.043 | +0.002 | +0.135 | +0.094 |

- bge_m3_cls beats tone in 4/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 5/6 folds; beats count-only in 5/6

## FinBERT [CLS] vs FinBERT tone (headline level)

- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): 52.1 %, 96.8 %, -21.5 %
- share of [CLS] variance in the top 3 / top 10 principal components: 64.0 % / 72.8 %
