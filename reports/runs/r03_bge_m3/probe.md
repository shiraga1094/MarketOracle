# Headline-representation probe (train / validation only)

R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.

## target: excess

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.802 | -0.056 | -0.333 | -0.009 |
| 2024H2 | -0.143 | -0.017 | -0.369 | -0.091 |
| 2025H1 | +0.459 | +0.003 | +0.078 | +0.001 |
| 2025H2 | -0.095 | +0.000 | -0.074 | +0.000 |
| 2026H1 | -0.011 | -0.003 | +0.060 | -0.002 |
| 2026H2 | +0.168 | +0.025 | +0.138 | +0.068 |
| mean | -0.071 | -0.008 | -0.083 | -0.006 |

- bge_m3_cls beats tone in 2/6 folds; beats count-only in 2/6

- finbert_cls beats tone in 3/6 folds; beats count-only in 3/6

## target: raw

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.747 | -0.086 | -0.342 | -0.007 |
| 2024H2 | -0.167 | -0.026 | -0.381 | -0.059 |
| 2025H1 | +0.333 | -0.002 | +0.206 | +0.010 |
| 2025H2 | +0.208 | -0.001 | +0.090 | +0.056 |
| 2026H1 | -0.199 | -0.009 | -0.191 | -0.110 |
| 2026H2 | +0.041 | +0.004 | -0.036 | +0.098 |
| mean | -0.088 | -0.020 | -0.109 | -0.002 |

- bge_m3_cls beats tone in 2/6 folds; beats count-only in 3/6

- finbert_cls beats tone in 2/6 folds; beats count-only in 2/6

## FinBERT [CLS] vs FinBERT tone (headline level)

- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): 52.1 %, 96.8 %, -21.5 %
- share of [CLS] variance in the top 3 / top 10 principal components: 64.0 % / 72.8 %
