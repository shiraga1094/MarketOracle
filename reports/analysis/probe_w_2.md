# Headline-representation probe (train / validation only)

R² on each fold's validation period, in %, of a ridge probe from the mean headline vector of the past week (+ has_news, n_news) to the next-day return; 0 = as good as the training mean.

## target: excess

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.641 | -0.027 | -0.361 | -0.021 |
| 2024H2 | -0.183 | +0.032 | +0.102 | -0.089 |
| 2025H1 | +0.567 | +0.006 | +0.365 | +0.061 |
| 2025H2 | +0.005 | -0.003 | +0.188 | +0.052 |
| 2026H1 | +0.185 | +0.019 | +0.119 | +0.036 |
| 2026H2 | +0.491 | +0.104 | +0.449 | +0.304 |
| mean | +0.071 | +0.022 | +0.144 | +0.057 |

- bge_m3_cls beats tone in 3/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 5/6 folds; beats count-only in 5/6

## target: raw

| fold | bge_m3_cls | count | finbert_cls | tone |
|---|---|---|---|---|
| 2024H1 | -0.820 | -0.010 | -0.384 | -0.013 |
| 2024H2 | -0.239 | +0.005 | +0.154 | -0.019 |
| 2025H1 | +0.461 | +0.003 | +0.330 | +0.027 |
| 2025H2 | +0.169 | -0.001 | +0.131 | +0.042 |
| 2026H1 | +0.029 | -0.010 | -0.047 | -0.028 |
| 2026H2 | +0.519 | +0.026 | +0.340 | +0.438 |
| mean | +0.020 | +0.002 | +0.087 | +0.075 |

- bge_m3_cls beats tone in 4/6 folds; beats count-only in 4/6

- finbert_cls beats tone in 3/6 folds; beats count-only in 4/6

## FinBERT [CLS] vs FinBERT tone (headline level)

- linear R² from [CLS] to the tone probabilities (neutral, positive, negative): 52.1 %, 96.8 %, -21.5 %
- share of [CLS] variance in the top 3 / top 10 principal components: 64.0 % / 72.8 %
