# Validation decision (news)

- pairs: 60 (backbone x seed x fold)
- mean val MSE / naive: ours 0.98828, reference 0.98802 (+0.027 %)
- ours better in 26/60 pairs (rule: >= 40)
- **DECISION: REJECT**

| backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|
| lstm | 2024H1 | 0.99685 | 0.99953 | 4/5 |
| lstm | 2024H2 | 0.98582 | 0.98414 | 1/5 |
| lstm | 2025H1 | 0.99946 | 0.99737 | 0/5 |
| lstm | 2025H2 | 0.98363 | 0.98476 | 4/5 |
| lstm | 2026H1 | 0.99371 | 0.99624 | 5/5 |
| lstm | 2026H2 | 0.97379 | 0.97085 | 1/5 |
| transformer | 2024H1 | 0.99700 | 0.99845 | 3/5 |
| transformer | 2024H2 | 0.98108 | 0.97978 | 1/5 |
| transformer | 2025H1 | 0.99856 | 0.99862 | 2/5 |
| transformer | 2025H2 | 0.97350 | 0.97231 | 3/5 |
| transformer | 2026H1 | 0.99566 | 0.99529 | 1/5 |
| transformer | 2026H2 | 0.98036 | 0.97887 | 1/5 |

## learned gate g

| backbone | mean | min | max |
|---|---|---|---|
| news_lstm | -0.0052 | -0.0483 | +0.0721 |
| news_transformer | +0.0023 | -0.0420 | +0.0251 |