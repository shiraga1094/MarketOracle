# Validation decision: news aggregates in LightGBM

- mean val MSE/naive: news 0.99573, price-only 0.99546 (+0.026 %)
- news better in 15/30 (seed, fold) pairs (rule: >= 20)
- **DECISION: NO EVIDENCE NEWS HELPS**

| fold | ratio news | ratio price | wins (of seeds) |
|---|---|---|---|
| 2024H1 | 0.99106 | 0.99083 | 3/5 |
| 2024H2 | 0.99531 | 0.99530 | 3/5 |
| 2025H1 | 1.00231 | 1.00141 | 1/5 |
| 2025H2 | 0.99816 | 0.99821 | 3/5 |
| 2026H1 | 0.99555 | 0.99499 | 1/5 |
| 2026H2 | 0.99195 | 0.99203 | 4/5 |