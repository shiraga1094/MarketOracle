# c10 — r10 vs r00 with 20 seeds

## A. Validation (val MSE / naive; lower = better)

News variant, r10 (ours) vs r00 (ref), paired by backbone × seed × fold. Δ % = mean ours / mean ref − 1 (< 0 = r10 better). p: paired t-test and sign test, two-sided.

| subset | pairs | mean r10 | mean r00 | Δ % | r10 better | p t-test | p sign |
|---|---|---|---|---|---|---|---|
| all | 240 | 0.98581 | 0.98858 | -0.280 | 185/240 | 0.0000 | 0.0000 |
| lstm | 120 | 0.98593 | 0.98901 | -0.311 | 98/120 | 0.0000 | 0.0000 |
| transformer | 120 | 0.98569 | 0.98814 | -0.248 | 87/120 | 0.0000 | 0.0000 |
| 2024H1 | 40 | 0.99691 | 0.99858 | -0.167 | 31/40 | 0.0000 | 0.0007 |
| 2024H2 | 40 | 0.98184 | 0.98287 | -0.105 | 24/40 | 0.0269 | 0.2682 |
| 2025H1 | 40 | 0.99769 | 0.99777 | -0.008 | 19/40 | 0.8552 | 0.8746 |
| 2025H2 | 40 | 0.97407 | 0.97978 | -0.582 | 37/40 | 0.0000 | 0.0000 |
| 2026H1 | 40 | 0.99457 | 0.99598 | -0.142 | 36/40 | 0.0000 | 0.0000 |
| 2026H2 | 40 | 0.96978 | 0.97648 | -0.686 | 38/40 | 0.0000 | 0.0000 |

Same comparison on four disjoint 5-seed blocks (what one 5-seed round would have shown):

| subset | pairs | mean r10 | mean r00 | Δ % | r10 better | p t-test | p sign |
|---|---|---|---|---|---|---|---|
| seeds 0-4 | 60 | 0.98588 | 0.98781 | -0.195 | 41/60 | 0.0002 | 0.0062 |
| seeds 5-9 | 60 | 0.98643 | 0.98953 | -0.313 | 47/60 | 0.0000 | 0.0000 |
| seeds 10-14 | 60 | 0.98521 | 0.98821 | -0.303 | 47/60 | 0.0000 | 0.0000 |
| seeds 15-19 | 60 | 0.98572 | 0.98877 | -0.308 | 50/60 | 0.0000 | 0.0000 |

Δ % over the four 5-seed blocks: min -0.313, max -0.195, std 0.057 (20 seeds: -0.280)

price-only: r10 config mean 0.98849, r00 config mean 0.98849; identical runs: True
news − price gap r10: mean -0.268 % (< 0 = news better), news better in 164/240 pairs; per backbone lstm -0.275 %, transformer -0.260 %
news − price gap r00: mean +0.009 % (< 0 = news better), news better in 107/240 pairs; per backbone lstm +0.033 %, transformer -0.015 %

## B. Reproducibility (info): seeds 0-4 here vs the original runs

- news (r10 config): 60 pairs, identical 7, max |Δ ratio| 7.43e-03, mean ratio new 0.98588 vs original 0.98607
- news (r00 config): 60 pairs, identical 8, max |Δ ratio| 8.81e-03, mean ratio new 0.98781 vs original 0.98802
- price (results_c10_r00 vs original r00 price): 60 pairs, identical 60, max |Δ ratio| 0.00e+00, mean ratio new 0.98866 vs original 0.98866
