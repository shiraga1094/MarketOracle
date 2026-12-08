# Validation decision

- news: mean val MSE/naive ours 0.98418, reference 0.98338 (+0.081 %), ours better in 20/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.448 %, reference -0.527 %; news better than price in 45/60 pairs (reference 50/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99694 | 0.99624 | 2/5 |
| news | lstm | 2024H2 | 0.97745 | 0.97656 | 2/5 |
| news | lstm | 2025H1 | 0.99603 | 0.99601 | 3/5 |
| news | lstm | 2025H2 | 0.97172 | 0.97286 | 2/5 |
| news | lstm | 2026H1 | 0.99429 | 0.99453 | 3/5 |
| news | lstm | 2026H2 | 0.96865 | 0.96700 | 2/5 |
| news | transformer | 2024H1 | 0.99719 | 0.99586 | 1/5 |
| news | transformer | 2024H2 | 0.97688 | 0.97461 | 0/5 |
| news | transformer | 2025H1 | 0.99757 | 0.99776 | 2/5 |
| news | transformer | 2025H2 | 0.96611 | 0.96442 | 2/5 |
| news | transformer | 2026H1 | 0.99256 | 0.99209 | 1/5 |
| news | transformer | 2026H2 | 0.97474 | 0.97266 | 0/5 |
| price | lstm | 2024H1 | 0.99679 | 0.99679 | 0/5 |
| price | lstm | 2024H2 | 0.98634 | 0.98634 | 0/5 |
| price | lstm | 2025H1 | 0.99946 | 0.99946 | 0/5 |
| price | lstm | 2025H2 | 0.98369 | 0.98369 | 0/5 |
| price | lstm | 2026H1 | 0.99409 | 0.99409 | 0/5 |
| price | lstm | 2026H2 | 0.97387 | 0.97387 | 0/5 |
| price | transformer | 2024H1 | 0.99657 | 0.99657 | 0/5 |
| price | transformer | 2024H2 | 0.98108 | 0.98108 | 0/5 |
| price | transformer | 2025H1 | 0.99931 | 0.99931 | 0/5 |
| price | transformer | 2025H2 | 0.97724 | 0.97724 | 0/5 |
| price | transformer | 2026H1 | 0.99436 | 0.99436 | 0/5 |
| price | transformer | 2026H2 | 0.98108 | 0.98108 | 0/5 |