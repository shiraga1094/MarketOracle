# Validation decision

- news: mean val MSE/naive ours 0.98338, reference 0.98342 (-0.004 %), ours better in 29/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.527 %, reference -0.524 %; news better than price in 50/60 pairs (reference 48/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99624 | 0.99599 | 2/5 |
| news | lstm | 2024H2 | 0.97656 | 0.97696 | 3/5 |
| news | lstm | 2025H1 | 0.99601 | 0.99707 | 4/5 |
| news | lstm | 2025H2 | 0.97286 | 0.97071 | 1/5 |
| news | lstm | 2026H1 | 0.99453 | 0.99432 | 2/5 |
| news | lstm | 2026H2 | 0.96700 | 0.96584 | 2/5 |
| news | transformer | 2024H1 | 0.99586 | 0.99561 | 2/5 |
| news | transformer | 2024H2 | 0.97461 | 0.97491 | 3/5 |
| news | transformer | 2025H1 | 0.99776 | 0.99901 | 2/5 |
| news | transformer | 2025H2 | 0.96442 | 0.96481 | 2/5 |
| news | transformer | 2026H1 | 0.99209 | 0.99330 | 4/5 |
| news | transformer | 2026H2 | 0.97266 | 0.97256 | 2/5 |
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