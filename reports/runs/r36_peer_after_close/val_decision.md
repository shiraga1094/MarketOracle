# Validation decision

- news: mean val MSE/naive ours 0.98305, reference 0.98342 (-0.037 %), ours better in 36/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.560 %, reference -0.524 %; news better than price in 48/60 pairs (reference 48/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99533 | 0.99599 | 5/5 |
| news | lstm | 2024H2 | 0.97373 | 0.97696 | 3/5 |
| news | lstm | 2025H1 | 0.99861 | 0.99707 | 1/5 |
| news | lstm | 2025H2 | 0.97442 | 0.97071 | 2/5 |
| news | lstm | 2026H1 | 0.99441 | 0.99432 | 3/5 |
| news | lstm | 2026H2 | 0.96124 | 0.96584 | 5/5 |
| news | transformer | 2024H1 | 0.99555 | 0.99561 | 2/5 |
| news | transformer | 2024H2 | 0.97430 | 0.97491 | 4/5 |
| news | transformer | 2025H1 | 0.99928 | 0.99901 | 2/5 |
| news | transformer | 2025H2 | 0.96518 | 0.96481 | 2/5 |
| news | transformer | 2026H1 | 0.99265 | 0.99330 | 4/5 |
| news | transformer | 2026H2 | 0.97195 | 0.97256 | 3/5 |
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