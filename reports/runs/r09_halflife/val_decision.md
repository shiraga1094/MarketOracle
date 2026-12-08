# Validation decision

- news: mean val MSE/naive ours 0.98633, reference 0.98776 (-0.145 %), ours better in 35/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.233 %, reference -0.090 %; news better than price in 38/60 pairs (reference 35/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99893 | 0.99755 | 2/5 |
| news | lstm | 2024H2 | 0.98247 | 0.98529 | 5/5 |
| news | lstm | 2025H1 | 0.99788 | 0.99862 | 4/5 |
| news | lstm | 2025H2 | 0.98022 | 0.98608 | 4/5 |
| news | lstm | 2026H1 | 0.99447 | 0.99454 | 2/5 |
| news | lstm | 2026H2 | 0.96600 | 0.96653 | 2/5 |
| news | transformer | 2024H1 | 0.99863 | 0.99843 | 2/5 |
| news | transformer | 2024H2 | 0.97998 | 0.98370 | 5/5 |
| news | transformer | 2025H1 | 0.99820 | 0.99664 | 0/5 |
| news | transformer | 2025H2 | 0.96982 | 0.97405 | 3/5 |
| news | transformer | 2026H1 | 0.99463 | 0.99430 | 1/5 |
| news | transformer | 2026H2 | 0.97470 | 0.97736 | 5/5 |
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