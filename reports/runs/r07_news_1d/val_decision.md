# Validation decision

- news: mean val MSE/naive ours 0.98776, reference 0.98830 (-0.055 %), ours better in 34/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.090 %, reference -0.036 %; news better than price in 35/60 pairs (reference 30/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99755 | 0.99950 | 4/5 |
| news | lstm | 2024H2 | 0.98529 | 0.98508 | 2/5 |
| news | lstm | 2025H1 | 0.99862 | 0.99814 | 3/5 |
| news | lstm | 2025H2 | 0.98608 | 0.98174 | 1/5 |
| news | lstm | 2026H1 | 0.99454 | 0.99488 | 3/5 |
| news | lstm | 2026H2 | 0.96653 | 0.97510 | 5/5 |
| news | transformer | 2024H1 | 0.99843 | 0.99871 | 3/5 |
| news | transformer | 2024H2 | 0.98370 | 0.98043 | 1/5 |
| news | transformer | 2025H1 | 0.99664 | 1.00005 | 5/5 |
| news | transformer | 2025H2 | 0.97405 | 0.97093 | 2/5 |
| news | transformer | 2026H1 | 0.99430 | 0.99460 | 1/5 |
| news | transformer | 2026H2 | 0.97736 | 0.98047 | 4/5 |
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