# Validation decision

- news: mean val MSE/naive ours 0.98827, reference 0.98776 (+0.052 %), ours better in 20/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.038 %, reference -0.090 %; news better than price in 31/60 pairs (reference 35/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99751 | 0.99755 | 3/5 |
| news | lstm | 2024H2 | 0.98541 | 0.98529 | 2/5 |
| news | lstm | 2025H1 | 0.99798 | 0.99862 | 3/5 |
| news | lstm | 2025H2 | 0.98617 | 0.98608 | 1/5 |
| news | lstm | 2026H1 | 0.99665 | 0.99454 | 0/5 |
| news | lstm | 2026H2 | 0.96845 | 0.96653 | 1/5 |
| news | transformer | 2024H1 | 0.99843 | 0.99843 | 0/5 |
| news | transformer | 2024H2 | 0.98396 | 0.98370 | 1/5 |
| news | transformer | 2025H1 | 0.99545 | 0.99664 | 4/5 |
| news | transformer | 2025H2 | 0.97545 | 0.97405 | 2/5 |
| news | transformer | 2026H1 | 0.99598 | 0.99430 | 1/5 |
| news | transformer | 2026H2 | 0.97787 | 0.97736 | 2/5 |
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