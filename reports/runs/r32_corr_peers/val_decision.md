# Validation decision

- news: mean val MSE/naive ours 0.98291, reference 0.98342 (-0.052 %), ours better in 27/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.575 %, reference -0.524 %; news better than price in 43/60 pairs (reference 48/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99788 | 0.99599 | 0/5 |
| news | lstm | 2024H2 | 0.98325 | 0.97696 | 1/5 |
| news | lstm | 2025H1 | 0.99417 | 0.99707 | 4/5 |
| news | lstm | 2025H2 | 0.96747 | 0.97071 | 3/5 |
| news | lstm | 2026H1 | 0.99634 | 0.99432 | 1/5 |
| news | lstm | 2026H2 | 0.95917 | 0.96584 | 4/5 |
| news | transformer | 2024H1 | 0.99882 | 0.99561 | 0/5 |
| news | transformer | 2024H2 | 0.97943 | 0.97491 | 0/5 |
| news | transformer | 2025H1 | 0.99449 | 0.99901 | 5/5 |
| news | transformer | 2025H2 | 0.96393 | 0.96481 | 4/5 |
| news | transformer | 2026H1 | 0.99566 | 0.99330 | 0/5 |
| news | transformer | 2026H2 | 0.96428 | 0.97256 | 5/5 |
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