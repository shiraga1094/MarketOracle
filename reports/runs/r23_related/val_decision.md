# Validation decision

- news: mean val MSE/naive ours 0.98509, reference 0.98294 (+0.218 %), ours better in 23/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.357 %, reference -0.571 %; news better than price in 36/60 pairs (reference 40/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 1.00428 | 1.00354 | 1/5 |
| news | lstm | 2024H2 | 0.98760 | 0.97404 | 0/5 |
| news | lstm | 2025H1 | 0.99780 | 0.99737 | 2/5 |
| news | lstm | 2025H2 | 0.97632 | 0.97747 | 2/5 |
| news | lstm | 2026H1 | 0.99377 | 0.99324 | 1/5 |
| news | lstm | 2026H2 | 0.94870 | 0.94089 | 1/5 |
| news | transformer | 2024H1 | 1.00219 | 1.00256 | 3/5 |
| news | transformer | 2024H2 | 0.97938 | 0.96961 | 0/5 |
| news | transformer | 2025H1 | 0.99769 | 1.00186 | 5/5 |
| news | transformer | 2025H2 | 0.97069 | 0.97426 | 3/5 |
| news | transformer | 2026H1 | 0.99264 | 0.99447 | 4/5 |
| news | transformer | 2026H2 | 0.97001 | 0.96600 | 1/5 |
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