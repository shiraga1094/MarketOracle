# Validation decision

- news: mean val MSE/naive ours 0.98641, reference 0.98294 (+0.352 %), ours better in 17/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.225 %, reference -0.571 %; news better than price in 35/60 pairs (reference 40/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 1.00766 | 1.00354 | 0/5 |
| news | lstm | 2024H2 | 0.98427 | 0.97404 | 0/5 |
| news | lstm | 2025H1 | 1.00151 | 0.99737 | 0/5 |
| news | lstm | 2025H2 | 0.98455 | 0.97747 | 0/5 |
| news | lstm | 2026H1 | 0.99211 | 0.99324 | 4/5 |
| news | lstm | 2026H2 | 0.94493 | 0.94089 | 1/5 |
| news | transformer | 2024H1 | 1.00591 | 1.00256 | 0/5 |
| news | transformer | 2024H2 | 0.98190 | 0.96961 | 0/5 |
| news | transformer | 2025H1 | 1.00130 | 1.00186 | 2/5 |
| news | transformer | 2025H2 | 0.97260 | 0.97426 | 3/5 |
| news | transformer | 2026H1 | 0.99352 | 0.99447 | 4/5 |
| news | transformer | 2026H2 | 0.96663 | 0.96600 | 3/5 |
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