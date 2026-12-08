# Validation decision

- news: mean val MSE/naive ours 0.98342, reference 0.98134 (+0.212 %), ours better in 32/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.524 %, reference -0.732 %; news better than price in 48/60 pairs (reference 44/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99599 | 0.99944 | 5/5 |
| news | lstm | 2024H2 | 0.97696 | 0.97997 | 4/5 |
| news | lstm | 2025H1 | 0.99707 | 0.99646 | 3/5 |
| news | lstm | 2025H2 | 0.97071 | 0.98112 | 4/5 |
| news | lstm | 2026H1 | 0.99432 | 0.99013 | 0/5 |
| news | lstm | 2026H2 | 0.96584 | 0.94803 | 0/5 |
| news | transformer | 2024H1 | 0.99561 | 0.99961 | 5/5 |
| news | transformer | 2024H2 | 0.97491 | 0.97705 | 4/5 |
| news | transformer | 2025H1 | 0.99901 | 0.99981 | 3/5 |
| news | transformer | 2025H2 | 0.96481 | 0.97003 | 4/5 |
| news | transformer | 2026H1 | 0.99330 | 0.98885 | 0/5 |
| news | transformer | 2026H2 | 0.97256 | 0.94559 | 0/5 |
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