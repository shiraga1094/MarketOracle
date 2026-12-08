# Validation decision

- news: mean val MSE/naive ours 0.98111, reference 0.98158 (-0.048 %), ours better in 32/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.755 %, reference -0.708 %; news better than price in 43/60 pairs (reference 44/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99641 | 0.99856 | 3/5 |
| news | lstm | 2024H2 | 0.98128 | 0.98150 | 3/5 |
| news | lstm | 2025H1 | 0.99657 | 0.99734 | 3/5 |
| news | lstm | 2025H2 | 0.98267 | 0.98310 | 2/5 |
| news | lstm | 2026H1 | 0.99023 | 0.99079 | 4/5 |
| news | lstm | 2026H2 | 0.94255 | 0.94615 | 4/5 |
| news | transformer | 2024H1 | 0.99950 | 0.99903 | 2/5 |
| news | transformer | 2024H2 | 0.97871 | 0.97433 | 1/5 |
| news | transformer | 2025H1 | 0.99945 | 0.99933 | 2/5 |
| news | transformer | 2025H2 | 0.97253 | 0.97076 | 2/5 |
| news | transformer | 2026H1 | 0.98824 | 0.98830 | 3/5 |
| news | transformer | 2026H2 | 0.94515 | 0.94974 | 3/5 |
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