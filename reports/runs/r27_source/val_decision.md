# Validation decision

- news: mean val MSE/naive ours 0.98158, reference 0.98134 (+0.024 %), ours better in 27/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.708 %, reference -0.732 %; news better than price in 44/60 pairs (reference 44/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99856 | 0.99944 | 4/5 |
| news | lstm | 2024H2 | 0.98150 | 0.97997 | 2/5 |
| news | lstm | 2025H1 | 0.99734 | 0.99646 | 2/5 |
| news | lstm | 2025H2 | 0.98310 | 0.98112 | 1/5 |
| news | lstm | 2026H1 | 0.99079 | 0.99013 | 0/5 |
| news | lstm | 2026H2 | 0.94615 | 0.94803 | 3/5 |
| news | transformer | 2024H1 | 0.99903 | 0.99961 | 3/5 |
| news | transformer | 2024H2 | 0.97433 | 0.97705 | 4/5 |
| news | transformer | 2025H1 | 0.99933 | 0.99981 | 4/5 |
| news | transformer | 2025H2 | 0.97076 | 0.97003 | 2/5 |
| news | transformer | 2026H1 | 0.98830 | 0.98885 | 1/5 |
| news | transformer | 2026H2 | 0.94974 | 0.94559 | 1/5 |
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