# Validation decision

- news: mean val MSE/naive ours 0.98261, reference 0.98134 (+0.129 %), ours better in 26/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.605 %, reference -0.732 %; news better than price in 42/60 pairs (reference 44/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99946 | 0.99944 | 3/5 |
| news | lstm | 2024H2 | 0.97898 | 0.97997 | 2/5 |
| news | lstm | 2025H1 | 0.99734 | 0.99646 | 1/5 |
| news | lstm | 2025H2 | 0.98027 | 0.98112 | 1/5 |
| news | lstm | 2026H1 | 0.99015 | 0.99013 | 3/5 |
| news | lstm | 2026H2 | 0.94504 | 0.94803 | 3/5 |
| news | transformer | 2024H1 | 0.99933 | 0.99961 | 3/5 |
| news | transformer | 2024H2 | 0.97565 | 0.97705 | 3/5 |
| news | transformer | 2025H1 | 1.00064 | 0.99981 | 2/5 |
| news | transformer | 2025H2 | 0.96912 | 0.97003 | 3/5 |
| news | transformer | 2026H1 | 0.99283 | 0.98885 | 1/5 |
| news | transformer | 2026H2 | 0.96253 | 0.94559 | 1/5 |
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