# Validation decision

- news: mean val MSE/naive ours 0.98594, reference 0.98607 (-0.013 %), ours better in 34/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.272 %, reference -0.259 %; news better than price in 41/60 pairs (reference 38/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99653 | 0.99877 | 5/5 |
| news | lstm | 2024H2 | 0.98422 | 0.98209 | 1/5 |
| news | lstm | 2025H1 | 0.99680 | 0.99822 | 4/5 |
| news | lstm | 2025H2 | 0.98371 | 0.97779 | 1/5 |
| news | lstm | 2026H1 | 0.99473 | 0.99439 | 2/5 |
| news | lstm | 2026H2 | 0.96553 | 0.96496 | 2/5 |
| news | transformer | 2024H1 | 0.99810 | 0.99826 | 2/5 |
| news | transformer | 2024H2 | 0.97724 | 0.98027 | 3/5 |
| news | transformer | 2025H1 | 0.99734 | 0.99900 | 4/5 |
| news | transformer | 2025H2 | 0.96926 | 0.96890 | 3/5 |
| news | transformer | 2026H1 | 0.99321 | 0.99475 | 4/5 |
| news | transformer | 2026H2 | 0.97456 | 0.97540 | 3/5 |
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