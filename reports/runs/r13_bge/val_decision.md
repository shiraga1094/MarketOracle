# Validation decision

- news: mean val MSE/naive ours 0.98889, reference 0.98607 (+0.286 %), ours better in 18/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours +0.023 %, reference -0.259 %; news better than price in 29/60 pairs (reference 38/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99852 | 0.99877 | 4/5 |
| news | lstm | 2024H2 | 0.99120 | 0.98209 | 0/5 |
| news | lstm | 2025H1 | 0.99603 | 0.99822 | 4/5 |
| news | lstm | 2025H2 | 0.98040 | 0.97779 | 2/5 |
| news | lstm | 2026H1 | 0.99632 | 0.99439 | 1/5 |
| news | lstm | 2026H2 | 0.96961 | 0.96496 | 1/5 |
| news | transformer | 2024H1 | 0.99998 | 0.99826 | 1/5 |
| news | transformer | 2024H2 | 0.98985 | 0.98027 | 0/5 |
| news | transformer | 2025H1 | 0.99712 | 0.99900 | 3/5 |
| news | transformer | 2025H2 | 0.97393 | 0.96890 | 0/5 |
| news | transformer | 2026H1 | 0.99816 | 0.99475 | 0/5 |
| news | transformer | 2026H2 | 0.97551 | 0.97540 | 2/5 |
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