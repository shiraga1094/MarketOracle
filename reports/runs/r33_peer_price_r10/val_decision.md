# Validation decision

- news: mean val MSE/naive ours 0.98531, reference 0.98607 (-0.077 %), ours better in 38/60 pairs
- price: mean val MSE/naive ours 0.98931, reference 0.98866 (+0.066 %), ours better in 26/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.401 %, reference -0.259 %; news better than price in 44/60 pairs (reference 38/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99566 | 0.99877 | 5/5 |
| news | lstm | 2024H2 | 0.98278 | 0.98209 | 3/5 |
| news | lstm | 2025H1 | 0.99808 | 0.99822 | 4/5 |
| news | lstm | 2025H2 | 0.98079 | 0.97779 | 2/5 |
| news | lstm | 2026H1 | 0.99446 | 0.99439 | 3/5 |
| news | lstm | 2026H2 | 0.96284 | 0.96496 | 5/5 |
| news | transformer | 2024H1 | 0.99503 | 0.99826 | 3/5 |
| news | transformer | 2024H2 | 0.98171 | 0.98027 | 1/5 |
| news | transformer | 2025H1 | 0.99940 | 0.99900 | 2/5 |
| news | transformer | 2025H2 | 0.96884 | 0.96890 | 3/5 |
| news | transformer | 2026H1 | 0.99425 | 0.99475 | 2/5 |
| news | transformer | 2026H2 | 0.96985 | 0.97540 | 5/5 |
| price | lstm | 2024H1 | 0.99632 | 0.99679 | 3/5 |
| price | lstm | 2024H2 | 0.98478 | 0.98634 | 4/5 |
| price | lstm | 2025H1 | 1.00029 | 0.99946 | 2/5 |
| price | lstm | 2025H2 | 0.98878 | 0.98369 | 2/5 |
| price | lstm | 2026H1 | 0.99391 | 0.99409 | 2/5 |
| price | lstm | 2026H2 | 0.97371 | 0.97387 | 2/5 |
| price | transformer | 2024H1 | 0.99342 | 0.99657 | 4/5 |
| price | transformer | 2024H2 | 0.98160 | 0.98108 | 2/5 |
| price | transformer | 2025H1 | 1.00346 | 0.99931 | 0/5 |
| price | transformer | 2025H2 | 0.97709 | 0.97724 | 2/5 |
| price | transformer | 2026H1 | 0.99574 | 0.99436 | 1/5 |
| price | transformer | 2026H2 | 0.98267 | 0.98108 | 2/5 |