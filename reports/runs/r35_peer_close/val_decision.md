# Validation decision

- news: mean val MSE/naive ours 0.98692, reference 0.98342 (+0.355 %), ours better in 9/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.174 %, reference -0.524 %; news better than price in 27/60 pairs (reference 48/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99953 | 0.99599 | 0/5 |
| news | lstm | 2024H2 | 0.97915 | 0.97696 | 1/5 |
| news | lstm | 2025H1 | 0.99894 | 0.99707 | 1/5 |
| news | lstm | 2025H2 | 0.97592 | 0.97071 | 0/5 |
| news | lstm | 2026H1 | 0.99580 | 0.99432 | 1/5 |
| news | lstm | 2026H2 | 0.97400 | 0.96584 | 0/5 |
| news | transformer | 2024H1 | 0.99811 | 0.99561 | 0/5 |
| news | transformer | 2024H2 | 0.97711 | 0.97491 | 1/5 |
| news | transformer | 2025H1 | 0.99949 | 0.99901 | 3/5 |
| news | transformer | 2025H2 | 0.96397 | 0.96481 | 2/5 |
| news | transformer | 2026H1 | 0.99708 | 0.99330 | 0/5 |
| news | transformer | 2026H2 | 0.98389 | 0.97256 | 0/5 |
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