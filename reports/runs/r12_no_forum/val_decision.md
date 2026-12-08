# Validation decision

- news: mean val MSE/naive ours 0.98667, reference 0.98607 (+0.061 %), ours better in 24/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.199 %, reference -0.259 %; news better than price in 36/60 pairs (reference 38/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99876 | 0.99877 | 4/5 |
| news | lstm | 2024H2 | 0.98265 | 0.98209 | 3/5 |
| news | lstm | 2025H1 | 0.99840 | 0.99822 | 2/5 |
| news | lstm | 2025H2 | 0.97944 | 0.97779 | 1/5 |
| news | lstm | 2026H1 | 0.99665 | 0.99439 | 0/5 |
| news | lstm | 2026H2 | 0.96652 | 0.96496 | 2/5 |
| news | transformer | 2024H1 | 0.99846 | 0.99826 | 1/5 |
| news | transformer | 2024H2 | 0.98014 | 0.98027 | 4/5 |
| news | transformer | 2025H1 | 0.99826 | 0.99900 | 3/5 |
| news | transformer | 2025H2 | 0.96951 | 0.96890 | 1/5 |
| news | transformer | 2026H1 | 0.99577 | 0.99475 | 1/5 |
| news | transformer | 2026H2 | 0.97543 | 0.97540 | 2/5 |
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