# Validation decision

- news: mean val MSE/naive ours 0.98686, reference 0.98633 (+0.054 %), ours better in 25/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.180 %, reference -0.233 %; news better than price in 37/60 pairs (reference 38/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99913 | 0.99893 | 3/5 |
| news | lstm | 2024H2 | 0.98207 | 0.98247 | 2/5 |
| news | lstm | 2025H1 | 0.99773 | 0.99788 | 2/5 |
| news | lstm | 2025H2 | 0.98133 | 0.98022 | 1/5 |
| news | lstm | 2026H1 | 0.99500 | 0.99447 | 1/5 |
| news | lstm | 2026H2 | 0.96830 | 0.96600 | 1/5 |
| news | transformer | 2024H1 | 0.99888 | 0.99863 | 3/5 |
| news | transformer | 2024H2 | 0.97926 | 0.97998 | 3/5 |
| news | transformer | 2025H1 | 0.99833 | 0.99820 | 3/5 |
| news | transformer | 2025H2 | 0.97274 | 0.96982 | 1/5 |
| news | transformer | 2026H1 | 0.99420 | 0.99463 | 3/5 |
| news | transformer | 2026H2 | 0.97533 | 0.97470 | 2/5 |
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