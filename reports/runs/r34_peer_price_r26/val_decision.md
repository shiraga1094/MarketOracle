# Validation decision

- news: mean val MSE/naive ours 0.98361, reference 0.98342 (+0.019 %), ours better in 30/60 pairs
- price: mean val MSE/naive ours 0.98931, reference 0.98866 (+0.066 %), ours better in 26/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.570 %, reference -0.524 %; news better than price in 50/60 pairs (reference 48/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99321 | 0.99599 | 4/5 |
| news | lstm | 2024H2 | 0.97899 | 0.97696 | 2/5 |
| news | lstm | 2025H1 | 0.99995 | 0.99707 | 0/5 |
| news | lstm | 2025H2 | 0.97050 | 0.97071 | 2/5 |
| news | lstm | 2026H1 | 0.99359 | 0.99432 | 3/5 |
| news | lstm | 2026H2 | 0.96764 | 0.96584 | 2/5 |
| news | transformer | 2024H1 | 0.99421 | 0.99561 | 4/5 |
| news | transformer | 2024H2 | 0.97343 | 0.97491 | 3/5 |
| news | transformer | 2025H1 | 1.00051 | 0.99901 | 1/5 |
| news | transformer | 2025H2 | 0.96829 | 0.96481 | 3/5 |
| news | transformer | 2026H1 | 0.99315 | 0.99330 | 3/5 |
| news | transformer | 2026H2 | 0.96984 | 0.97256 | 3/5 |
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