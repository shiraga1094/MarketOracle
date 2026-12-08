# Validation decision

- news: mean val MSE/naive ours 0.98443, reference 0.98342 (+0.102 %), ours better in 23/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.423 %, reference -0.524 %; news better than price in 45/60 pairs (reference 48/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99494 | 0.99599 | 3/5 |
| news | lstm | 2024H2 | 0.97890 | 0.97696 | 2/5 |
| news | lstm | 2025H1 | 0.99791 | 0.99707 | 2/5 |
| news | lstm | 2025H2 | 0.97244 | 0.97071 | 1/5 |
| news | lstm | 2026H1 | 0.99309 | 0.99432 | 4/5 |
| news | lstm | 2026H2 | 0.97209 | 0.96584 | 1/5 |
| news | transformer | 2024H1 | 0.99617 | 0.99561 | 1/5 |
| news | transformer | 2024H2 | 0.97505 | 0.97491 | 3/5 |
| news | transformer | 2025H1 | 0.99986 | 0.99901 | 2/5 |
| news | transformer | 2025H2 | 0.96628 | 0.96481 | 1/5 |
| news | transformer | 2026H1 | 0.99375 | 0.99330 | 1/5 |
| news | transformer | 2026H2 | 0.97263 | 0.97256 | 2/5 |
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