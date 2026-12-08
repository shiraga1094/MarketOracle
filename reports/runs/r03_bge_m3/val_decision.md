# Validation decision

- news: mean val MSE/naive ours 0.99051, reference 0.98802 (+0.252 %), ours better in 21/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours +0.185 %, reference -0.064 %; news better than price in 19/60 pairs (reference 29/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 1.00039 | 0.99953 | 2/5 |
| news | lstm | 2024H2 | 0.99031 | 0.98414 | 0/5 |
| news | lstm | 2025H1 | 0.99607 | 0.99737 | 3/5 |
| news | lstm | 2025H2 | 0.98566 | 0.98476 | 3/5 |
| news | lstm | 2026H1 | 0.99541 | 0.99624 | 3/5 |
| news | lstm | 2026H2 | 0.97929 | 0.97085 | 0/5 |
| news | transformer | 2024H1 | 0.99950 | 0.99845 | 2/5 |
| news | transformer | 2024H2 | 0.98701 | 0.97978 | 0/5 |
| news | transformer | 2025H1 | 0.99736 | 0.99862 | 4/5 |
| news | transformer | 2025H2 | 0.97698 | 0.97231 | 1/5 |
| news | transformer | 2026H1 | 0.99697 | 0.99529 | 1/5 |
| news | transformer | 2026H2 | 0.98110 | 0.97887 | 2/5 |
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