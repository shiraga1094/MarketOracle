# Validation decision

- news: mean val MSE/naive ours 0.98654, reference 0.98802 (-0.149 %), ours better in 35/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.211 %, reference -0.064 %; news better than price in 36/60 pairs (reference 29/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99988 | 0.99953 | 1/5 |
| news | lstm | 2024H2 | 0.98085 | 0.98414 | 4/5 |
| news | lstm | 2025H1 | 0.99728 | 0.99737 | 2/5 |
| news | lstm | 2025H2 | 0.98105 | 0.98476 | 5/5 |
| news | lstm | 2026H1 | 0.99500 | 0.99624 | 4/5 |
| news | lstm | 2026H2 | 0.96539 | 0.97085 | 4/5 |
| news | transformer | 2024H1 | 1.00114 | 0.99845 | 1/5 |
| news | transformer | 2024H2 | 0.98003 | 0.97978 | 2/5 |
| news | transformer | 2025H1 | 0.99737 | 0.99862 | 3/5 |
| news | transformer | 2025H2 | 0.97159 | 0.97231 | 2/5 |
| news | transformer | 2026H1 | 0.99629 | 0.99529 | 2/5 |
| news | transformer | 2026H2 | 0.97266 | 0.97887 | 5/5 |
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