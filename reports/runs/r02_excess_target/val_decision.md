# Validation decision

- news: mean val MSE/naive ours 0.99240, reference 0.98802 (+0.444 %), ours better in 13/60 pairs
- price: mean val MSE/naive ours 0.99136, reference 0.98866 (+0.273 %), ours better in 17/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours +0.104 %, reference -0.064 %; news better than price in 30/60 pairs (reference 29/60)

- rule 1 (news better than reference news, >= 40/60): False
- rule 2 (news-over-price gap larger than in the reference): False
- **DECISION: REJECT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 1.00712 | 0.99953 | 0/5 |
| news | lstm | 2024H2 | 0.98879 | 0.98414 | 0/5 |
| news | lstm | 2025H1 | 0.99758 | 0.99737 | 2/5 |
| news | lstm | 2025H2 | 0.98414 | 0.98476 | 2/5 |
| news | lstm | 2026H1 | 1.00251 | 0.99624 | 0/5 |
| news | lstm | 2026H2 | 0.98728 | 0.97085 | 0/5 |
| news | transformer | 2024H1 | 1.00057 | 0.99845 | 2/5 |
| news | transformer | 2024H2 | 0.98267 | 0.97978 | 1/5 |
| news | transformer | 2025H1 | 0.99713 | 0.99862 | 4/5 |
| news | transformer | 2025H2 | 0.97320 | 0.97231 | 1/5 |
| news | transformer | 2026H1 | 1.00093 | 0.99529 | 0/5 |
| news | transformer | 2026H2 | 0.98690 | 0.97887 | 1/5 |
| price | lstm | 2024H1 | 0.99876 | 0.99679 | 0/5 |
| price | lstm | 2024H2 | 0.99168 | 0.98634 | 0/5 |
| price | lstm | 2025H1 | 0.99586 | 0.99946 | 5/5 |
| price | lstm | 2025H2 | 0.98425 | 0.98369 | 3/5 |
| price | lstm | 2026H1 | 0.99842 | 0.99409 | 0/5 |
| price | lstm | 2026H2 | 0.98344 | 0.97387 | 0/5 |
| price | transformer | 2024H1 | 0.99844 | 0.99657 | 1/5 |
| price | transformer | 2024H2 | 0.98854 | 0.98108 | 0/5 |
| price | transformer | 2025H1 | 0.99730 | 0.99931 | 4/5 |
| price | transformer | 2025H2 | 0.96679 | 0.97724 | 4/5 |
| price | transformer | 2026H1 | 1.00081 | 0.99436 | 0/5 |
| price | transformer | 2026H2 | 0.99206 | 0.98108 | 0/5 |