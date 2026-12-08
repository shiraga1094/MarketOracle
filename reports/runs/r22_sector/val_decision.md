# Validation decision

- news: mean val MSE/naive ours 0.98294, reference 0.98669 (-0.380 %), ours better in 41/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.571 %, reference -0.196 %; news better than price in 40/60 pairs (reference 29/60)

- rule 1 (news better than reference news, >= 40/60): True
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: ADOPT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 1.00354 | 1.00436 | 4/5 |
| news | lstm | 2024H2 | 0.97404 | 0.98188 | 4/5 |
| news | lstm | 2025H1 | 0.99737 | 1.00248 | 5/5 |
| news | lstm | 2025H2 | 0.97747 | 0.97576 | 3/5 |
| news | lstm | 2026H1 | 0.99324 | 0.99236 | 1/5 |
| news | lstm | 2026H2 | 0.94089 | 0.95095 | 4/5 |
| news | transformer | 2024H1 | 1.00256 | 1.00316 | 3/5 |
| news | transformer | 2024H2 | 0.96961 | 0.98596 | 5/5 |
| news | transformer | 2025H1 | 1.00186 | 1.00420 | 4/5 |
| news | transformer | 2025H2 | 0.97426 | 0.97606 | 2/5 |
| news | transformer | 2026H1 | 0.99447 | 0.99469 | 3/5 |
| news | transformer | 2026H2 | 0.96600 | 0.96845 | 3/5 |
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