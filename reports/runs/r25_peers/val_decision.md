# Validation decision

- news: mean val MSE/naive ours 0.98134, reference 0.98669 (-0.542 %), ours better in 50/60 pairs
- price: mean val MSE/naive ours 0.98866, reference 0.98866 (+0.000 %), ours better in 0/60 pairs
- news - price gap (mean ratio difference, < 0 = news better): ours -0.732 %, reference -0.196 %; news better than price in 44/60 pairs (reference 29/60)

- rule 1 (news better than reference news, >= 40/60): True
- rule 2 (news-over-price gap larger than in the reference): True
- **DECISION: ADOPT**

| variant | backbone | fold | mean ratio ours | mean ratio ref | wins (of seeds) |
|---|---|---|---|---|---|
| news | lstm | 2024H1 | 0.99944 | 1.00436 | 5/5 |
| news | lstm | 2024H2 | 0.97997 | 0.98188 | 3/5 |
| news | lstm | 2025H1 | 0.99646 | 1.00248 | 5/5 |
| news | lstm | 2025H2 | 0.98112 | 0.97576 | 3/5 |
| news | lstm | 2026H1 | 0.99013 | 0.99236 | 4/5 |
| news | lstm | 2026H2 | 0.94803 | 0.95095 | 3/5 |
| news | transformer | 2024H1 | 0.99961 | 1.00316 | 4/5 |
| news | transformer | 2024H2 | 0.97705 | 0.98596 | 5/5 |
| news | transformer | 2025H1 | 0.99981 | 1.00420 | 5/5 |
| news | transformer | 2025H2 | 0.97003 | 0.97606 | 4/5 |
| news | transformer | 2026H1 | 0.98885 | 0.99469 | 5/5 |
| news | transformer | 2026H2 | 0.94559 | 0.96845 | 4/5 |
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