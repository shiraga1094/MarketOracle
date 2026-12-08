# open(t+1) -> close(t+1) readout (test, seed-ensembled)

| runs dir | model | n | DA vs open->close % | mean daily rank IC |
|---|---|---|---|---|
| outputs/r14_learn_hl/results_r14/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r14_learn_hl/results_r14/runs | news_lstm | 34045 | 48.77 | -0.0195 |
| outputs/r14_learn_hl/results_r14/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r14_learn_hl/results_r14/runs | news_transformer | 34045 | 48.60 | -0.0122 |
| outputs/r10_hl025/results_r10/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r10_hl025/results_r10/runs | news_lstm | 34045 | 48.63 | -0.0231 |
| outputs/r10_hl025/results_r10/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r10_hl025/results_r10/runs | news_transformer | 34045 | 48.68 | -0.0078 |
| outputs/r00_baseline/results_r00/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r00_baseline/results_r00/runs | news_lstm | 34045 | 47.89 | -0.0326 |
| outputs/r00_baseline/results_r00/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r00_baseline/results_r00/runs | news_transformer | 34045 | 48.12 | -0.0181 |