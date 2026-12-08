# open(t+1) -> close(t+1) readout (test, seed-ensembled)

| runs dir | model | n | DA vs open->close % | mean daily rank IC |
|---|---|---|---|---|
| outputs/r20_lr1e3/results_r20/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r20_lr1e3/results_r20/runs | news_lstm | 34045 | 48.45 | -0.0219 |
| outputs/r20_lr1e3/results_r20/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r20_lr1e3/results_r20/runs | news_transformer | 34045 | 48.39 | -0.0149 |
| outputs/r10_hl025/results_r10/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r10_hl025/results_r10/runs | news_lstm | 34045 | 48.63 | -0.0231 |
| outputs/r10_hl025/results_r10/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r10_hl025/results_r10/runs | news_transformer | 34045 | 48.68 | -0.0078 |
| outputs/r00_baseline/results_r00/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r00_baseline/results_r00/runs | news_lstm | 34045 | 47.89 | -0.0326 |
| outputs/r00_baseline/results_r00/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r00_baseline/results_r00/runs | news_transformer | 34045 | 48.12 | -0.0181 |