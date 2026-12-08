# open(t+1) -> close(t+1) readout (test, seed-ensembled)

| runs dir | model | n | DA vs open->close % | mean daily rank IC |
|---|---|---|---|---|
| outputs/r07_news_1d/results_r07/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r07_news_1d/results_r07/runs | news_lstm | 34045 | 48.30 | -0.0275 |
| outputs/r07_news_1d/results_r07/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r07_news_1d/results_r07/runs | news_transformer | 34045 | 48.20 | -0.0208 |
| outputs/r06_next_open/results_r06/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r06_next_open/results_r06/runs | news_lstm | 34045 | 48.19 | -0.0287 |
| outputs/r06_next_open/results_r06/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r06_next_open/results_r06/runs | news_transformer | 34045 | 47.98 | -0.0200 |
| outputs/r00_baseline/results_r00/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r00_baseline/results_r00/runs | news_lstm | 34045 | 47.89 | -0.0326 |
| outputs/r00_baseline/results_r00/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r00_baseline/results_r00/runs | news_transformer | 34045 | 48.12 | -0.0181 |