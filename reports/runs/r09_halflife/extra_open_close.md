# open(t+1) -> close(t+1) readout (test, seed-ensembled)

| runs dir | model | n | DA vs open->close % | mean daily rank IC |
|---|---|---|---|---|
| outputs/r09_halflife/results_r09/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r09_halflife/results_r09/runs | news_lstm | 34045 | 48.67 | -0.0214 |
| outputs/r09_halflife/results_r09/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r09_halflife/results_r09/runs | news_transformer | 34045 | 48.52 | -0.0050 |
| outputs/r07_news_1d/results_r07/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r07_news_1d/results_r07/runs | news_lstm | 34045 | 48.30 | -0.0275 |
| outputs/r07_news_1d/results_r07/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r07_news_1d/results_r07/runs | news_transformer | 34045 | 48.20 | -0.0208 |
| outputs/r00_baseline/results_r00/runs | price_lstm | 34045 | 47.93 | -0.0427 |
| outputs/r00_baseline/results_r00/runs | news_lstm | 34045 | 47.89 | -0.0326 |
| outputs/r00_baseline/results_r00/runs | price_transformer | 34045 | 48.17 | -0.0314 |
| outputs/r00_baseline/results_r00/runs | news_transformer | 34045 | 48.12 | -0.0181 |