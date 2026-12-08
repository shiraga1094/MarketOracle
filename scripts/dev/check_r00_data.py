import os
PL_HOME = os.environ.get("PL_HOME", os.path.expanduser("~/PL_Final"))  # original server layout: $PL_HOME/exp/<experiment> clones
"""Round 0 pre-run data check (no training, writes nothing): rebuilt price files + sample counts vs README."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, f"{PL_HOME}/exp/r00_baseline")
from marketoracle.config import load_config  # noqa: E402
from marketoracle.data.dataset import build_panel, build_samples  # noqa: E402
from marketoracle.data.news import NewsIndex, load_news  # noqa: E402
from marketoracle.data.prices import load_local_prices, load_prices, load_universe  # noqa: E402
from marketoracle.train import fold_split  # noqa: E402

cfg = load_config(f"{PL_HOME}/exp/r00_baseline/configs/r00.yaml")
raw = Path(cfg["paths"]["raw"])
yfdir = Path(f"{PL_HOME}/data/raw/yfinance")  # holds prices_yfinance.csv (same file run.sh copies)

loc = load_local_prices(raw, cfg["data"]["price_start"])
loc = loc[loc["date"] < cfg["data"]["price_end"]]
print("local:", loc["stock_id"].nunique(), "stocks", loc["date"].min().date(), loc["date"].max().date(), len(loc), "rows")
big = loc[(loc["logret"] > np.log(1.10) + 0.003) | (loc["logret"] < np.log(0.90) - 0.003)]
print(f"adjusted logret beyond the +-10% daily limit: {len(big)}")
print(big.to_string() if len(big) else "")

yf = pd.read_csv(yfdir / "prices_yfinance.csv", dtype={"stock_id": str}, parse_dates=["date"])
m = loc.merge(yf[["date", "stock_id", "logret"]], on=["date", "stock_id"], suffixes=("", "_yf"))
d = (m["logret"] - m["logret_yf"]).abs()
print(f"official vs yfinance return: {int((d > 0.01).sum())} stock-days differ by >1% (README: ~160 bad yfinance days)")

px, taiex = load_prices(cfg, raw, yfdir)
cov = px[["open", "high", "low", "volume"]].notna().all(axis=1).mean()
print(f"hybrid: candle+volume coverage {cov:.4f} (needs > 0.95 for the 14-feature panel)")

ids = load_universe(raw)["stock_id"].tolist()
news = load_news(raw, ids, include_market=True)
texts = pd.Index(news["title"].unique())
news["text_id"] = texts.get_indexer(news["title"])
print(f"news: {len(news)} items, {len(texts)} unique (README: 224,684 / 214k)")
panel = build_panel(px, taiex)
print("features:", len(panel.feat_names), panel.feat_names)
dd = cfg["data"]
bank = build_samples(panel, NewsIndex(news, news["text_id"].to_numpy()), dd["window"], dd["news_days"], dd["max_news"],
                     dd["close_time"], start=cfg["evaluation"]["first_data_day"], include_market=dd["include_market_news"])
readme = {"2024H1": (8750, 3100, 5850), "2024H2": (14700, 3000, 6209), "2025H1": (20873, 3037, 5800),
          "2025H2": (26709, 3000, 6212), "2026H1": (32935, 2989, 5769), "2026H2": (38690, 3000, 4252)}
tot = 0
for f in cfg["evaluation"]["folds"]:
    sp = fold_split(bank, f, cfg["evaluation"]["val_months"])
    got = (len(sp["train"]), len(sp["val"]), len(sp["test"]))
    tot += got[2]
    naive = float(np.mean(bank.y[sp["test"]].astype(np.float64) ** 2)) * 1e4  # naive forecast r=0
    print(f["name"], got, "README", readme[f["name"]], "OK" if got == readme[f["name"]] else "DIFF",
          f"| naive MSE x1e4 {naive:.6f}")
print("test stock-days", tot, "(README 34,092)", "last test day", bank.dates[sp["test"]].max().date())
