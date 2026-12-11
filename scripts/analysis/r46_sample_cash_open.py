"""Build a fixed every-fifth-session sample of public cash opening prices."""
import argparse
import gzip
import json
from pathlib import Path
import time

import pandas as pd

from r40_fetch_holdout import fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path)
    source.add_argument("--train-index", type=Path, help="Original local TWSE index cache (2023)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.predictions:
        forecasts = pd.read_csv(args.predictions, usecols=["date"], parse_dates=["date"])
        days = pd.DatetimeIndex(forecasts["date"].unique()).sort_values()
        # Last test decision (Nov 5) has Nov 6 as its target.
        target = pd.Series(days[1:].append(pd.DatetimeIndex(["2026-11-06"])), index=days)
    else:
        days = []
        for path in sorted(args.train_index.glob("2023*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if any(row[0] == "發行量加權股價指數"
                   for table in data.get("tables", []) for row in table.get("data") or [] if row):
                days.append(pd.Timestamp(path.stem))
        target = pd.Series(days[1:], index=days[:-1])
    # Every fifth consecutive decision date, determined by the calendar alone.
    sample = target.iloc[::5]
    args.out.mkdir(parents=True, exist_ok=True)
    sample.rename("target").rename_axis("date").to_csv(args.out / "schedule.csv")
    print(f"Planned {len(sample)} target sessions", flush=True)
    for i, day in enumerate(sample):
        key = f"{day:%Y%m%d}"
        path = args.out / f"{key}.json.gz"
        if path.exists():
            continue
        url = ("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
               f"?date={key}&type=ALLBUT0999&response=json")
        raw = fetch(url)
        payload = json.loads(raw)
        if payload.get("stat") != "OK":
            raise ValueError(f"Sample date {key} did not return a market report")
        path.write_bytes(gzip.compress(raw))
        if i % 10 == 0:
            print("Downloaded through", key, flush=True)
        time.sleep(3)
    print("Cash open sample complete", flush=True)


if __name__ == "__main__":
    main()
