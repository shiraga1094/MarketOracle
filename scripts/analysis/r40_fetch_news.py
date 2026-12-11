"""Cache public FinMind news for a fixed 12-stock fresh holdout."""
import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 27))
    args = parser.parse_args()

    volumes = {}
    for path in (args.raw / "news").glob("*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            volumes[path.stem] = sum(
                "2026-01-01" <= row["date"] < "2026-04-01"
                for row in csv.DictReader(handle)
            )
    stocks = sorted(volumes, key=lambda sid: (-volumes[sid], sid))[:12]
    print("Holdout stocks by 2026Q1 headline volume:", ", ".join(stocks), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "universe.json").write_text(json.dumps(stocks), encoding="utf-8")
    day = date(2026, 11, 6)
    end = args.end
    while day <= end:
        for sid in stocks + ["0050"]:
            path = args.out / f"{sid}-{day}.json"
            if path.exists():
                continue
            url = "https://api.finmindtrade.com/api/v4/data?" + urlencode({
                "dataset": "TaiwanStockNews", "data_id": sid, "start_date": day,
            })
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            for attempt in range(3):
                try:
                    with urlopen(req, timeout=20) as response:
                        payload = json.load(response)
                    if payload.get("msg") != "success":
                        raise ValueError(f"FinMind returned status {payload.get('status')}")
                    path.write_text(json.dumps(payload["data"], ensure_ascii=False), encoding="utf-8")
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(5)
            time.sleep(0.75)
        print("FinMind", day, flush=True)
        day += timedelta(days=1)


if __name__ == "__main__":
    main()
