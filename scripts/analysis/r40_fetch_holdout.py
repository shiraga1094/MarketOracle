"""Cache official market reports for the frozen post-November holdout."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def fetch(url, data=None):
    for i in range(3):
        try:
            req = Request(url, data=urlencode(data).encode() if data else None,
                          headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(req, timeout=25) as response:
                return response.read()
        except (OSError, TimeoutError):
            if i == 2:
                raise
            time.sleep(3 * (i + 1))


def write_if_missing(path, fetch_data):
    if not path.exists():
        content = fetch_data()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def cash(out, start, end):
    day = start
    while day <= end:
        if day.weekday() < 5:
            key = f"{day:%Y%m%d}"
            url = ("https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
                   f"?date={key}&type=ALLBUT0999&response=json")

            def get_report():
                raw = fetch(url)
                info = json.loads(raw)
                if info.get("stat") != "OK" and "沒有符合條件" not in str(info.get("stat")):
                    raise ValueError(f"TWSE {key}: {info.get('stat')}")
                time.sleep(3)
                return raw

            write_if_missing(out / "cash" / f"{key}.json", get_report)
            print("TWSE", key, flush=True)
        day += timedelta(days=1)


def related(out):
    for month, start, end in (("202611", "2026/11/01", "2026/11/30"),
                              ("202612", "2026/12/01", "2026/12/10")):
        def get_tx():
            raw = fetch("https://www.taifex.com.tw/cht/3/futDataDown", {
                "down_type": 1, "commodity_id": "TX", "queryStartDate": start,
                "queryEndDate": end,
            })
            content = raw.decode("big5", errors="replace")
            if not content.startswith(("交易日期", "日期")):
                raise ValueError("TAIFEX response did not contain the daily report")
            return content.encode()
        write_if_missing(out / "taifex/TX" / f"{month}.csv", get_tx)
        print("TAIFEX", month, flush=True)
    write_if_missing(out / "fred/NASDAQCOM.csv", lambda: fetch(
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NASDAQCOM&cosd=2026-10-20&coed=2026-12-10"))
    print("FRED Nasdaq", flush=True)


def corporate(out):
    root = "https://www.twse.com.tw/rwd/zh"
    for name, endpoint in (("exright", "exRight/TWT49U"),
                           ("capital", "reducation/TWTAUU"), ("par", "change/TWTB8U")):
        url = (f"{root}/{endpoint}?startDate=20261106&endDate=20261210&response=json")
        write_if_missing(out / "events" / f"{name}.json", lambda: fetch(url))
        print("TWSE", name, flush=True)
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("group", choices=("cash", "related", "corporate"))
    args = parser.parse_args()
    if args.group == "cash":
        cash(args.out, date(2026, 11, 6), date(2026, 12, 10))
    elif args.group == "related":
        related(args.out)
    else:
        corporate(args.out)


if __name__ == "__main__":
    main()
