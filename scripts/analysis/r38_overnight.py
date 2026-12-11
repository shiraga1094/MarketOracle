"""Evaluate pre-open TAIFEX and Nasdaq signals on MarketOracle's six folds."""
from pathlib import Path
import argparse
import csv

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from r37_local_ridge import ALPHAS, design, fold_split, local_inputs, score


def night_return(folder):
    """Align the night close with the preceding regular close of the same contract."""
    records = []
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 7 or row[1].strip() != "TX":
                    continue
                month = row[2].strip()
                session = next((cell.strip() for cell in row if cell.strip() in {"一般", "盤後"}), "")
                if len(month) == 6 and month.isdigit() and session:
                    records.append((row[0], month, row[6], session))
    if not records:
        raise ValueError(f"No TX day/night observations in {folder}")
    tx = pd.DataFrame(records, columns=["date", "month", "close", "session"])
    tx["date"] = pd.to_datetime(tx["date"])
    tx["close"] = pd.to_numeric(tx["close"].str.replace(",", ""), errors="coerce")
    tx = tx[tx["close"] > 0]
    regular = tx[tx["session"] == "一般"].pivot(index="date", columns="month", values="close")
    night = tx[tx["session"] == "盤後"].pivot(index="date", columns="month", values="close")
    relative = np.log(night / regular.shift().reindex(night.index))
    # Choose the nearest month with both closes. Pairing first avoids rollover jumps.
    return relative.sort_index(axis=1).bfill(axis=1).iloc[:, 0]


def nasdaq_overnight(path, days):
    nasdaq = pd.read_csv(path, parse_dates=["observation_date"]).set_index("observation_date")
    prices = pd.to_numeric(nasdaq["NASDAQCOM"], errors="coerce").dropna().sort_index()
    # On Taipei date d, only New York closes dated strictly before d are available.
    prior_close = prices.reindex(days - pd.Timedelta(days=1), method="ffill")
    return pd.Series(np.log(prior_close.to_numpy()), index=days).diff()


def evaluate(bank, evaluation, models):
    rows = []
    predictions = {}
    for fold in evaluation["folds"]:
        split = fold_split(bank, fold, evaluation["val_months"])
        tr, va, te = (split[key] for key in ("train", "val", "test"))
        for name, raw in models.items():
            x = design(raw, None, tr)
            candidates = [Ridge(alpha=a * len(tr) / 100, solver="lsqr").fit(x[tr], bank.y[tr])
                          for a in ALPHAS]
            best = min(range(len(ALPHAS)), key=lambda i: np.mean(
                (bank.y[va] - candidates[i].predict(x[va])) ** 2))
            model = candidates[best]
            for kind, ids in (("val", va), ("test", te)):
                pred = model.predict(x[ids])
                rows.append({"model": name, "fold": fold["name"], "split": kind,
                             "alpha_per_100": ALPHAS[best], **score(bank, ids, pred)})
            predictions.setdefault(name, []).append((te, pred))
    for name, folds in predictions.items():
        ids, values = map(np.concatenate, zip(*folds))
        rows.append({"model": name, "fold": "pooled", "split": "test",
                     **score(bank, ids, values)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True,
                        help="Local public-data root with taifex/TX and fred/NASDAQCOM.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    days = bank.panel.dates
    tx = night_return(args.public / "taifex/TX").reindex(days)
    us = nasdaq_overnight(args.public / "fred/NASDAQCOM.csv", days)
    # Each feature row uses the night just before the target session t+1.
    overnight = pd.DataFrame({"tx": tx, "nasdaq": us}).iloc[bank.t_idx + 1]
    print("Coverage on forecast rows:", overnight.notna().mean().to_dict(), flush=True)
    stocks = pd.get_dummies(bank.stocks).to_numpy(dtype=float)
    tx, us = overnight.fillna(0.0).to_numpy().T
    missing = overnight.isna().to_numpy(dtype=float)
    models = {
        "price_close": price,
        "price_nasdaq": np.column_stack((price, us, missing[:, 1])),
        "price_tx": np.column_stack((price, tx, missing[:, 0])),
        "price_tx_nasdaq": np.column_stack((price, tx, us, missing)),
        "price_tx_nasdaq_stock": np.column_stack((price, tx, us, missing,
                                                 stocks * tx[:, None])),
    }
    results = evaluate(bank, cfg["evaluation"], models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False, float_format="%.8g")
    print(results.query("fold == 'pooled'").to_string(index=False))
    print(results.query("split == 'val'").groupby("model")["mse_ratio_pct"].mean())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
