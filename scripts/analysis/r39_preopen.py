"""Test the TX regular-session opening price and a direction-trained classifier."""
import argparse
from pathlib import Path
import csv

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from r37_local_ridge import ALPHAS, design, fold_split, local_inputs, score
from r38_overnight import night_return, nasdaq_overnight
from marketoracle.metrics import directional_accuracy, diebold_mariano


def opening_gap(folder):
    """TX regular-session open over the prior regular close, on the same contract."""
    rows = []
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 7 or row[1].strip() != "TX" or "一般" not in row[7:]:
                    continue
                month = row[2].strip()
                if len(month) == 6 and month.isdigit():
                    rows.append((row[0], month, row[3], row[6]))
    tx = pd.DataFrame(rows, columns=["date", "month", "open", "close"])
    tx["date"] = pd.to_datetime(tx["date"])
    for col in ("open", "close"):
        value = pd.to_numeric(tx[col].str.replace(",", ""), errors="coerce")
        tx[col] = value.where(value > 0)
    first = tx.pivot(index="date", columns="month", values="open").sort_index(axis=1)
    previous = tx.pivot(index="date", columns="month", values="close").shift()
    # Use the nearest active month selected by the preceding close.
    front = previous.notna() & previous.notna().cumsum(axis=1).eq(1)
    return np.log(first / previous).where(front).sum(axis=1, min_count=1)


def run(bank, evaluation, designs):
    y = bank.y.astype(float)
    rows = []
    pooled = {}
    for fold in evaluation["folds"]:
        split = fold_split(bank, fold, evaluation["val_months"])
        tr, va, te = (split[key] for key in ("train", "val", "test"))
        direction_train = tr[y[tr] != 0]
        for name, (features, kind) in designs.items():
            x = design(features, None, tr)
            if kind == "ridge":
                models = [Ridge(alpha=a * len(tr) / 100, solver="lsqr").fit(x[tr], y[tr])
                          for a in ALPHAS]
                candidates = [(model.predict(x[va]), model.predict(x[te])) for model in models]
                best = min(candidates, key=lambda pair: np.mean((y[va] - pair[0]) ** 2))
            else:
                models = [
                    LogisticRegression(C=100 / (a * len(tr)), solver="lbfgs").fit(
                        x[direction_train], y[direction_train] > 0)
                    for a in ALPHAS
                ]
                candidates = [(model.decision_function(x[va]), model.decision_function(x[te]))
                              for model in models]
                best = max(candidates, key=lambda pair: directional_accuracy(y[va], pair[0]))
            for label, idx, pred in zip(("val", "test"), (va, te), best):
                rows.append({"model": name, "fold": fold["name"], "split": label,
                             **metrics(bank, idx, pred, kind)})
            pooled.setdefault(name, []).append((te, best[1]))
    baseline = np.concatenate([p for _, p in pooled["r38_tx"]])
    for name, folds in pooled.items():
        idx, pred = map(np.concatenate, zip(*folds))
        nonzero = y[idx] != 0
        observed = np.sign(y[idx][nonzero])
        baseline_hits = (np.sign(baseline[nonzero]) == observed).astype(float)
        hits = (np.sign(pred[nonzero]) == observed).astype(float)
        by_day = pd.Series(baseline_hits - hits, index=bank.dates[idx][nonzero]).groupby(level=0).mean()
        rows.append({"model": name, "fold": "pooled", "split": "test",
                     **metrics(bank, idx, pred, designs[name][1]),
                     "da_p_vs_r38_tx": diebold_mariano(np.zeros(len(by_day)), by_day.to_numpy(), h=5)[1]
                     if name != "r38_tx" else np.nan})
    return pd.DataFrame(rows)


def metrics(bank, idx, pred, kind):
    if kind == "ridge":
        return score(bank, idx, pred)
    return {"n": len(idx), "da_pct": 100 * directional_accuracy(bank.y[idx], pred)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    days = bank.panel.dates
    folder = args.public / "taifex/TX"
    signals = pd.DataFrame({
        "night": night_return(folder).reindex(days),
        "open": opening_gap(folder).reindex(days),
        "nasdaq": nasdaq_overnight(args.public / "fred/NASDAQCOM.csv", days),
    }).iloc[bank.t_idx + 1]
    print("Coverage", signals.notna().mean().to_dict(), flush=True)
    # Missing futures open falls back to the earlier known night close.
    night = signals["night"].fillna(0).to_numpy()
    opening = signals["open"].fillna(signals["night"]).fillna(0).to_numpy()
    us = signals["nasdaq"].fillna(0).to_numpy()
    overnight = np.column_stack((price, night, signals["night"].isna()))
    update = np.column_stack((price, opening, opening - night, us, signals["open"].isna()))
    stock = pd.get_dummies(bank.stocks).to_numpy(dtype=float)
    full = np.column_stack((update, stock * opening[:, None]))
    compact = np.column_stack((opening, opening - night, us, price[:, 0], price[:, 6]))
    designs = {
        "r38_tx": (overnight, "ridge"),
        "open_ridge": (update, "ridge"),
        "open_stock_ridge": (full, "ridge"),
        "night_logistic": (overnight, "logistic"),
        "open_logistic": (update, "logistic"),
        "open_compact_logistic": (compact, "logistic"),
    }
    results = run(bank, cfg["evaluation"], designs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False, float_format="%.8g")
    print(results.query("fold == 'pooled'").to_string(index=False))
    print(results.query("split == 'val'").groupby("model")[["da_pct", "mse_ratio_pct"]].mean())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
