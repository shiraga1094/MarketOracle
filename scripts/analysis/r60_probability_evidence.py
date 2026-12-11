"""Compare probability forecasts on paired test dates, beyond hard direction accuracy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from r40_news_ablation import bootstrap


def metrics(data, variant, reference):
    a = data.query("variant == @variant").reset_index(drop=True)
    b = data.query("variant == @reference").reset_index(drop=True)
    if not a[["date", "stock", "fold"]].equals(b[["date", "stock", "fold"]]):
        raise ValueError("Forecasts are not matched")
    z = (a["y"] > 0).to_numpy(dtype=float)
    model = a["prediction"].to_numpy()
    ref = b["prediction"].to_numpy()
    out = []
    objectives = {
        "logloss": lambda logits: np.logaddexp(0, logits) - z * logits,
        "brier": lambda logits: (expit(logits) - z) ** 2,
    }
    for name, loss in objectives.items():
        ours, baseline = loss(model), loss(ref)
        days = a[["fold", "date"]].assign(direction_gain=0, mse_gain=baseline - ours,
                                            ref_sse=baseline, nz=1)
        days = days.groupby(["fold", "date"]).sum()
        _, ci = bootstrap(days)
        out.append({"variant": variant, "reference": reference, "loss": name,
                    "n": len(z), "days": len(days), "loss_news": ours.mean(),
                    "loss_reference": baseline.mean(), "gain_pct": 100 * (1 - ours.sum() / baseline.sum()),
                    "ci_lo": ci[0], "ci_hi": ci[1]})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    all_rows = pd.read_csv(args.predictions, dtype={"stock": str}, parse_dates=["date"])
    data = all_rows.query("kind == 'direction' and y != 0")
    comparisons = (
        ("open_cash_news", "open_cash_base"),
        ("open_own", "open_base"),
        ("open_own_peer", "open_base"),
        ("open_own_market", "open_base"),
        ("open_shuffled_own", "open_base"),
        ("open_own", "open_shuffled_own"),
        ("open_own", "open_activity"),
    )
    results = pd.DataFrame([r for pair in comparisons for r in metrics(data, *pair)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False, float_format="%.8g")
    print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
