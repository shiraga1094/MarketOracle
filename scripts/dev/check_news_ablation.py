"""Check publication cutoffs and matched cohorts for the news evidence reports."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from r40_news_features import build_features
from marketoracle.pipeline import shift_hour_rounded


def timing():
    dates = pd.DatetimeIndex(["2026-11-05", "2026-11-06", "2026-11-09"])
    bank = SimpleNamespace(panel=SimpleNamespace(dates=dates),
                           t_idx=np.array([0, 0, 1, 1]),
                           stocks=np.array(["2330", "2317", "2330", "2317"]))
    universe = pd.DataFrame({"stock_name": ["台積電", "鴻海"],
                             "industry_category": ["測試產業", "測試產業"]},
                            index=["2330", "2317"])
    rows = [
        ("2330", "2026-11-05 13:29", "收盤前標題", 0),
        ("2330", "2026-11-05 13:31", "收盤後標題", 1),
        ("2330", "2026-11-06 08:44", "期貨開盤前", 2),
        ("2330", "2026-11-06 08:59", "現貨開盤前", 3),
        ("2330", "2026-11-06 09:01", "現貨開盤後", 4),
        ("2330", "2026-11-06 08:00", "不明整點時間", 5),
        ("2317", "2026-11-05 14:33", "同業公司標題", 6),
        ("2317", "2026-11-05 15:01", "收盤後標題", 1),
        ("2330", "2026-11-09 09:01", "後續交易日的未來標題", 7),
    ]
    news = pd.DataFrame(rows, columns=["stock_id", "ts", "title", "text_id"])
    news["ts"] = pd.to_datetime(news["ts"])
    news = shift_hour_rounded(news)
    vectors = np.arange(8, dtype=float)[:, None]
    full = build_features(bank, news, universe, vectors, "next_open")
    early = build_features(bank, news, universe, vectors, "next_open", open_time="08:45")
    close = build_features(bank, news, universe, vectors, "close")
    np.testing.assert_allclose(np.expm1(full["own"][:, 1]), [3, 2, 1, 0], atol=1e-6)
    np.testing.assert_allclose(np.expm1(early["own"][:, 1]), [2, 2, 1, 0], atol=1e-6)
    np.testing.assert_allclose(np.expm1(close["own"][0, 1]), 1, atol=1e-6)
    np.testing.assert_allclose(np.expm1(full["peer"][0, 1]), 1, atol=1e-6)
    past_only = news[news["text_id"] != 7].reset_index(drop=True)
    rebuilt = build_features(bank, past_only, universe, vectors, "next_open")
    for source in full:
        np.testing.assert_array_equal(full[source], rebuilt[source])


def cohorts():
    split = pd.read_csv(ROOT / "results/splits.csv").set_index("fold")
    for run, field in (("r40_lexical", "n"), ("r40_finbert", "n"),
                       ("r42_strong_controls", "n"), ("r45_direction_offset", "n")):
        report = pd.read_csv(ROOT / "reports" / "analysis" / run / "folds.csv")
        for kind, key in (("val", "validation_samples"), ("test", "test_samples")):
            sample = report.query("split == @kind")
            np.testing.assert_array_equal(sample[field], sample["fold"].map(split[key]))
    totals = ROOT / "reports" / "analysis"
    original = pd.read_csv(totals / "r39_preopen.csv").query("fold == 'pooled'")
    historical = pd.read_csv(totals / "r40_finbert" / "pooled.csv")
    strong = pd.read_csv(totals / "r42_strong_controls" / "pooled.csv")
    a = original.query("model == 'open_compact_logistic'")["da_pct"].iloc[0]
    b = historical.query("variant == 'open_base' and kind == 'direction'")["test_da_pct"].iloc[0]
    np.testing.assert_allclose(a, b, atol=1e-6)
    a = original.query("model == 'open_stock_ridge'")["mse_x1e4"].iloc[0]
    b = strong.query("variant == 'strong_base'")["mse_x1e4"].iloc[0]
    np.testing.assert_allclose(a, b, atol=1e-5)


if __name__ == "__main__":
    timing()
    cohorts()
    print("Causal headline-cutoff, peer de-duplication, original cohort and r39 parity checks passed.")
