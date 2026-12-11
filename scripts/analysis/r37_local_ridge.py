"""Walk-forward ridge probe using local prices and timestamped headline text."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from marketoracle.config import load_config, resolve
from marketoracle.data.dataset import build_panel, build_samples, news_cutoffs, fold_split
from marketoracle.data.news import MARKET_ID, NewsIndex, load_news
from marketoracle.data.prices import load_prices, load_universe
from marketoracle.metrics import directional_accuracy, diebold_mariano
from marketoracle.pipeline import shift_hour_rounded

CONFIG = ROOT / "configs/experiments/r26_peers_only/r26.yaml"
ALPHAS = (0.3, 1.0, 3.0, 10.0)
TERMS = (
    "美股|華爾街|道瓊|那斯達克|費半|標普|ADR",
    "上漲|收高|大漲|漲逾|強漲|走揚|反彈",
    "下跌|收低|大跌|跌逾|重挫|走低|回落",
    "漲停|攻頂", "跌停", "營收|財報|EPS", "法說|財測",
    "目標價|評等", "買超|加碼", "賣超|減碼",
)


def document_features(bank, news, cutoff, ids, limit):
    """Build recency-weighted bags and activity counts from public headlines."""
    days = bank.panel.dates
    ends = news_cutoffs(days, mode=cutoff)
    starts = news_cutoffs(days, mode="close")
    index = NewsIndex(news, np.arange(len(news)))
    market = ids is None
    requests = list(zip(bank.t_idx, ids)) if not market else [
        (t, MARKET_ID) for t in range(len(days))
    ]
    pointers, doc_ids, weights = [0], [], []
    for t, sid in requests:
        recent_ids, ts = index.window(sid, ends[t], 7 * 86400, limit)
        weight = np.exp2((ts - ends[t]) / (0.25 * 86400))
        if cutoff == "next_open":
            weight[ts <= starts[t]] *= 0.25
        doc_ids.extend(recent_ids)
        weights.extend(weight)
        pointers.append(len(doc_ids))
    aggregate = sparse.csr_matrix(
        (weights, doc_ids, pointers), shape=(len(requests), len(news))
    )
    titles = news["title"].str.replace(r"[0-9]+(?:\.[0-9]+)?", "0", regex=True)
    hashed = HashingVectorizer(
        analyzer="char", ngram_range=(2, 3), n_features=8192, norm="l2"
    ).transform(titles)
    # Add fixed phrase counts so common market and earnings cues can pool across wording.
    terms = np.column_stack([titles.str.contains(term).to_numpy() for term in TERMS])
    topics = np.column_stack((terms, terms[:, 0] & terms[:, 1], terms[:, 0] & terms[:, 2]))
    activity = np.asarray(aggregate.sum(axis=1)).ravel()
    normalized = aggregate.multiply(1 / np.maximum(activity, 0.5)[:, None]).tocsr()
    features = sparse.hstack(
        (normalized @ hashed, normalized @ topics, np.log1p(activity)[:, None]),
        format="csr",
    )
    return features[bank.t_idx] if market else features


def design(price, text, train):
    # Scale only price columns using training observations. Text is already normalized.
    scale = np.maximum(price[train].std(0), 1e-8)
    scaled = sparse.csr_matrix((price - price[train].mean(0)) / scale)
    return sparse.hstack((scaled, text), format="csr") if text is not None else scaled


def score(bank, rows, predictions):
    y = bank.y[rows].astype(np.float64)
    delta = (y - predictions) ** 2 - y ** 2
    daily = pd.Series(delta, index=bank.dates[rows]).groupby(level=0).mean()
    return {
        "n": len(y), "mse_x1e4": np.mean((y - predictions) ** 2) * 1e4,
        "zero_mse_x1e4": np.mean(y ** 2) * 1e4,
        "mse_ratio_pct": 100 * np.sum((y - predictions) ** 2) / np.sum(y ** 2),
        "da_pct": 100 * directional_accuracy(y, predictions),
        "dm_vs_zero_p": diebold_mariano(np.zeros(len(daily)), daily.to_numpy())[1],
    }


def local_inputs():
    cfg = load_config(CONFIG, ["data.price_source=local"])
    raw = resolve(cfg, "raw")
    panel = build_panel(*load_prices(cfg, raw, resolve(cfg, "processed")))
    data = cfg["data"]
    bank = build_samples(
        panel, NewsIndex(pd.DataFrame({"stock_id": [], "ts": []}), np.empty(0, int)),
        data["window"], data["news_days"], data["max_news"],
        start=cfg["evaluation"]["first_data_day"],
    )
    price = np.column_stack((bank.x[:, -1, :], bank.x[:, -2:-6:-1, 0],
                             bank.x[:, -2:-6:-1, 6])).astype(np.float64)
    prices = load_universe(raw).set_index("stock_id")["industry_category"]
    price = np.column_stack((price, pd.get_dummies(prices.reindex(bank.stocks)).to_numpy()))
    return cfg, bank, price


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg, bank, price = local_inputs()
    evaluation = cfg["evaluation"]
    raw = resolve(cfg, "raw")
    news = load_news(raw, bank.panel.stock_ids, include_market=True)
    features = {"price": None}
    for cutoff in ("close", "next_open"):
        dated = shift_hour_rounded(news) if cutoff == "next_open" else news
        own = document_features(bank, dated, cutoff, bank.stocks, 50)
        market = document_features(bank, dated, cutoff, None, 50)
        features[f"{cutoff}_own"] = own
        features[f"{cutoff}_own_market"] = sparse.hstack((own, market), format="csr")

    rows = []
    for name, text in features.items():
        all_test, all_pred = [], []
        for fold in evaluation["folds"]:
            split = fold_split(bank, fold, evaluation["val_months"])
            train, val, test = (split[k] for k in ("train", "val", "test"))
            x = design(price, text, train)
            candidates = [Ridge(alpha=a * len(train) / 100, solver="lsqr", tol=1e-6)
                          .fit(x[train], bank.y[train]) for a in ALPHAS]
            best = min(range(len(ALPHAS)), key=lambda i: np.mean(
                (bank.y[val] - candidates[i].predict(x[val])) ** 2))
            model = candidates[best]
            for split_name, ids in (("val", val), ("test", test)):
                predictions = model.predict(x[ids])
                rows.append({"model": name, "fold": fold["name"], "split": split_name,
                             "alpha_per_100": ALPHAS[best], **score(bank, ids, predictions)})
            all_test.append(test)
            all_pred.append(predictions)
        rows.append({"model": name, "fold": "pooled", "split": "test",
                     **score(bank, np.concatenate(all_test), np.concatenate(all_pred))})
    report = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out, index=False, float_format="%.8g")
    print(report.query("fold == 'pooled'").to_string(index=False))
    print(report.query("split == 'val'").groupby("model")["mse_ratio_pct"].mean())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
