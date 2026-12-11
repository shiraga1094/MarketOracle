"""Frozen news-vs-no-news comparison on public sessions after the original data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from r37_local_ridge import CONFIG, fold_split
from r38_overnight import nasdaq_overnight, night_return
from r39_preopen import opening_gap
from r40_news_ablation import bootstrap, fit_pair, paired_daily, prediction_frame
from r40_news_features import build_features, lexicon, tagged_news
from marketoracle.config import load_config, resolve
from marketoracle.data.dataset import build_panel, build_samples
from marketoracle.data.news import MARKET_ID, NewsIndex, clean_title
from marketoracle.data.prices import TAIEX_NAME, _adjusted_logret, _num, load_prices
from marketoracle.metrics import directional_accuracy

FIRST_TARGET = pd.Timestamp("2026-11-09")
LAST_TARGET = pd.Timestamp("2026-11-27")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extra_news(folder, universe, last=LAST_TARGET):
    missing = []
    records = []
    for day in pd.date_range("2026-11-06", last):
        for sid in universe + ["0050"]:
            path = folder / f"{sid}-{day:%Y-%m-%d}.json"
            if not path.exists():
                missing.append(path.name)
                continue
            records.extend((MARKET_ID if sid == "0050" else sid, item["date"],
                            item.get("source") or "", item["title"]) for item in read_json(path))
    if missing:
        raise ValueError(f"Missing {len(missing)} source-date files; first: {missing[0]}")
    news = pd.DataFrame(records, columns=["stock_id", "date", "source", "title"])
    utc = pd.to_datetime(news.pop("date"), utc=True, format="mixed", errors="coerce")
    local = utc.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    date_only = local == local.dt.normalize()
    news["ts"] = local.where(~date_only, local.dt.normalize() + pd.Timedelta(seconds=86399))
    news["title"] = [clean_title(title, source) for title, source in zip(news["title"], news["source"])]
    return news[news["ts"].notna() & (news["title"].str.len() >= 4)]


def extended_bank(cfg, public, universe, last=LAST_TARGET):
    raw = resolve(cfg, "raw")
    historical, index = load_prices(cfg, raw, resolve(cfg, "processed"))
    trade_rows, index_rows, event_rows = [], [], []
    for path in sorted((public / "cash").glob("*.json")):
        day = pd.Timestamp(path.stem)
        if day > last:
            continue
        record = read_json(path)
        if record["stat"] != "OK":
            continue
        tables = record["tables"]
        market_row = next(r for r in tables[0]["data"] if r[0] == TAIEX_NAME)
        index_rows.append((day, _num(market_row[1])))
        tab = next(t for t in tables if "證券代號" in t.get("fields", []))
        fields = tab["fields"]
        sid = fields.index("證券代號")
        wanted = [fields.index(key) for key in ("開盤價", "最高價", "最低價", "收盤價", "成交股數")]
        trade_rows.extend((day, r[sid], *(_num(r[i]) for i in wanted))
                          for r in tab["data"] if r[sid] in universe)
    recent = pd.DataFrame(trade_rows, columns=["date", "stock_id", "open", "high", "low", "close", "volume"])
    if recent.empty or recent["date"].max() != last:
        raise ValueError("Fresh cash prices did not reach the locked endpoint")
    for name in ("exright", "capital", "par"):
        record = read_json(public / "events" / f"{name}.json")
        if record.get("stat") != "OK":
            raise ValueError(f"Could not verify official corporate actions: {name}")
        fields = record["fields"]
        sid = fields.index("股票代號")
        day = fields.index("資料日期" if name == "exright" else "恢復買賣日期")
        ref = fields.index("除權息參考價" if name == "exright" else "恢復買賣參考價")
        for row in record.get("data") or []:
            if row[sid] in universe:
                y, m, d = row[day].replace("年", "/").replace("月", "/").replace("日", "").split("/")
                event_rows.append((row[sid], pd.Timestamp(int(y) + 1911, int(m), int(d)), _num(row[ref])))
    events = pd.DataFrame(event_rows, columns=["stock_id", "effective_date", "ref_price"])
    events = events.astype({"effective_date": "datetime64[ns]", "ref_price": float})
    if not events.empty and events["ref_price"].isna().any():
        raise ValueError("Missing adjustment reference in fresh targets")
    # Retain old rows on duplicate dates. This also keeps all original training labels.
    keys = ["date", "stock_id"]
    existing = historical[historical["close"].notna()]
    overlap = recent.merge(existing, on=keys, suffixes=("_new", "_old"))
    if not np.allclose(overlap["close_new"], overlap["close_old"], equal_nan=True):
        raise ValueError("Official close differs from original on overlap")
    patch = pd.concat((existing.loc[existing["stock_id"].isin(universe)].groupby("stock_id").tail(1),
                       recent), ignore_index=True).drop_duplicates(["date", "stock_id"])
    patch = patch.sort_values(["stock_id", "date"]).reset_index(drop=True)
    patch["logret"] = _adjusted_logret(patch, events)
    new_index = pd.MultiIndex.from_frame(patch[keys])
    old_index = pd.MultiIndex.from_frame(existing[keys])
    fresh = patch[~new_index.isin(old_index)]
    replacement = pd.MultiIndex.from_frame(fresh[keys])
    retained = historical[~pd.MultiIndex.from_frame(historical[keys]).isin(replacement)]
    prices = pd.concat((retained, fresh), ignore_index=True)
    levels = pd.concat((index[["date", "taiex"]], pd.DataFrame(index_rows, columns=["date", "taiex"])))
    levels = levels.drop_duplicates("date").sort_values("date")
    levels["taiex_logret"] = np.log(levels["taiex"]).diff()
    panel = build_panel(prices, levels, use_ohlcv=False)
    empty = NewsIndex(pd.DataFrame({"stock_id": [], "ts": []}), np.empty(0, int))
    bank = build_samples(panel, empty, cfg["data"]["window"], 0, 0,
                         start=cfg["evaluation"]["first_data_day"])
    intraday = recent.set_index(["date", "stock_id"])
    return bank, intraday


def controls(bank, old_public, fresh_public):
    days = bank.panel.dates
    signals = []
    for path in (old_public, fresh_public):
        folder = path / "taifex/TX"
        signals.append(pd.DataFrame({"night": night_return(folder), "open": opening_gap(folder),
                                     "nasdaq": nasdaq_overnight(path / "fred/NASDAQCOM.csv", days)}))
    old, new = [part.reindex(days) for part in signals]
    boundary = FIRST_TARGET
    # Every training/validation timestamp uses the original cache.
    overnight = pd.concat((old.loc[old.index < boundary], new.loc[new.index >= boundary]))
    overnight = overnight.iloc[bank.t_idx + 1]
    night = overnight["night"].fillna(0)
    opening = overnight["open"].fillna(night)
    return np.column_stack((opening, opening - night, overnight["nasdaq"].fillna(0),
                            bank.x[:, -1, 0], bank.x[:, -1, 6]))


def representation(titles, cached_path, last=LAST_TARGET):
    if cached_path is None:
        return lexicon(titles)
    cache = np.load(cached_path)
    old = pd.Index(cache["titles"])
    loc = old.get_indexer(titles)
    missing = loc < 0
    encoded = np.empty((len(titles), cache["vectors"].shape[1]), dtype=np.float32)
    encoded[~missing] = cache["vectors"][loc[~missing]]
    if missing.any():
        fresh_cache = cached_path.parent / ("fresh_headlines.npz" if last == LAST_TARGET
                                            else f"fresh_headlines_{last:%Y%m%d}.npz")
        if not fresh_cache.exists():
            from r40_encode_headlines import encode

            encode(titles[missing].reset_index(drop=True), fresh_cache, 256)
        fresh = np.load(fresh_cache)
        fresh_loc = pd.Index(fresh["titles"]).get_indexer(titles[missing])
        if (fresh_loc < 0).any():
            raise ValueError("Fresh encoding cache is stale")
        encoded[missing] = fresh["vectors"][fresh_loc]
    return np.column_stack((lexicon(titles), encoded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--representations", type=Path)
    parser.add_argument("--first-target", type=pd.Timestamp, default=FIRST_TARGET)
    parser.add_argument("--last-target", type=pd.Timestamp, default=LAST_TARGET)
    args = parser.parse_args()
    news_folder = args.fresh / "news_daily"
    stocks = read_json(news_folder / "universe.json")
    new_rows = extra_news(news_folder, stocks, args.last_target)
    cfg = load_config(CONFIG, ["data.price_source=local"])
    bank, intraday = extended_bank(cfg, args.fresh, stocks, args.last_target)
    train_fold = cfg["evaluation"]["folds"][-1]
    split = fold_split(bank, train_fold, cfg["evaluation"]["val_months"])
    tr, va = split["train"], split["val"]
    target = bank.panel.dates[bank.t_idx + 1]
    te = np.flatnonzero((target >= args.first_target) & (target <= args.last_target) & np.isin(bank.stocks, stocks))
    if not len(te) or len(te) != len(stocks) * target[te].nunique():
        raise ValueError("Fresh holdout is missing targeted stock-day labels")
    news, universe, titles = tagged_news(resolve(cfg, "raw"), new_rows)
    features = build_features(bank, news, universe, representation(titles, args.representations, args.last_target),
                              "next_open", use_peers=False)
    base = controls(bank, args.public, args.fresh)
    y = bank.y.astype(float)
    intra = np.log(intraday["close"] / intraday["open"]).reindex(
        pd.MultiIndex.from_arrays((target[te], bank.stocks[te]))).to_numpy()
    if not np.isfinite(intra).all():
        raise ValueError("Missing fresh cash open/close diagnostic")
    outputs = []
    for kind in ("direction", "return"):
        reference = None
        for name, extra in (("base", None), ("own", features["own"]),
                            ("own_market", np.column_stack((features["own"], features["market"])))):
            a, w, vp, tp = fit_pair(base, extra, y, tr, va, te, kind)
            pred = prediction_frame(bank, te, name, kind, "fresh", tp)
            if reference is None:
                reference = pred
            daily = paired_daily(pred, reference)
            da_ci, mse_ci = bootstrap(daily)
            outputs.append({
                "variant": name, "kind": kind, "n": len(te), "days": target[te].nunique(),
                "regularization": a, "news_scale": w,
                "val_da_pct": directional_accuracy(y[va], vp) * 100,
                "test_da_pct": directional_accuracy(y[te], tp) * 100,
                "test_mse_x1e4": np.mean((y[te] - tp) ** 2) * 1e4 if kind == "return" else np.nan,
                "open_to_close_da_pct": directional_accuracy(intra, tp) * 100,
                "da_gain_ci_lo": da_ci[0], "da_gain_ci_hi": da_ci[1],
                "mse_gain_ci_lo": mse_ci[0] if kind == "return" else np.nan,
                "mse_gain_ci_hi": mse_ci[1] if kind == "return" else np.nan,
            })
    result = pd.DataFrame(outputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, float_format="%.8g")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
