"""Build causal own-stock, peer and market headline features."""
import numpy as np
import pandas as pd
from scipy import sparse

from r37_local_ridge import ROOT
from marketoracle.data.dataset import news_cutoffs
from marketoracle.data.news import MARKET_ID, NewsIndex, load_news
from marketoracle.data.prices import load_universe
from marketoracle.pipeline import shift_hour_rounded

DAY = 86400
TERMS = (
    "上修|調升|優於預期|超預期|創新高|創高|轉盈|獲利成長|營收成長|買超|漲停|大漲|勁揚",
    "下修|調降|低於預期|不如預期|未達預期|創新低|轉虧|衰退|減產|賣超|跌停|大跌|重挫|虧損",
    "營收|財報|獲利|財測|EPS|法說|毛利|股利",
    "拿下|奪下|接單|訂單|簽約|出貨|量產|擴產|停工|供應鏈",
    "評等|目標價|外資|投信|法人|加碼|減碼",
    "美股|華爾街|標普|道瓊|那斯達克|費半|台股|大盤|ADR",
    "漲停|大漲|創新高|勁揚|收高",
    "跌停|大跌|創新低|重挫|收低",
)


def lexicon(titles):
    forms = [titles.str.contains(term).to_numpy() for term in TERMS]
    up, down = forms[:2]
    return np.column_stack(forms + [polarity & topic for topic in forms[2:6]
                                     for polarity in (up, down)]).astype(np.float32)


def tagged_news(raw, new_rows=None):
    universe = load_universe(raw).set_index("stock_id")
    news = load_news(raw, list(universe.index), include_market=True)
    if new_rows is not None:
        news = pd.concat((news, new_rows), ignore_index=True)
        news = news.sort_values(["stock_id", "ts"], kind="stable")
        news = news.drop_duplicates(["stock_id", "title"], keep="first")
    news = shift_hour_rounded(news).reset_index(drop=True)
    ids, titles = pd.factorize(news["title"], sort=False)
    return news.assign(text_id=ids), universe, pd.Series(titles)


def build_features(bank, news, universe, title_vectors, cutoff, use_peers=True, open_time="09:00"):
    panel = bank.panel
    ends = news_cutoffs(panel.dates, mode=cutoff, open_time=open_time)
    close = news_cutoffs(panel.dates, mode="close")
    days, stocks = bank.t_idx, bank.stocks
    stock_names = news["stock_id"].map(universe["stock_name"]).fillna("")
    tagged = np.fromiter((bool(name and name in title)
                          for name, title in zip(stock_names, news["title"])),
                         dtype=np.float32, count=len(news))
    own = news.assign(row_id=np.arange(len(news)))
    peers = own.assign(category=own["stock_id"].map(universe["industry_category"]))
    peers = peers[peers["category"].notna() & (peers["category"] != "其他")]
    peers = peers.sort_values("ts", kind="stable").drop_duplicates(["category", "title"], keep="first")
    peers = peers.assign(stock_id="category:" + peers["category"])
    lookup = pd.concat((own, peers), ignore_index=True) if use_peers else own
    lookup = lookup.sort_values(["stock_id", "ts"], kind="stable")
    index = NewsIndex(lookup, lookup["row_id"].to_numpy())
    category = universe["industry_category"].reindex(stocks).fillna("").to_numpy()
    news_stock, news_text = own["stock_id"].to_numpy(), own["text_id"].to_numpy()
    vectors = np.column_stack((title_vectors[news_text], tagged))

    def aggregate(requests, source):
        pointers, ids, weights = [0], [], []
        for t, sid, cat in requests:
            end = ends[t]
            start = close[t] if cutoff == "next_open" else end - DAY
            pool = f"category:{cat}" if source == "peer" else sid
            doc, ts = index.window(pool, end, int(end - start), 100 if source == "peer" else 50)
            if source == "peer":
                own_ids, _ = index.window(sid, end, int(end - start), 50)
                keep = (news_stock[doc] != sid) & ~np.isin(news_text[doc], news_text[own_ids])
                doc, ts = doc[keep][:30], ts[keep][:30]
            ids.extend(doc)
            weights.extend(np.exp2((ts - end) / (0.25 * DAY)))
            pointers.append(len(ids))
        matrix = sparse.csr_matrix((weights, ids, pointers), shape=(len(requests), len(own)))
        amount = np.asarray(matrix.sum(axis=1)).ravel()
        weighted = matrix.multiply(1 / np.maximum(amount, 0.5)[:, None]).tocsr()
        return np.column_stack((np.log1p(amount), np.log1p(np.diff(pointers)),
                                weighted @ vectors)).astype(np.float32)

    requests = list(zip(days, stocks, category))
    unique_days, back = np.unique(days, return_inverse=True)
    market = aggregate([(t, MARKET_ID, "") for t in unique_days], "market")
    features = {"own": aggregate(requests, "own"), "market": market[back]}
    if use_peers:
        features["peer"] = aggregate(requests, "peer")
    return features
