"""Evaluation metrics: MSE, Directional Accuracy, Sharpe ratio (+ price error, IC, DM test).

Predictions are a DataFrame with columns ``date, stock_id, y, yhat, close_t, close_t1`` where
``y``/``yhat`` are next-day log returns. Predicted next-day price = ``close_t * exp(yhat)``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def daily_portfolio(pred: pd.DataFrame, mode: str = "long_short", cost_bps: float = 0.0) -> pd.Series:
    """Equal-weight daily strategy return.

    long_short: weight sign(yhat)/N per stock;  long_only: hold the stocks with yhat > 0 equally;
    buy_hold: hold all stocks equally (benchmark, ignores predictions).
    """
    p = pred.copy()
    simple = np.expm1(p["y"].to_numpy())
    if mode == "long_short":
        w = np.sign(p["yhat"].to_numpy())
        p["w"] = w / p.groupby("date")["y"].transform("size").to_numpy()
    elif mode == "long_only":
        w = (p["yhat"].to_numpy() > 0).astype(float)
        n_long = pd.Series(w, index=p.index).groupby(p["date"]).transform("sum").to_numpy()
        p["w"] = np.divide(w, n_long, out=np.zeros_like(w), where=n_long > 0)
    elif mode == "buy_hold":
        p["w"] = 1.0 / p.groupby("date")["y"].transform("size").to_numpy()
    else:
        raise ValueError(mode)
    p["pnl"] = p["w"] * simple
    ret = p.groupby("date")["pnl"].sum()
    if cost_bps:
        w = p.pivot_table(index="date", columns="stock_id", values="w", fill_value=0.0).sort_index()
        turnover = w.diff().abs().sum(1).fillna(w.abs().sum(1))
        ret = ret - turnover.reindex(ret.index).fillna(0) * cost_bps / 1e4
    return ret.sort_index()


def sharpe(daily: pd.Series) -> float:
    sd = daily.std(ddof=1)
    return float(daily.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def directional_accuracy(y: np.ndarray, yhat: np.ndarray) -> float:
    if not np.any(yhat):
        return float("nan")          # a constant zero forecast has no direction
    nz = y != 0
    return float((np.sign(y[nz]) == np.sign(yhat[nz])).mean())


def mean_ic(pred: pd.DataFrame) -> float:
    """Average daily cross-sectional Spearman correlation between yhat and y."""
    ics = [stats.spearmanr(g["yhat"], g["y"]).statistic for _, g in pred.groupby("date") if len(g) > 4 and g["yhat"].nunique() > 1]
    ics = [v for v in ics if np.isfinite(v)]
    return float(np.mean(ics)) if ics else float("nan")


def evaluate(pred: pd.DataFrame, cost_bps: float = 0.0) -> dict:
    y, yhat = pred["y"].to_numpy(), pred["yhat"].to_numpy()
    price_hat = pred["close_t"].to_numpy() * np.exp(yhat)
    price = pred["close_t1"].to_numpy()
    return {
        "n": len(pred),
        "mse": float(np.mean((y - yhat) ** 2)),
        "mse_zero": float(np.mean(y ** 2)),          # random-walk benchmark (tomorrow = today)
        "r2_oos": float(1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2)),
        "mae": float(np.mean(np.abs(y - yhat))),
        "price_rmse": float(np.sqrt(np.mean((price - price_hat) ** 2))),
        "price_mape": float(np.mean(np.abs(price - price_hat) / price)),
        "da": directional_accuracy(y, yhat),
        "ic": mean_ic(pred),
        "sharpe_ls": sharpe(daily_portfolio(pred, "long_short", cost_bps)),
        "sharpe_long": sharpe(daily_portfolio(pred, "long_only", cost_bps)),
        "sharpe_buyhold": sharpe(daily_portfolio(pred, "buy_hold")),
    }


def diebold_mariano(loss1: np.ndarray, loss2: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM test on the loss differential d = loss1 - loss2 (e.g. daily cross-sectional MSE).

    Positive statistic => model 2 has lower loss. Returns (statistic, one-sided p-value for
    H1: model 2 is better). ``h`` = number of autocovariance lags (h-step forecasts).
    """
    d = np.asarray(loss1, float) - np.asarray(loss2, float)
    T = len(d)
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / T
    stat = dbar / np.sqrt(var) if var > 0 else float("nan")
    return float(stat), float(1 - stats.norm.cdf(stat))
