"""Baselines, evaluated on exactly the same walk-forward folds and samples as MarketOracle.

* ``naive``  – random walk: tomorrow's close = today's close (r̂ = 0). The standard benchmark
               for daily prices; any model must beat it on MSE to be useful.
* ``mean``   – historical drift: r̂ = mean daily return of the training period.
* ``ridge``  – linear autoregression: Ridge regression on the same normalised 20-day x 14-feature
               window the neural nets see (flattened), predicting next-day O/H/L/C; alpha picked
               on the validation period.
* price-only LSTM / Transformer – the main baseline of the proposal ("price-only models",
               Kumari 2024 / Sahu 2023): the MarketOracle network without the news branch
               (``variant=price`` in run_experiments.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from .data.dataset import SampleBank
from .metrics import evaluate
from .train import fold_split, prediction_frame, save_run

BASELINES = ["naive", "mean", "ridge", "ridge_news"]
# ridge_news: the same Ridge with the per-day FinBERT tone and headline count added (price+news, linear)


def _flat(x: np.ndarray, idx: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    x = np.clip((x[idx] - mu) / sd, -5, 5)
    return x.reshape(len(idx), -1)


def run_baseline(kind: str, cfg: dict, bank: SampleBank, fold: dict, out_dir: Path | None = None,
                 verbose: bool = True) -> dict:
    t0 = time.time()
    split = fold_split(bank, fold, cfg["evaluation"]["val_months"])
    tr, va, te = split["train"], split["val"], split["test"]
    info = {}
    if kind == "naive":
        pred = np.zeros(len(te), np.float32)
    elif kind == "mean":
        pred = np.full(len(te), bank.y[tr].mean(), np.float32)
    elif kind in ("ridge", "ridge_news"):
        X = bank.x
        if kind == "ridge_news":
            from .pipeline import load_news_features
            from .data.dataset import tone_features
            tone = np.asarray(load_news_features(cfg)[1])
            X = np.concatenate([X, tone_features(bank, tone[:, 1] - tone[:, 2])], -1)
        last = X[tr, -1]
        mu, sd = last.mean(0), last.std(0) + 1e-8
        Xtr, Xva, Xte = (_flat(X, i, mu, sd) for i in (tr, va, te))
        candle = np.isfinite(bank.y_ohlc[:, :3]).any()             # False in data.decision=open (close only)
        Y = bank.y_ohlc if candle else bank.y[:, None]
        ok = np.isfinite(Y[tr]).all(1)                               # rows with a full candle
        best = (np.inf, None)
        for alpha in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]:
            m = Ridge(alpha=alpha).fit(Xtr[ok], Y[tr][ok])
            mse = float(np.mean((m.predict(Xva).reshape(len(va), -1)[:, -1] - bank.y[va]) ** 2))
            if mse < best[0]:
                best = (mse, alpha)
        info["alpha"] = best[1]
        p = Ridge(alpha=best[1]).fit(Xtr[ok], Y[tr][ok]).predict(Xte).reshape(len(te), -1).astype(np.float32)
        if candle:
            o, c = p[:, 0], p[:, 3]
            p[:, 1] = np.maximum(p[:, 1], np.maximum(o, c))           # make the candle valid
            p[:, 2] = np.minimum(p[:, 2], np.minimum(o, c))
        else:
            p = p[:, 0]
        pred = p
    else:
        raise ValueError(kind)

    df = prediction_frame(bank, te, pred)
    metrics = evaluate(df, cfg["evaluation"].get("trading_cost_bps", 0))
    metrics.update(fold=fold["name"], seconds=round(time.time() - t0, 1), n_train=len(tr), n_val=len(va), **info)
    if verbose:
        print(f"  [{fold['name']}] {kind}: mse={metrics['mse']:.3e} DA={metrics['da']:.3f} "
              f"SharpeLS={metrics['sharpe_ls']:.2f} {info}")
    if out_dir is not None:
        save_run(out_dir, df, metrics)
    return {"metrics": metrics, "pred": df}
