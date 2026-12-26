"""Train / evaluate one MarketOracle model on one walk-forward fold.

All samples live on the GPU as tensors (~50k samples), so batching is plain indexing.
Feature normalisation and target scaling use training-split statistics only.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data.dataset import SampleBank, tone_features
from .metrics import evaluate
from .models.oracle import MarketOracle


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fold_split(bank: SampleBank, fold: dict, val_months: int) -> dict[str, np.ndarray]:
    dates = bank.dates
    test_start, test_end = pd.Timestamp(fold["test_start"]), pd.Timestamp(fold["test_end"])
    val_start = test_start - pd.DateOffset(months=val_months)
    test = np.flatnonzero((dates >= test_start) & (dates <= test_end))
    val = np.flatnonzero((dates >= val_start) & (dates < test_start))
    # Purge the last training day: its target (t+1 return) falls inside the validation period.
    train_days = dates[dates < val_start].unique().sort_values()
    train = np.flatnonzero(dates < train_days[-1]) if len(train_days) else np.empty(0, int)
    # Validation targets must not reach into the test period either.
    val_days = dates[val].unique().sort_values()
    if len(val_days):
        val = val[dates[val] < val_days[-1]]
    return {"train": train, "val": val, "test": test}


class GpuData:
    def __init__(self, bank: SampleBank, news_feats: np.ndarray | None, device: str,
                 y_offset: np.ndarray | None = None, use_stock: bool = False, extra_x: np.ndarray | None = None,
                 aux: bool = False):
        self.device = device
        t = lambda a, dt=None: torch.as_tensor(np.array(a), device=device, dtype=dt)
        x = bank.x if extra_x is None else np.concatenate([bank.x, extra_x], -1)
        self.x = t(x, torch.float32)
        self.aux = None
        if aux:  # per window day: return of the stock over the market (+ opening gap on the last day in open mode)
            fn = bank.panel.feat_names
            a = bank.x[:, :, fn.index("excess_ret1")].copy()
            if "open_gap" in fn:
                a[:, -1] += bank.x[:, -1, fn.index("open_gap")]
            self.aux = t(np.nan_to_num(a), torch.float32)
            self.aux_sd = 1.0
        y4 = bank.y_ohlc if y_offset is None else bank.y_ohlc - y_offset[:, None]  # e.g. excess over market
        self.stock = t(bank.s_idx, torch.long) if use_stock else None
        self.day = t(bank.t_idx, torch.long)
        self.y4 = t(np.nan_to_num(y4), torch.float32)          # [S,4] open, high, low, close
        self.m4 = t(np.isfinite(y4), torch.bool)
        self.ids = t(bank.news_ids, torch.long)
        self.age = t(bank.news_age, torch.long)
        self.pos = t(bank.news_pos, torch.long)
        self.news = None if news_feats is None else t(np.asarray(news_feats), torch.float16)
        self.mu = self.sd = None
        self.y_sd = 1.0

    def fit_scaler(self, idx: np.ndarray) -> None:
        i = torch.as_tensor(idx, device=self.device)
        last = self.x[i, -1]                                    # one row per sample
        self.mu = last.mean(0)
        self.sd = last.std(0).clamp(min=1e-8)
        self.y_sd = float(self.y4[i, 3].std())                  # one scale for all four log-prices
        if self.aux is not None:
            self.aux_sd = float(self.aux[i].std())

    def batch(self, idx: torch.Tensor, news_dropout: float = 0.0):
        x = ((self.x[idx] - self.mu) / self.sd).clamp(-5, 5)
        out = {"x": x, "day": self.day[idx]}
        if self.stock is not None:
            out["stock"] = self.stock[idx]
        if self.news is not None:
            ids = self.ids[idx]
            mask = ids >= 0
            if news_dropout > 0:
                mask = mask & (torch.rand(mask.shape, device=self.device) > news_dropout)
            out.update(news_emb=self.news[ids.clamp(min=0)].float(), news_mask=mask,
                       news_age=self.age[idx], news_pos=self.pos[idx])
        return out, self.y4[idx] / self.y_sd, self.m4[idx]


def _elem_loss(err: torch.Tensor, kind: str, delta: float) -> torch.Tensor:
    if kind == "mse":
        return err ** 2
    if kind == "huber":  # quadratic near 0, linear in the tails (returns are fat-tailed); x2 so huber ~ mse near 0
        a = err.abs()
        return torch.where(a <= delta, err ** 2, 2 * delta * a - delta ** 2)
    raise ValueError(kind)


def compute_loss(pred: torch.Tensor, y4: torch.Tensor, m4: torch.Tensor, ohl_weight: float,
                 kind: str = "mse", delta: float = 1.0) -> torch.Tensor:
    """Loss on the (scaled) close log return; with an OHLC head + weight x masked loss on open/high/low."""
    if pred.dim() == 1:
        return _elem_loss(pred - y4[:, 3], kind, delta).mean()
    close = _elem_loss(pred[:, 3] - y4[:, 3], kind, delta).mean()
    m = m4[:, :3].float()
    ohl = (_elem_loss(pred[:, :3] - y4[:, :3], kind, delta) * m).sum() / m.sum().clamp(min=1)
    return close + ohl_weight * ohl


def aux_loss(model: nn.Module, data: "GpuData", inp: dict, bidx: torch.Tensor) -> torch.Tensor:
    """News-return alignment: every headline predicts the (scaled) return of the day it became public."""
    a = data.aux[bidx] / data.aux_sd                                  # [B, W]
    tgt = a.gather(1, inp["news_pos"])                                # [B, K]
    m = inp["news_mask"].float()
    return (((model.aux_out - tgt) ** 2) * m).sum() / m.sum().clamp(min=1)


def news_extra_x(cfg: dict, bank: SampleBank) -> np.ndarray | None:
    """Optional explicit news features appended to the price features (model.tone_features)."""
    m = cfg["model"]
    # tone_for_price: price-only control that receives the same tone features (no news branch)
    if not (m.get("tone_features") and (m["use_news"] or m.get("tone_for_price"))):
        return None
    from .pipeline import load_news_features
    tone = np.asarray(load_news_features(cfg)[1])
    return tone_features(bank, tone[:, 1] - tone[:, 2])


def rank_loss(pred: torch.Tensor, y: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
    """Pairwise ranking loss within each day (Feng et al. 2019, RSR): penalise pairs ordered wrongly."""
    same = day.unsqueeze(0) == day.unsqueeze(1)
    dp = pred.unsqueeze(0) - pred.unsqueeze(1)
    dy = y.unsqueeze(0) - y.unsqueeze(1)
    return (torch.relu(-dp * dy) * same).sum() / same.sum().clamp(min=1)


def daily_ic(pred: np.ndarray, y: np.ndarray, dates) -> float:
    """Mean daily Spearman rank correlation between forecast and realised return."""
    df = pd.DataFrame({"d": np.asarray(dates), "p": pred, "y": y})
    df["p"] = df.groupby("d").p.rank()
    df["y"] = df.groupby("d").y.rank()
    ic = df.groupby("d")[["p", "y"]].corr().unstack().iloc[:, 1]
    return float(ic.mean())


def day_batches(idx: torch.Tensor, t_idx: torch.Tensor, batch_size: int) -> list[torch.Tensor]:
    """Shuffle whole days and pack them into batches of about batch_size samples (for the rank loss)."""
    ids = idx.cpu().numpy()
    days = t_idx[idx].cpu().numpy()
    uniq = np.unique(days)
    rank = np.empty(uniq.max() + 1, np.int64)
    rank[np.random.permutation(uniq)] = np.arange(len(uniq))      # random day order
    order = np.argsort(rank[days], kind="stable")
    ids, d = ids[order], rank[days][order]
    starts = np.r_[0, np.flatnonzero(np.diff(d)) + 1, len(d)]
    out, s0 = [], 0
    for e in starts[1:]:
        if e - s0 >= batch_size or e == len(d):
            out.append(torch.as_tensor(ids[s0:e], device=idx.device)); s0 = e
    return out


def fit_calibration(pred: np.ndarray, target: np.ndarray, max_slope: float = 1.0) -> tuple[float, float]:
    """OLS y = a + b*pred on validation, slope clipped to [0, max_slope] (shrinkage towards the mean)."""
    v = np.var(pred)
    b = float(np.clip(np.cov(pred, target, bias=True)[0, 1] / v, 0.0, max_slope)) if v > 0 else 0.0
    a = float(np.mean(target) - b * np.mean(pred))
    return a, b


def apply_calibration(pred: np.ndarray, coefs: list[tuple[float, float]]) -> np.ndarray:
    if pred.ndim == 1:
        return coefs[0][0] + coefs[0][1] * pred
    out = np.stack([a + b * pred[:, j] for j, (a, b) in enumerate(coefs)], 1)
    o, c = out[:, 0], out[:, 3]
    out[:, 1] = np.maximum(out[:, 1], np.maximum(o, c))   # keep the candle valid
    out[:, 2] = np.minimum(out[:, 2], np.minimum(o, c))
    return out


def market_next(bank: SampleBank) -> np.ndarray:
    """TAIEX log return of t+1 per sample (target offset for train.excess_target)."""
    j = bank.panel.feat_names.index("mkt_ret1")
    return bank.panel.feats[bank.t_idx + 1, bank.s_idx, j].astype(np.float32)


MARKET_FEATURES = ["mkt_ret1", "mkt_ret5"]


def build_model(cfg: dict, n_features: int, news_dim: int, n_stocks: int = 0,
                feat_names: list[str] | None = None) -> MarketOracle:
    m = cfg["model"]
    midx = ([feat_names.index(f) for f in MARKET_FEATURES if f in feat_names]
            if m.get("market_gate") and feat_names else None)
    return MarketOracle(n_features=n_features, window=cfg["data"]["window"], news_dim=news_dim,
                        d_model=m["d_model"], n_heads=m["n_heads"], num_layers=m["num_layers"],
                        dropout=m["dropout"], backbone=m["backbone"], use_news=m["use_news"],
                        news_time_encoding=m["news_time_encoding"], causal_news=m["causal_news"],
                        max_age=cfg["data"]["news_days"], target=m.get("target", "close"),
                        n_stocks=n_stocks if m.get("stock_embedding") else 0,
                        news_aux=bool(m["use_news"] and cfg["train"].get("aux_weight", 0) > 0),
                        fusion=m.get("fusion", "concat"), cross_stock=bool(m.get("cross_stock")),
                        market_idx=midx, news_bottleneck=int(m.get("news_bottleneck", 0)))


def _day_chunks(idx: np.ndarray, data: "GpuData", bs: int) -> list[torch.Tensor]:
    """Consecutive chunks of about bs samples that never split a decision day (for cross_stock)."""
    t = data.day[torch.as_tensor(idx, device=data.device)].cpu().numpy() if len(idx) else np.empty(0)
    out, s0 = [], 0
    while s0 < len(idx):
        e = min(s0 + bs, len(idx))
        while e < len(idx) and t[e] == t[e - 1]:
            e += 1
        out.append(torch.as_tensor(idx[s0:e], device=data.device)); s0 = e
    return out


@torch.no_grad()
def evaluate_split(model: nn.Module, data: GpuData, idx: np.ndarray, ohl_weight: float = 1.0,
                   bs: int = 4096, kind: str = "mse", delta: float = 1.0) -> tuple[float, np.ndarray]:
    """(loss in training units, predictions in log-return units) with the model in eval mode."""
    model.eval()
    preds, tot = [], 0.0
    for b in _day_chunks(idx, data, bs):
        inp, y4, m4 = data.batch(b)
        p = model(**inp).float()
        tot += compute_loss(p, y4, m4, ohl_weight, kind, delta).item() * len(b)
        preds.append(p * data.y_sd)
    pred = torch.cat(preds).cpu().numpy() if preds else np.empty(0)
    return tot / max(len(idx), 1), pred


def predict(model: nn.Module, data: GpuData, idx: np.ndarray) -> np.ndarray:
    return evaluate_split(model, data, idx)[1]


def close_of(pred: np.ndarray) -> np.ndarray:
    return pred if pred.ndim == 1 else pred[:, 3]


def prediction_frame(bank: SampleBank, idx: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({
        "date": bank.dates[idx], "target_date": bank.panel.dates[bank.t_idx[idx] + 1],
        "stock_id": bank.stocks[idx], "y": bank.y[idx], "yhat": close_of(pred),
        "close_t": bank.close_t[idx], "close_t1": bank.close_t1[idx], "n_news": bank.news_count()[idx],
    })
    base = bank.base_t1[idx]
    actual = base[:, None] * np.exp(bank.y_ohlc[idx])
    for j, c in enumerate(["open", "high", "low"]):
        df[f"{c}_t1"] = actual[:, j]
    if pred.ndim == 2:
        hat = base[:, None] * np.exp(pred)
        for j, c in enumerate(["open", "high", "low", "close"]):
            df[f"pred_{c}"] = hat[:, j]
    else:
        df["pred_close"] = base * np.exp(pred)
    return df


def save_run(out_dir: Path, pred: pd.DataFrame, metrics: dict, history: list | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if history is not None:
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)


def train_fold(cfg: dict, bank: SampleBank, news_feats: np.ndarray | None, fold: dict,
               out_dir: Path | None = None, device: str | None = None, verbose: bool = True) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tc = cfg["train"]
    w = tc.get("ohl_weight", 1.0)
    lk, ld = tc.get("loss", "mse"), tc.get("huber_delta", 1.0)
    set_seed(tc["seed"])
    split = fold_split(bank, fold, cfg["evaluation"]["val_months"])
    use_news = cfg["model"]["use_news"]
    # excess_target: learn the return over the TAIEX; the forecast assumes a zero market move
    off = market_next(bank) if tc.get("excess_target") else None
    aw = tc.get("aux_weight", 0.0) if use_news else 0.0
    data = GpuData(bank, news_feats if use_news else None, device, y_offset=off,
                   use_stock=bool(cfg["model"].get("stock_embedding")), extra_x=news_extra_x(cfg, bank),
                   aux=aw > 0)
    data.fit_scaler(split["train"])

    news_dim = news_feats.shape[1] if (use_news and news_feats is not None) else 768
    fn = bank.panel.feat_names + (["news_tone", "news_count"] if data.x.shape[-1] > len(bank.panel.feat_names) else [])
    model = build_model(cfg, data.x.shape[-1], news_dim, len(bank.panel.stock_ids), fn).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"])

    best, best_epoch, best_state, bad, history = float("inf"), -1, None, 0, []
    tr = torch.as_tensor(split["train"], device=device)
    rw = tc.get("rank_weight", 0.0)
    select = tc.get("select_metric", "loss")            # loss | ic : what early stopping maximises
    t_all = torch.as_tensor(bank.t_idx, device=device)
    va_dates = bank.dates[split["val"]]
    t0 = time.time()
    for epoch in range(tc["epochs"]):
        model.train()
        perm = tr[torch.randperm(len(tr), device=device)]
        batches = (day_batches(tr, t_all, tc["batch_size"]) if (rw > 0 or cfg["model"].get("cross_stock"))
                   else [perm[i:i + tc["batch_size"]] for i in range(0, len(perm), tc["batch_size"])])
        tot = 0.0
        for bidx in batches:
            inp, y4, m4 = data.batch(bidx, tc["news_dropout"])
            out = model(**inp)
            loss = compute_loss(out, y4, m4, w, lk, ld)
            if aw > 0:
                loss = loss + aw * aux_loss(model, data, inp, bidx)
            if rw > 0:
                loss = loss + rw * rank_loss(out if out.ndim == 1 else out[:, 3], y4[:, 3], t_all[bidx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            tot += loss.item() * len(y4)
        sched.step()
        # Loss curve: train and validation loss both measured in eval mode, same units.
        train_loss, _ = evaluate_split(model, data, split["train"], w, kind=lk, delta=ld)
        val_loss, val_pred = evaluate_split(model, data, split["val"], w, kind=lk, delta=ld)
        val_mse = float(np.mean((close_of(val_pred) - bank.y[split["val"]]) ** 2))
        val_ic = daily_ic(close_of(val_pred), bank.y[split["val"]], va_dates)
        history.append({"epoch": epoch + 1, "train_loss_running": tot / len(perm), "train_loss": train_loss,
                        "val_loss": val_loss, "val_close_mse": val_mse, "val_ic": val_ic})
        score = -val_ic if select == "ic" else val_loss
        if score < best - 1e-9:  # early stopping on validation loss (or validation IC)
            best, best_epoch, bad = val_loss, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    model.load_state_dict(best_state)

    # Validation-period statistics (used for model selection; the test set is never looked at).
    va = split["val"]
    val_pred = predict(model, data, va)
    calib = None
    yv = bank.y[va]
    vc = close_of(val_pred)
    if tc.get("calibrate", False):
        mx = tc.get("calib_max_slope", 1.0)
        tgt = bank.y_ohlc[va] if val_pred.ndim == 2 else bank.y[va][:, None]
        vp = val_pred if val_pred.ndim == 2 else val_pred[:, None]

        def fit(rows):
            out = []
            for j in range(vp.shape[1]):
                ok = rows & np.isfinite(tgt[:, j])
                out.append(fit_calibration(vp[ok, j], tgt[ok, j], mx))
            return out

        calib = fit(np.ones(len(va), bool))            # used on the test period
        # honest validation score: cross-fit on the two halves of the validation period
        first = bank.dates[va] < bank.dates[va].unique().sort_values()[len(bank.dates[va].unique()) // 2]
        vc = np.empty(len(va))
        for half in (first, ~first):
            vc[half] = close_of(apply_calibration(val_pred[half], fit(~half)))
    val_stats = {"val_mse": float(np.mean((vc - yv) ** 2)), "val_mse_naive": float(np.mean(yv ** 2)),
                 "val_da": float(np.mean(np.sign(vc[yv != 0]) == np.sign(yv[yv != 0]))),
                 "val_ic": daily_ic(vc, yv, bank.dates[va]),
                 "calibration": calib}

    test_idx = split["test"]
    test_pred = predict(model, data, test_idx)
    if calib is not None:
        test_pred = apply_calibration(test_pred, calib)
    pred = prediction_frame(bank, test_idx, test_pred)
    metrics = evaluate(pred, cfg["evaluation"].get("trading_cost_bps", 0))
    metrics.update(val_stats)
    metrics.update(fold=fold["name"], best_val_loss=best, best_epoch=best_epoch, epochs=len(history),
                   seconds=round(time.time() - t0, 1), n_train=len(split["train"]), n_val=len(split["val"]))
    if verbose:
        print(f"  [{fold['name']}] train={len(split['train'])} val={len(split['val'])} test={len(test_idx)} "
              f"best_epoch={best_epoch}/{len(history)} mse={metrics['mse']:.3e} (zero {metrics['mse_zero']:.3e}) "
              f"DA={metrics['da']:.3f} SharpeLS={metrics['sharpe_ls']:.2f} ({metrics['seconds']}s)")
    if out_dir is not None:
        save_run(out_dir, pred, metrics, history)
        torch.save({"state_dict": model.state_dict(), "config": cfg, "fold": fold,
                    "scaler": {"mu": data.mu.cpu(), "sd": data.sd.cpu(), "y_sd": data.y_sd}, "calibration": calib,
                    "feat_names": bank.panel.feat_names}, out_dir / "model.pt")
    return {"metrics": metrics, "pred": pred, "history": history, "model": model}
