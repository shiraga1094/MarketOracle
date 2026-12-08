"""MarketOracle network (proposal, Method slide).

    news   -> FinBERT (frozen, pre-computed) -> Linear ----------------------------+
                                                 |                                 |
                                                 v                                 v
    stocks -> Normalization -> Linear -----> Cross Attention -----------> Concatenation
                                    |                                         ^    |
                                    +-----------------------------------------+    v
                                       LSTM / Transformer -> Linear+ReLU -> Dropout -> Linear -> next-day return

Every day j of the stock window becomes a query token; the week's headlines are keys/values.
"Organising news in time" (the gap the proposal points out in Lee et al. KDD'26, which average
a day's articles and fuse them only at the very end):
* each headline gets an *age* embedding (days before the decision close), and
* with ``causal_news`` the token of day j can only attend to headlines public before close j,
  so the sequence model sees how the news flow builds up day by day.
A learnable "no news" key lets a query attend to nothing (and handles stocks with no headlines).

``use_news=False`` gives the price-only baseline: identical network without the news branch.

``target="ohlc"`` predicts the whole next-day candle (log prices relative to the reference price):
the head emits (close, open, upper, lower) and builds
high = max(open, close) + softplus(upper), low = min(open, close) - softplus(lower),
so every predicted candle is valid. Output order is (open, high, low, close).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class MarketOracle(nn.Module):
    def __init__(self, n_features: int, window: int, news_dim: int = 768, d_model: int = 128,
                 n_heads: int = 4, num_layers: int = 2, dropout: float = 0.2, backbone: str = "lstm",
                 use_news: bool = True, news_time_encoding: bool = True, causal_news: bool = True,
                 max_age: int = 7, target: str = "close", news_halflife: float | None = None,
                 news_source: bool = False, news_source_weight: bool = False, source_init: str = "zero"):
        super().__init__()
        self.use_news, self.time_enc, self.causal = use_news, news_time_encoding, causal_news
        self.halflife = None if news_halflife is None else float(news_halflife)  # r09; None = r07 behaviour
        self.n_heads, self.backbone_kind = n_heads, backbone

        self.price_proj = nn.Linear(n_features, d_model)
        self.day_pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.day_pos, std=0.02)

        fused = d_model
        self.src_emb = None
        if use_news:
            self.news_norm = nn.LayerNorm(news_dim)
            self.news_proj = nn.Linear(news_dim, d_model)
            self.age_emb = nn.Embedding(max_age, d_model)
            # r27: one learned vector per headline source (own / macro / sector / related / peer), zero at start
            # (a plain zero Parameter, not nn.Embedding: no random draw, so a seed gives the same start as r25)
            self.src_emb = None if not news_source else nn.Parameter(
                torch.zeros(5, d_model) if source_init == "zero" else torch.randn(5, d_model))   # r27b: normal
            self.null_news = nn.Parameter(torch.zeros(1, 1, d_model))
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.cross_norm = nn.LayerNorm(d_model)
            fused = 3 * d_model  # [stock token ; cross-attention context ; pooled news]

        if backbone == "lstm":
            self.seq = nn.LSTM(fused, d_model, num_layers=num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        elif backbone == "transformer":
            self.in_proj = nn.Linear(fused, d_model)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True,
                                               norm_first=True)
            self.seq = nn.TransformerEncoder(layer, num_layers)
            self.register_buffer("causal_mask", torch.triu(torch.ones(window, window, dtype=torch.bool), 1),
                                 persistent=False)
        else:
            raise ValueError(backbone)

        # r28: learned log-weight per headline source, added to the recency log-weight (zero = r25)
        self.src_logw = nn.Parameter(torch.zeros(5)) if (use_news and news_source_weight) else None
        self.target = target
        out_dim = {"close": 1, "ohlc": 4}[target]
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, out_dim))

    def encode_news(self, emb, mask, age, src=None):
        n = self.news_proj(self.news_norm(emb))
        if self.src_emb is not None:
            if src is None:
                raise ValueError("news_source is set but news_src was not passed")
            n = n + self.src_emb[src]
        if self.time_enc:
            n = n + self.age_emb(age.clamp(0, self.age_emb.num_embeddings - 1))
        return n * mask.unsqueeze(-1)

    def forward(self, x, news_emb=None, news_mask=None, news_age=None, news_pos=None, return_attn=False,
                news_age_days=None, news_src=None, news_logw_extra=None):
        """x [B,W,F]; news_emb [B,K,D]; news_mask [B,K] bool (True = real item); news_age/pos [B,K] long;
        news_age_days [B,K] float (only used with news_halflife)."""
        B, W, _ = x.shape
        h = self.price_proj(x) + self.day_pos[:, :W]
        attn = None
        if self.use_news:
            n = self.encode_news(news_emb, news_mask, news_age, news_src)                          # [B,K,d]
            kv = torch.cat([self.null_news.expand(B, -1, -1), n], 1)                      # [B,1+K,d]
            blocked = ~news_mask.unsqueeze(1).expand(B, W, -1)                            # [B,W,K]
            if self.causal:
                day = torch.arange(W, device=x.device).view(1, W, 1)
                blocked = blocked | (news_pos.unsqueeze(1) > day)
            blocked = torch.cat([torch.zeros(B, W, 1, dtype=torch.bool, device=x.device), blocked], -1)
            if self.halflife is None:
                mask = blocked.repeat_interleave(self.n_heads, 0)                         # [B*H,W,1+K]
            else:
                if news_age_days is None:
                    raise ValueError("news_halflife is set but news_age_days was not passed")
                # r09 recency weight w = 0.5 ** (age_days / H), age_days = (cutoff_t - ts) / 86400 (real-valued).
                # (b) cross attention: + log(w) on the logits of headline keys (null key: no bias), so
                #     softmax weight of a headline is proportional to w * exp(q.k).
                logw = -(news_age_days.float() / self.halflife) * math.log(2.0)          # [B,K]
                if news_logw_extra is not None:   # r30: fixed per-headline multiplier (log)
                    logw = logw + news_logw_extra
                if self.src_logw is not None:
                    if news_src is None:
                        raise ValueError("news_source_weight is set but news_src was not passed")
                    logw = logw + self.src_logw[news_src]
                bias = torch.cat([torch.zeros(B, 1, device=x.device), logw], 1)           # [B,1+K]
                fmask = bias.unsqueeze(1).expand(B, W, -1).masked_fill(blocked, float("-inf"))
                mask = fmask.repeat_interleave(self.n_heads, 0)                           # [B*H,W,1+K] float
            ctx, attn = self.cross_attn(h, kv, kv, attn_mask=mask, need_weights=return_attn)
            ctx = self.cross_norm(ctx + h)
            if self.halflife is None:
                cnt = news_mask.sum(1, keepdim=True).clamp(min=1).unsqueeze(-1)
                pooled = (n.sum(1, keepdim=True) / cnt).expand(-1, W, -1)
            else:
                # (a) mean-news fusion term: weighted mean sum(w n) / sum(w) over the real (unmasked) headlines
                w = torch.exp(logw) * news_mask                                           # [B,K]
                wsum = w.sum(1, keepdim=True).clamp(min=1e-12).unsqueeze(-1)              # [B,1,1]
                pooled = ((n * w.unsqueeze(-1)).sum(1, keepdim=True) / wsum).expand(-1, W, -1)
            z = torch.cat([h, ctx, pooled], -1)
        else:
            z = h

        if self.backbone_kind == "lstm":
            out, _ = self.seq(z)
        else:
            out = self.seq(self.in_proj(z), mask=self.causal_mask[:W, :W])
        raw = self.head(out[:, -1])
        if self.target == "close":
            y = raw.squeeze(-1)
        else:
            c, o, up, lo = raw.unbind(-1)
            f = nn.functional.softplus
            y = torch.stack([o, torch.maximum(o, c) + f(up), torch.minimum(o, c) - f(lo), c], -1)
        return (y, attn) if return_attn else y
