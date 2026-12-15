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

import torch
from torch import nn


class MarketOracle(nn.Module):
    def __init__(self, n_features: int, window: int, news_dim: int = 768, d_model: int = 128,
                 n_heads: int = 4, num_layers: int = 2, dropout: float = 0.2, backbone: str = "lstm",
                 use_news: bool = True, news_time_encoding: bool = True, causal_news: bool = True,
                 max_age: int = 7, target: str = "close", n_stocks: int = 0, news_aux: bool = False,
                 fusion: str = "concat", cross_stock: bool = False, market_idx: list[int] | None = None,
                 news_bottleneck: int = 0):
        super().__init__()
        self.use_news, self.time_enc, self.causal = use_news, news_time_encoding, causal_news
        self.n_heads, self.backbone_kind = n_heads, backbone

        # market-guided gating (MASTER, Li et al. AAAI'24): the market state over the window rescales the
        # stock features, so the same feature can matter more or less in different market regimes
        self.market_idx = list(market_idx) if market_idx else None
        if self.market_idx:
            self.gate = nn.Linear(window * len(self.market_idx), n_features)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.price_proj = nn.Linear(n_features, d_model)
        self.stock_emb = nn.Embedding(n_stocks, d_model) if n_stocks else None  # per-stock offset (optional)
        self.day_pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.day_pos, std=0.02)

        fused = d_model
        if use_news:
            self.news_norm = nn.LayerNorm(news_dim)
            self.news_proj = (nn.Sequential(nn.Linear(news_dim, news_bottleneck), nn.Linear(news_bottleneck, d_model))
                              if news_bottleneck else nn.Linear(news_dim, d_model))
            self.age_emb = nn.Embedding(max_age, d_model)
            self.null_news = nn.Parameter(torch.zeros(1, 1, d_model))
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.cross_norm = nn.LayerNorm(d_model)
            # concat: [stock token ; cross-attention context ; pooled news] feeds the sequence model.
            # residual: the sequence model sees prices only; a news head adds a correction to its forecast,
            #           initialised at zero so training starts from the price-only model.
            self.fusion = fusion
            fused = 3 * d_model if fusion == "concat" else d_model
            # auxiliary head: each encoded headline predicts the return of the day it became public
            self.aux_head = nn.Linear(d_model, 1) if news_aux else None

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

        # inter-stock attention (MASTER / HIST / RSR): the final state of every stock attends to the other
        # stocks of the same decision day (needs whole days in a batch and the ``day`` input)
        if cross_stock:
            self.xs_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.xs_norm = nn.LayerNorm(d_model)
        self.cross_stock = cross_stock

        self.target = target
        out_dim = {"close": 1, "ohlc": 4}[target]
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, out_dim))
        if use_news and fusion == "residual":
            self.news_head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.ReLU(), nn.Dropout(dropout),
                                           nn.Linear(d_model, out_dim))
            nn.init.zeros_(self.news_head[-1].weight)
            nn.init.zeros_(self.news_head[-1].bias)

    def encode_news(self, emb, mask, age):
        n = self.news_proj(self.news_norm(emb))
        if self.time_enc:
            n = n + self.age_emb(age.clamp(0, self.age_emb.num_embeddings - 1))
        return n * mask.unsqueeze(-1)

    def forward(self, x, news_emb=None, news_mask=None, news_age=None, news_pos=None, return_attn=False,
                stock=None, day=None):
        """x [B,W,F]; news_emb [B,K,D]; news_mask [B,K] bool (True = real item); news_age/pos [B,K] long."""
        B, W, _ = x.shape
        if self.market_idx:
            g = self.gate(x[:, :, self.market_idx].reshape(B, -1))
            x = x * (2 * torch.sigmoid(g)).unsqueeze(1)               # = 1 at initialisation
        h = self.price_proj(x) + self.day_pos[:, :W]
        if self.stock_emb is not None and stock is not None:
            h = h + self.stock_emb(stock).unsqueeze(1)
        attn = None
        if self.use_news:
            n = self.encode_news(news_emb, news_mask, news_age)                          # [B,K,d]
            self.aux_out = self.aux_head(n).squeeze(-1) if self.aux_head is not None else None
            kv = torch.cat([self.null_news.expand(B, -1, -1), n], 1)                      # [B,1+K,d]
            blocked = ~news_mask.unsqueeze(1).expand(B, W, -1)                            # [B,W,K]
            if self.causal:
                wday = torch.arange(W, device=x.device).view(1, W, 1)
                blocked = blocked | (news_pos.unsqueeze(1) > wday)
            blocked = torch.cat([torch.zeros(B, W, 1, dtype=torch.bool, device=x.device), blocked], -1)
            mask = blocked.repeat_interleave(self.n_heads, 0)                             # [B*H,W,1+K]
            ctx, attn = self.cross_attn(h, kv, kv, attn_mask=mask, need_weights=return_attn)
            ctx = self.cross_norm(ctx + h)
            cnt = news_mask.sum(1, keepdim=True).clamp(min=1).unsqueeze(-1)
            pooled = (n.sum(1, keepdim=True) / cnt).expand(-1, W, -1)
            z = torch.cat([h, ctx, pooled], -1) if self.fusion == "concat" else h
        else:
            z = h

        if self.backbone_kind == "lstm":
            out, _ = self.seq(z)
        else:
            out = self.seq(self.in_proj(z), mask=self.causal_mask[:W, :W])
        last_h = out[:, -1]
        if self.cross_stock:
            if day is None:
                raise ValueError("cross_stock needs the day of every sample")
            other_day = day.unsqueeze(0) != day.unsqueeze(1)                              # [B,B] True = blocked
            a, _ = self.xs_attn(last_h.unsqueeze(0), last_h.unsqueeze(0), last_h.unsqueeze(0),
                                attn_mask=other_day, need_weights=False)
            last_h = self.xs_norm(last_h + a.squeeze(0))
        raw = self.head(last_h)
        if self.use_news and self.fusion == "residual":
            last = torch.cat([last_h, ctx[:, -1], pooled[:, -1]], -1)
            raw = raw + self.news_head(last)
        if self.target == "close":
            y = raw.squeeze(-1)
        else:
            c, o, up, lo = raw.unbind(-1)
            f = nn.functional.softplus
            y = torch.stack([o, torch.maximum(o, c) + f(up), torch.minimum(o, c) - f(lo), c], -1)
        return (y, attn) if return_attn else y
