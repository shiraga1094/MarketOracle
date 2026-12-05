"""Frozen FinBERT feature extraction for headlines.

For each unique headline we store
* ``emb``  – 768-d sentence feature (the [CLS] state or mean of token states, last layer)
* ``tone`` – FinBERT's own 3-way tone probabilities (Neutral, Positive, Negative); used by the
  "sentiment score" ablation that mimics turning text into a single polarity number.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@torch.no_grad()
def encode_texts(texts: list[str], model_name: str, max_length: int = 64, batch_size: int = 512,
                 pooling: str = "cls", device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()

    # Sort by length so batches need little padding; restore order at the end.
    order = np.argsort([len(t) for t in texts])
    emb = np.zeros((len(texts), model.config.hidden_size), np.float16)
    tone = np.zeros((len(texts), model.config.num_labels), np.float16)
    for i in tqdm(range(0, len(texts), batch_size), desc="FinBERT", unit="batch"):
        idx = order[i:i + batch_size]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1].float()
        if pooling == "cls":
            vec = h[:, 0]
        else:
            m = enc["attention_mask"].unsqueeze(-1).float()
            vec = (h * m).sum(1) / m.sum(1)
        emb[idx] = vec.cpu().numpy().astype(np.float16)
        tone[idx] = out.logits.float().softmax(-1).cpu().numpy().astype(np.float16)
    return emb, tone
