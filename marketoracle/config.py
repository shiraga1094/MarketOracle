"""YAML config loading with `a.b.c=value` command-line overrides."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like a.b=value, got {item!r}")
        set_by_path(cfg, key, yaml.safe_load(raw))
    return cfg


def set_by_path(cfg: dict, dotted: str, value) -> None:
    node = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def with_overrides(cfg: dict, **dotted) -> dict:
    """Deep copy of cfg with {'model.use_news': False, ...} applied."""
    out = copy.deepcopy(cfg)
    for k, v in dotted.items():
        set_by_path(out, k, v)
    return out


def resolve(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
