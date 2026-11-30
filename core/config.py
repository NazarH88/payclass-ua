"""Завантаження конфігурації проєкту (settings.yaml, taxonomy.yaml)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache
def load_taxonomy() -> list[dict]:
    with open(ROOT / "config" / "taxonomy.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["categories"]


def category_names() -> list[str]:
    return [c["name"] for c in load_taxonomy()]


def cost_usd(model: str, tokens_in: int, tokens_out: int, cached_in: int = 0, batch: bool = False) -> float:
    """Вартість запиту(ів) за тарифами з settings.yaml."""
    s = load_settings()["pricing"]
    p = s[model]
    usd = ((tokens_in - cached_in) * p["input"] + cached_in * p["cached_input"]
           + tokens_out * p["output"]) / 1_000_000
    return usd * (s["batch_discount"] if batch else 1.0)
