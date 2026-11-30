"""Розбиття даних на train / val / test (60/20/20) зі стратифікацією та групуванням за продавцем.

Чому з групуванням: у даних багато однакових продавців («Сільпо» × 41). Якщо «Сільпо» потрапить
і в train, і в test, модель просто «впізнає» його, і метрики будуть завищені. Тому всі
транзакції одного продавця (групи) потрапляють лише в одну частину.

Запуск:
    .venv/bin/python -m core.split
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from core.config import ROOT, load_settings

DATA = ROOT / "data" / "processed" / "transactions.csv"
OUT_DIR = ROOT / "data" / "labeled"

log = logging.getLogger(__name__)


def merchant_group(text: str) -> str:
    """Ключ групи: перша частина опису до роздільника, без цифр і номерів замовлень.
    'Uklon*trip 840271 • операція LV-808011' → 'uklon*trip'."""
    head = re.split(r" • | \| | / ", str(text))[0]
    head = re.sub(r"[\d№#]+|LV-|LVI-|ref-", " ", head)
    return re.sub(r"\s+", " ", head).strip().lower() or "empty"


def split(df: pd.DataFrame, seed: int) -> pd.Series:
    """Повертає колонку split ∈ {train, val, test}: 5 фолдів → 3 train, 1 val, 1 test."""
    groups = df["text"].map(merchant_group)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=df.index)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], groups)):
        fold.iloc[idx] = k
    return fold.map({0: "test", 1: "val", 2: "train", 3: "train", 4: "train"})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    df = pd.read_csv(DATA)
    df["group"] = df["text"].map(merchant_group)
    df["split"] = split(df, load_settings()["data"]["seed"])

    # Перевірка: жодна група не потрапила в дві частини
    leaks = df.groupby("group")["split"].nunique().gt(1).sum()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        part.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"{name:5}: {len(part):4} транзакцій ({len(part) / len(df):.0%}), груп={part['group'].nunique()}, "
              f"мін. клас={part['label'].value_counts().min()}")
    print(f"Груп у кількох частинах (має бути 0): {leaks}")
    print(pd.crosstab(df["label"], df["split"])[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
