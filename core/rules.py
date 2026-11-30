"""Рівень 1 каскаду: правила за ключовими словами та таблицею MCC.

Якщо правило спрацювало — категорія з confidence = 1.0, level = 1.
Якщо ні — повертається None, і транзакція йде на рівень 2.

Запуск:
    .venv/bin/python -m core.rules --build-mcc     # побудувати MCC-таблицю з train
    .venv/bin/python -m core.rules --eval val      # точність кожного правила на val (або train)
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd
import yaml

from core.config import ROOT

RULES_PATH = ROOT / "config" / "rules.yaml"
MCC_MAP_PATH = ROOT / "config" / "mcc_map.yaml"


@dataclass
class RuleHit:
    category: str
    rule_id: str
    confidence: float = 1.0
    level: int = 1


@lru_cache
def load_rules() -> dict:
    with open(RULES_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["compiled"] = [(r["id"], r["category"], re.compile(r["pattern"], re.IGNORECASE), r.get("sign", "any"))
                       for r in cfg["keyword_rules"]]
    return cfg


@lru_cache
def load_mcc_map() -> dict[int, str]:
    if not MCC_MAP_PATH.exists():
        return {}
    with open(MCC_MAP_PATH, encoding="utf-8") as f:
        return {int(k): v for k, v in (yaml.safe_load(f) or {}).get("mcc_map", {}).items()}


def _sign_ok(sign: str, amount: float) -> bool:
    return sign == "any" or (sign == "expense" and amount < 0) or (sign == "income" and amount > 0)


def apply_rules(tx: dict) -> RuleHit | None:
    """Застосовує правила до однієї транзакції: спершу ключові слова, потім MCC."""
    cfg = load_rules()
    text, amount = str(tx.get("text") or ""), float(tx["amount"])
    for rule_id, category, pattern, sign in cfg["compiled"]:
        if _sign_ok(sign, amount) and pattern.search(text):
            return RuleHit(category, rule_id)
    mcc = tx.get("mcc")
    if mcc is not None and mcc == mcc and _sign_ok(cfg["mcc_sign"], amount):  # mcc == mcc відсіює NaN
        category = load_mcc_map().get(int(mcc))
        if category:
            return RuleHit(category, f"mcc_{int(mcc)}")
    return None


def apply_rules_df(df: pd.DataFrame) -> pd.DataFrame:
    """Повертає для кожної транзакції category / rule_id (None, якщо правило не спрацювало)."""
    hits = [apply_rules(tx) for tx in df.to_dict("records")]
    return pd.DataFrame({"category": [h.category if h else None for h in hits],
                         "rule_id": [h.rule_id if h else None for h in hits]}, index=df.index)


def build_mcc_map(train: pd.DataFrame) -> dict[int, str]:
    """MCC → категорія з навчальної вибірки: лише «чисті» коди (одна категорія ≥ purity)."""
    cfg = load_rules()
    exp = train[train["amount"] < 0].dropna(subset=["mcc"])
    result: dict[int, str] = {}
    for mcc, labels in exp.groupby("mcc")["label"]:
        top, share = labels.value_counts().index[0], labels.value_counts(normalize=True).iloc[0]
        if share >= cfg["mcc_min_purity"] and len(labels) >= cfg["mcc_min_support"]:
            result[int(mcc)] = top
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--build-mcc", action="store_true")
    p.add_argument("--eval", choices=["train", "val"], help="оцінка правил (test — лише у фінальному E1)")
    args = p.parse_args()

    if args.build_mcc:
        train = pd.read_csv(ROOT / "data" / "labeled" / "train.csv")
        mcc_map = build_mcc_map(train)
        with open(MCC_MAP_PATH, "w", encoding="utf-8") as f:
            f.write("# Згенеровано автоматично з train: .venv/bin/python -m core.rules --build-mcc\n")
            yaml.safe_dump({"mcc_map": mcc_map}, f, allow_unicode=True, sort_keys=True)
        load_mcc_map.cache_clear()
        print(f"MCC-таблиця: {len(mcc_map)} кодів → {MCC_MAP_PATH.name}")

    if args.eval:
        df = pd.read_csv(ROOT / "data" / "labeled" / f"{args.eval}.csv")
        hits = apply_rules_df(df)
        df = df.join(hits)
        covered = df[df["category"].notna()]
        print(f"[{args.eval}] покриття: {len(covered) / len(df):.1%} ({len(covered)}/{len(df)}), "
              f"точність: {(covered.category == covered.label).mean():.3f}")
        df["kind"] = df["rule_id"].str.replace(r"_\d+$", "", regex=True)
        stats = covered.assign(ok=covered.category == covered.label).groupby(
            covered.rule_id.str.replace(r"^mcc_\d+$", "mcc", regex=True))["ok"].agg(["size", "mean"])
        print(stats.rename(columns={"size": "спрацювань", "mean": "точність"}).round(3).to_string())
        wrong = covered[covered.category != covered.label]
        for r in wrong.head(15).itertuples():
            print(f"  ✗ {r.rule_id}: {r.label} → {r.category} | {r.text[:70]}")


if __name__ == "__main__":
    main()
