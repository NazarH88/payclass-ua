"""E7: деталізація — LLM витягує поля, людина перевіряє, рахуємо точність за кожним полем.

Кроки:
    1) .venv/bin/python -m experiments.e7_extract --n 25            # пілот
    2) .venv/bin/python -m experiments.e7_extract --n 120 --yes     # прогін + файл для перевірки
       → experiments/results/e7_review.csv: у колонках ok_<поле> поставте 1 (правильно) або 0 (ні)
    3) .venv/bin/python -m experiments.e7_extract --score            # точність за полями
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from core.config import ROOT, cost_usd, load_settings
from core.extract import FIELDS, extract

REVIEW = ROOT / "experiments" / "results" / "e7_review.csv"


def sample(n: int, seed: int) -> pd.DataFrame:
    """Половина — перекази/платежі з призначенням (там більше полів), половина — оплати карткою."""
    df = pd.concat([pd.read_csv(ROOT / "data" / "labeled" / f"{s}.csv") for s in ("val", "test")])
    df = df.drop_duplicates("text")  # однакові описи не додають інформації
    rich = df[df["purpose"].notna()]
    card = df[df["purpose"].isna()]
    k = min(n // 2, len(rich))
    return pd.concat([rich.sample(k, random_state=seed), card.sample(n - k, random_state=seed)])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    s = load_settings()

    if args.score:
        r = pd.read_csv(REVIEW)
        print(f"Перевірено транзакцій: {len(r)}")
        for f in FIELDS:
            col = pd.to_numeric(r[f"ok_{f}"], errors="coerce")
            print(f"  {f:18} точність = {col.mean():.3f}  (оцінено {col.notna().sum()})")
        allok = r[[f"ok_{f}" for f in FIELDS]].apply(pd.to_numeric, errors="coerce").min(axis=1)
        print(f"  усі поля правильні: {allok.mean():.3f}")
        return

    if args.n > s["safety"]["confirm_above_n"] and not args.yes:
        print(f"{args.n} транзакцій > {s['safety']['confirm_above_n']}: потрібне підтвердження (--yes).")
        sys.exit(2)

    df = sample(args.n, s["data"]["seed"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        res = pd.DataFrame(list(pool.map(extract, df.to_dict("records"))))
    res.index = df.index

    lat = res["latency_ms"].dropna()
    cost = cost_usd(s["models"]["primary"], int(res.tokens_in.sum()), int(res.tokens_out.sum()), int(res.cached_in.sum()))
    print(f"n={len(res)} валідний JSON={res.valid_json.mean():.0%} нових запитів={(~res.cached).sum()} "
          f"latency mean/p95={lat.mean():.0f}/{np.percentile(lat, 95):.0f} мс "
          f"токени in/out на транзакцію={res.tokens_in.mean():.0f}/{res.tokens_out.mean():.0f} "
          f"$/1000={cost / len(res) * 1000:.4f}")
    print("Заповненість полів:", {f: f"{res[f].notna().mean():.0%}" for f in FIELDS})

    review = pd.concat([df[["tx_id", "text", "amount", "mcc"]], res[FIELDS]], axis=1)
    for f in FIELDS:
        review[f"ok_{f}"] = ""
    if args.n == 25 and not args.yes:
        print(review[["text"] + FIELDS].head(12).to_string(max_colwidth=45))
    else:
        review.to_csv(REVIEW, index=False)
        print(f"Файл для перевірки: {REVIEW}")


if __name__ == "__main__":
    main()
