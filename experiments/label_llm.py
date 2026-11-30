"""E6: розмітка транзакцій за допомогою LLM і порівняння з еталонними мітками.

Запуск:
    .venv/bin/python -m experiments.label_llm --n 25            # пробний прогін (стратифікована вибірка)
    .venv/bin/python -m experiments.label_llm --split val --n 50 --prompt classify_v2   # налаштування промпту
    .venv/bin/python -m experiments.label_llm --all --yes        # повний прогін (лише після підтвердження!)

Без --yes прогін більше ніж safety.confirm_above_n транзакцій НЕ запускається —
скрипт лише показує оцінку кількості запитів і вартості.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from core.config import ROOT, cost_usd, load_settings
from core.llm import classify, default_prompt_version

DATA = ROOT / "data" / "processed" / "transactions.csv"
log = logging.getLogger("label_llm")


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Вибірка ~n транзакцій з рівною кількістю з кожного класу (щоб пілот покрив усі категорії)."""
    per_class = max(1, n // df["label"].nunique())
    per_class = min(per_class, int(df["label"].value_counts().min()))
    sample = df.groupby("label").sample(n=per_class, random_state=seed)
    return sample.sample(frac=1, random_state=seed).head(n)


def run(df: pd.DataFrame, model: str, prompt: str, workers: int = 8) -> pd.DataFrame:
    """Паралельно класифікує транзакції (кешовані відповіді повертаються миттєво)."""
    records = df.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda tx: classify(tx, model, prompt), records))
    out = pd.DataFrame(results)
    out.insert(0, "tx_id", df["tx_id"].values)
    out.insert(1, "gold", df["label"].values)
    return out


def report(res: pd.DataFrame, model: str, prompt: str, n_total: int) -> dict:
    """Метрики згоди з еталоном + токени, вартість, затримка."""
    ok = res[res["valid_json"]]
    fresh = res[~res["cached"]]
    cost = cost_usd(model, int(res.tokens_in.sum()), int(res.tokens_out.sum()), int(res.cached_in.sum()))
    per_tx = cost / max(len(res), 1)
    lat = fresh["latency_ms"].dropna()
    m = {
        "model": model, "prompt_version": prompt, "n": len(res),
        "valid_json_share": round(res["valid_json"].mean(), 4),
        "accuracy": round(accuracy_score(ok.gold, ok.category), 4),
        "macro_f1": round(f1_score(ok.gold, ok.category, average="macro"), 4),
        "cohen_kappa": round(cohen_kappa_score(ok.gold, ok.category), 4),
        "mean_confidence": round(ok.confidence.mean(), 3),
        "tokens_in": int(res.tokens_in.sum()), "tokens_out": int(res.tokens_out.sum()),
        "cached_in": int(res.cached_in.sum()),
        "new_requests": len(fresh), "from_cache": int(res["cached"].sum()),
        "latency_mean_ms": round(lat.mean()) if len(lat) else None,
        "latency_p95_ms": round(np.percentile(lat, 95)) if len(lat) else None,
        "cost_usd": round(cost, 5),
        "cost_per_1000_usd": round(per_tx * 1000, 4),
        "est_full_dataset_usd": round(per_tx * n_total, 4),
    }
    return m


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    settings = load_settings()
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--all", action="store_true", help="усі транзакції")
    p.add_argument("--model", default=settings["models"]["primary"])
    p.add_argument("--yes", action="store_true", help="підтвердження великого прогону")
    p.add_argument("--prompt", default=default_prompt_version())
    p.add_argument("--split", choices=["train", "val", "test"], help="брати дані лише з цієї частини")
    args = p.parse_args()

    df = pd.read_csv(ROOT / "data" / "labeled" / f"{args.split}.csv") if args.split else pd.read_csv(DATA)
    batch = df if args.all else stratified_sample(df, args.n, settings["data"]["seed"])

    limit = settings["safety"]["confirm_above_n"]
    if len(batch) > limit and not args.yes:
        print(f"Прогін {len(batch)} транзакцій > {limit}: потрібне підтвердження (--yes). "
              "Спершу запустіть пілот (--n 25), щоб побачити оцінку вартості.")
        sys.exit(2)

    res = run(batch, args.model, args.prompt)
    m = report(res, args.model, args.prompt, n_total=len(df))
    m["split"] = args.split or "all_data"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = ROOT / settings["paths"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split or 'data'}_{'all' if args.all else f'n{len(batch)}'}_{args.prompt}"
    res.to_csv(ROOT / "data" / "labeled" / f"llm_labels_{args.model}_{tag}.csv", index=False)
    with open(results_dir / f"e6_{args.model}_{tag}_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({**m, "date": stamp, "temperature": settings["llm"]["temperature"],
                   "reasoning_effort": settings["llm"]["reasoning_effort"]}, f, ensure_ascii=False, indent=2)

    print(json.dumps(m, ensure_ascii=False, indent=2))
    wrong = res[res.valid_json & (res.gold != res.category)]
    if len(wrong):
        print(f"\nРозбіжності з еталоном ({len(wrong)}):")
        texts = df.set_index("tx_id")["text"]
        for r in wrong.itertuples():
            print(f"  [{r.confidence:.2f}] gold={r.gold} | llm={r.category} | {texts[r.tx_id][:80]}")


if __name__ == "__main__":
    main()
