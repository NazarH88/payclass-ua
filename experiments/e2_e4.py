"""E2–E4: LLM-класифікація (рівень 3) у різних режимах.

Конфігурації:
    zs_nano   — E2 zero-shot, основна модель
    zs_mini   — E2 zero-shot, порівняльна модель
    fs_nano   — E3 few-shot: по 1 прикладу на клас (медоїд класу з train) у системному промпті
    rag3_nano — E4 RAG, k = 3 найближчі приклади з train
    rag5_nano — E4 RAG, k = 5

Прогнози зберігаються в experiments/results/preds/<config>_<split>.csv — вони потрібні
для каскаду (День 5) і тесту Мак-Немара.

Запуск:
    .venv/bin/python -m experiments.e2_e4 --split val --n 25 --configs rag3_nano   # пілот
    .venv/bin/python -m experiments.e2_e4 --split val test --yes                     # повний прогін
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from core.clf import tx_to_embed_text_plain
from core.config import ROOT, cost_usd, load_settings
from core.embed import embed_texts
from core.llm import classify, default_prompt_version
from core.retrieve import ExampleStore
from experiments.evaluate import summarize

CONFIGS = {
    "zs_nano": {"model": "primary", "mode": "zero"},
    "zs_mini": {"model": "comparison", "mode": "zero"},
    "fs_nano": {"model": "primary", "mode": "few"},
    "rag3_nano": {"model": "primary", "mode": "rag", "k": 3},
    "rag5_nano": {"model": "primary", "mode": "rag", "k": 5},
}
PRED_DIR = ROOT / "experiments" / "results" / "preds"


def run_config(name: str, df: pd.DataFrame, store: ExampleStore, workers: int = 8) -> pd.DataFrame:
    settings = load_settings()
    cfg = CONFIGS[name]
    model = settings["models"][cfg["model"]]
    records = df.to_dict("records")
    fewshot = store.class_medoids() if cfg["mode"] == "few" else None
    examples: list = [None] * len(records)
    if cfg["mode"] == "rag":
        Q, _ = embed_texts(tx_to_embed_text_plain(df).tolist())
        examples = store.nearest(Q, cfg["k"], df["mcc"].tolist(), settings["cascade"]["rag_mcc_boost"])

    def one(i: int) -> dict:
        return classify(records[i], model, examples=examples[i], fewshot=fewshot)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        res = pd.DataFrame(list(pool.map(one, range(len(records)))))
    res.insert(0, "tx_id", df["tx_id"].values)
    res.insert(1, "gold", df["label"].values)
    res.insert(2, "config", name)
    return res


def metrics(res: pd.DataFrame) -> dict:
    model = res["model"].iloc[0]
    ok = res[res["valid_json"]]
    fresh = res[~res["cached"]]
    lat = res["latency_ms"].dropna()  # для кешованих — затримка з моменту реального запиту
    cost = cost_usd(model, int(res.tokens_in.sum()), int(res.tokens_out.sum()), int(res.cached_in.sum()))
    m = summarize(ok["gold"], ok["category"], ok["confidence"])
    m.update({
        "valid_json_share": round(res["valid_json"].mean(), 4),
        "latency_mean_ms": round(lat.mean()) if len(lat) else None,
        "latency_p95_ms": round(np.percentile(lat, 95)) if len(lat) else None,
        "tokens_in_per_tx": round(res.tokens_in.mean()), "tokens_out_per_tx": round(res.tokens_out.mean()),
        "cached_in_share": round(res.cached_in.sum() / max(res.tokens_in.sum(), 1), 3),
        "cost_per_1000_usd": round(cost / len(res) * 1000, 4),
        "new_requests": len(fresh),
    })
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", nargs="+", default=["val"], choices=["val", "test"])
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--n", type=int, help="пілот: перші n транзакцій (стратифікація не потрібна)")
    p.add_argument("--yes", action="store_true")
    args = p.parse_args()

    settings = load_settings()
    data = {s: pd.read_csv(ROOT / "data" / "labeled" / f"{s}.csv") for s in args.split}
    if args.n:
        data = {s: d.sample(n=min(args.n, len(d)), random_state=settings["data"]["seed"]) for s, d in data.items()}
    total = sum(len(d) for d in data.values())
    if total > settings["safety"]["confirm_above_n"] and not args.yes:
        print(f"{total} транзакцій × {len(args.configs)} конфігурацій — потрібне підтвердження (--yes).")
        sys.exit(2)

    store = ExampleStore(pd.read_csv(ROOT / "data" / "labeled" / "train.csv"))
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.configs:
        for split, df in data.items():
            res = run_config(name, df, store)
            if not args.n:
                res.to_csv(PRED_DIR / f"{name}_{split}.csv", index=False)
            m = metrics(res)
            rows.append({"config": name, "split": split, **m})
            print(f"{name:10} {split:5} macro-F1={m['macro_f1']:.4f} acc={m['accuracy']:.4f} "
                  f"ECE={m['ece']:.3f} $/1000={m['cost_per_1000_usd']:.4f} нових запитів={m['new_requests']}")

    table = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"pilot{args.n}_" if args.n else ""
    out = ROOT / settings["paths"]["results_dir"] / f"e2_e4_{tag}{stamp}"
    table.to_csv(f"{out}.csv", index=False)
    with open(f"{out}.json", "w", encoding="utf-8") as f:
        json.dump({"date": stamp, "prompt_version": default_prompt_version(),
                   "models": settings["models"], "rag_mcc_boost": settings["cascade"]["rag_mcc_boost"],
                   "temperature": settings["llm"]["temperature"], "results": rows},
                  f, ensure_ascii=False, indent=2, default=float)
    print("\n" + table[["config", "split", "macro_f1", "accuracy", "ece", "valid_json_share",
                        "latency_mean_ms", "latency_p95_ms", "tokens_in_per_tx", "cost_per_1000_usd"]].to_string(index=False))


if __name__ == "__main__":
    main()
