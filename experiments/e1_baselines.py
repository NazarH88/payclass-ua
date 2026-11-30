"""E1: базові методи — (а) правила, (б) TF-IDF + LogReg, (в) ембединги + LogReg (рівень 2).

Протокол: гіперпараметри (C) обираються ЛИШЕ на val за macro-F1; потім модель
перенавчається на train і один раз оцінюється на test.
Окремо — аналіз порогу τ2 для рівня 2 на val (покриття vs точність).

Запуск:
    .venv/bin/python -m experiments.e1_baselines --yes     # --yes: дозвіл на ембединги (>50 транзакцій)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from core.clf import EmbeddingClassifier, TfidfClassifier, tx_to_embed_text, tx_to_embed_text_plain
from core.config import ROOT, load_settings
from core.embed import embed_texts
from core.rules import apply_rules_df
from experiments.evaluate import per_class_f1, summarize

C_GRID = [0.1, 0.3, 1, 3, 10, 30]
TAU_GRID = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]


def load_splits() -> dict[str, pd.DataFrame]:
    return {s: pd.read_csv(ROOT / "data" / "labeled" / f"{s}.csv") for s in ("train", "val", "test")}


def eval_rules(df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Правила як самостійний класифікатор: де правило не спрацювало — «Інше» (резервний клас)."""
    hits = apply_rules_df(df)
    covered = hits["category"].notna()
    pred = hits["category"].fillna("Інше").to_numpy()
    m = summarize(df["label"], pred)
    m["coverage"] = round(covered.mean(), 4)
    m["precision_on_covered"] = round((hits["category"][covered] == df["label"][covered]).mean(), 4)
    return m, pred


def pick_c(make, fit_predict, val_y) -> tuple[float, list[dict]]:
    """Перебір C на val за macro-F1."""
    rows = []
    for c in C_GRID:
        pred, conf = fit_predict(make(c))
        rows.append({"C": c, **summarize(val_y, pred, conf)})
    best = max(rows, key=lambda r: r["macro_f1"])
    return best["C"], rows


def tau_table(y, pred, conf) -> list[dict]:
    """Для кожного порогу τ: яку частку приймає рівень 2 і з якою точністю."""
    y, pred, conf = np.asarray(y), np.asarray(pred), np.asarray(conf)
    out = []
    for t in TAU_GRID:
        acc_mask = conf >= t
        out.append({"tau": t, "coverage": round(acc_mask.mean(), 4),
                    "accuracy_accepted": round((y[acc_mask] == pred[acc_mask]).mean(), 4) if acc_mask.any() else None})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--yes", action="store_true", help="дозвіл на запити ембедингів")
    args = p.parse_args()
    if not args.yes:
        print("Потрібне підтвердження (--yes): буде отримано ембединги для всіх транзакцій.")
        sys.exit(2)

    d = load_splits()
    tr, va, te = d["train"], d["val"], d["test"]
    results: dict = {"date": datetime.now().strftime("%Y%m%d_%H%M%S")}

    # (а) Правила
    results["rules"] = {"val": eval_rules(va)[0], "test": eval_rules(te)[0]}

    # (б) TF-IDF + LogReg
    c_tfidf, grid_tfidf = pick_c(TfidfClassifier, lambda m: m.fit(tr).predict(va), va["label"])
    tfidf = TfidfClassifier(c_tfidf).fit(tr)
    p_va, c_va = tfidf.predict(va)
    p_te, c_te = tfidf.predict(te)
    results["tfidf_logreg"] = {"C": c_tfidf, "grid_val": grid_tfidf,
                               "val": summarize(va.label, p_va, c_va), "test": summarize(te.label, p_te, c_te)}

    # (в) Ембединги + LogReg (+ калібрування) — рівень 2
    X, X_mixed, emb_stats = {}, {}, {}
    for name, df in d.items():
        X[name], emb_stats[name] = embed_texts(tx_to_embed_text_plain(df).tolist())
        X_mixed[name], _ = embed_texts(tx_to_embed_text(df).tolist())  # для абляції (з кешу)
    results["embedding_stats"] = emb_stats

    c_emb, grid_emb = pick_c(EmbeddingClassifier, lambda m: m.fit(X["train"], tr).predict(X["val"], va),
                             va["label"])
    emb = EmbeddingClassifier(c_emb).fit(X["train"], tr)
    pe_va, ce_va = emb.predict(X["val"], va)
    pe_te, ce_te = emb.predict(X["test"], te)
    # Абляції на val: без калібрування; лише ембединг (MCC вписано в текст, без one-hot)
    pr_va, cr_va = EmbeddingClassifier(c_emb, calibrate=False).fit(X["train"], tr).predict(X["val"], va)
    abl = EmbeddingClassifier(c_emb, use_tabular=False).fit(X_mixed["train"], tr)
    pa_va, ca_va = abl.predict(X_mixed["val"], va)
    results["embedding_logreg"] = {
        "C": c_emb, "grid_val": grid_emb,
        "val": summarize(va.label, pe_va, ce_va), "test": summarize(te.label, pe_te, ce_te),
        "val_uncalibrated": summarize(va.label, pr_va, cr_va),
        "val_embedding_only": summarize(va.label, pa_va, ca_va),
        "tau2_val": tau_table(va.label, pe_va, ce_va),
    }

    # Збереження
    out_dir = ROOT / load_settings()["paths"]["results_dir"]
    stamp = results["date"]
    with open(out_dir / f"e1_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    rows = []
    for method in ("rules", "tfidf_logreg", "embedding_logreg"):
        for split in ("val", "test"):
            rows.append({"method": method, "split": split, **results[method][split]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"e1_summary_{stamp}.csv", index=False)
    pd.DataFrame({"tfidf": per_class_f1(te.label, p_te), "embedding": per_class_f1(te.label, pe_te),
                  "rules": per_class_f1(te.label, eval_rules(te)[1])}).to_csv(out_dir / f"e1_per_class_test_{stamp}.csv")

    # Звіт у консоль
    print(table.to_string(index=False))
    print(f"\nОбрані C: TF-IDF={c_tfidf}, ембединги={c_emb}")
    print("Абляція (val) без калібрування:", results["embedding_logreg"]["val_uncalibrated"])
    print("Абляція (val) лише ембединг, MCC у тексті:", results["embedding_logreg"]["val_embedding_only"])
    print("\nПоріг τ2 на val (рівень 2):")
    print(pd.DataFrame(results["embedding_logreg"]["tau2_val"]).to_string(index=False))
    print("\nЕмбединги:", {k: (v["new_texts"], v["cost_usd"]) for k, v in emb_stats.items()})


if __name__ == "__main__":
    main()
