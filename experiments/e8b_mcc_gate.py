"""E8b: перевірка узгодженості MCC з описом — захист каскаду від неправильних MCC.

Проблема з E8: MCC-правило рівня 1 довіряє коду наосліп; при неправильних MCC воно впевнено
ставить неправильну категорію. Рішення: правило (і, як варіант, рівень 2) відхиляється, якщо
«текстова» модель без MCC з впевненістю ≥ γ пропонує іншу категорію.

Протокол:
- γ і область перевірки (лише рівень 1 / рівні 1–2) обираються на ВАЛІДАЦІЙНІЙ вибірці з тим самим
  шумом, що й в E8 (seed = 42): максимум середнього macro-F1 на зашумлених варіантах за умови,
  що macro-F1 на чистій val падає не більше ніж на TOL;
- на test — одна фінальна оцінка в усіх варіантах E8, порівняння з базовим каскадом і LLM-only.

Запуск:
    .venv/bin/python -m experiments.e8b_mcc_gate --estimate
    .venv/bin/python -m experiments.e8b_mcc_gate --yes
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from core.cascade import Cascade, estimate_llm_cost
from core.config import ROOT, load_settings
from experiments.e5_cascade import mcnemar_test
from experiments.e8_mcc_noise import SETTINGS as TEST_SETTINGS, perturb
from experiments.evaluate import summarize

VAL_SETTINGS = [("clean", 0.0), ("wrong", 0.1), ("wrong", 0.25), ("wrong", 0.5), ("missing", 0.5)]
GAMMAS = [None, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TOL = 0.005


def components(cascade: Cascade, variants: dict) -> dict:
    """Відповіді всіх рівнів для кожного варіанта (LLM для всіх — потрібна для будь-якого γ)."""
    return {kp: (df, cascade.level12(df).join(cascade.level3(df))) for kp, df in variants.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    s = load_settings()
    seed, limit = s["data"]["seed"], s["safety"]["confirm_above_n"]
    tau2, tau3 = s["cascade"]["tau2"], s["cascade"]["tau3"]
    d = {k: pd.read_csv(ROOT / "data" / "labeled" / f"{k}.csv") for k in ("train", "val", "test")}
    train_mcc = np.unique(d["train"]["mcc"].dropna().to_numpy())
    cascade = Cascade(d["train"])

    val_v = {kp: perturb(d["val"], *kp, train_mcc, seed) for kp in VAL_SETTINGS}
    test_v = {kp: perturb(d["test"], *kp, train_mcc, seed) for kp in TEST_SETTINGS}
    new_val = sum(cascade.count_uncached(df) for df in val_v.values())
    new_test = sum(cascade.count_uncached(df) for df in test_v.values())
    print(f"Нових запитів: val {new_val}, test {new_test} ≈ ${estimate_llm_cost(new_val + new_test):.3f}")
    if args.estimate:
        return
    if new_val + new_test > limit and not args.yes:
        print(f"Більше за ліміт {limit} — потрібне підтвердження (--yes).")
        sys.exit(2)

    # ---- Підбір на val ----
    val_c = components(cascade, val_v)
    grid = []
    for gate_l2 in (False, True):
        for g in GAMMAS:
            if g is None and gate_l2:
                continue
            row = {"gamma": g, "gate_l2": gate_l2}
            for (kind, p), (df, comp) in val_c.items():
                o = Cascade.apply_thresholds(comp, tau2, tau3, g, gate_l2)
                row[f"{kind}_{p}"] = summarize(df["label"], o["category"])["macro_f1"]
                row[f"llm_{kind}_{p}"] = round((o["level"] >= 3).mean(), 4)
            grid.append(row)
    grid = pd.DataFrame(grid)
    noisy = [f"{k}_{p}" for k, p in VAL_SETTINGS if k != "clean"]
    grid["mean_noisy"] = grid[noisy].mean(axis=1).round(4)
    base_clean = grid.loc[grid.gamma.isna(), "clean_0.0"].iloc[0]
    ok = grid[grid["clean_0.0"] >= base_clean - TOL]
    best = ok.sort_values(["mean_noisy", "llm_clean_0.0"], ascending=[False, True]).iloc[0]
    gamma = None if pd.isna(best.gamma) else float(best.gamma)
    gate_l2 = bool(best.gate_l2)
    print("\nСітка на val (macro-F1):")
    print(grid[["gamma", "gate_l2", "clean_0.0"] + noisy + ["mean_noisy", "llm_clean_0.0"]].to_string(index=False))
    print(f"\nОбрано на val: γ = {gamma}, перевірка рівня 2 = {gate_l2}")

    # ---- Фінальна оцінка на test ----
    rows = []
    for (kind, p), (df, comp) in components(cascade, test_v).items():
        gold = df["label"]
        base = Cascade.apply_thresholds(comp, tau2, tau3)
        gated = Cascade.apply_thresholds(comp, tau2, tau3, gamma, gate_l2)
        llm_only = comp["l3_category"]
        mc = mcnemar_test(gold, gated["category"], llm_only)
        mb = mcnemar_test(gold, gated["category"], base["category"])
        auto = gated["level"] <= 3
        rows.append({
            "kind": kind, "p": p,
            "base_macro_f1": summarize(gold, base["category"])["macro_f1"],
            "gated_macro_f1": summarize(gold, gated["category"])["macro_f1"],
            "llm_only_macro_f1": summarize(gold, llm_only)["macro_f1"],
            "base_llm_share": round((base["level"] >= 3).mean(), 4),
            "gated_llm_share": round((gated["level"] >= 3).mean(), 4),
            "gated_share_l4": round((gated["level"] == 4).mean(), 4),
            "gated_acc_auto": round((gated["category"][auto] == gold[auto]).mean(), 4),
            "p_vs_llm_only": mc["p_value"], "only_gated_vs_llm": mc["only_a_correct"],
            "only_llm_vs_gated": mc["only_b_correct"],
            "p_vs_base": mb["p_value"], "only_gated_vs_base": mb["only_a_correct"],
            "only_base_vs_gated": mb["only_b_correct"],
        })
        r = rows[-1]
        print(f"{kind:7} p={p:<4} база={r['base_macro_f1']:.3f} з перевіркою={r['gated_macro_f1']:.3f} "
              f"LLM-only={r['llm_only_macro_f1']:.3f} | до LLM {r['base_llm_share']:.1%}→{r['gated_llm_share']:.1%} "
              f"| p(vs LLM-only)={r['p_vs_llm_only']:.3f} p(vs база)={r['p_vs_base']:.3f}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / s["paths"]["results_dir"]
    grid.to_csv(out / f"e8b_grid_val_{stamp}.csv", index=False)
    pd.DataFrame(rows).to_csv(out / f"e8b_test_{stamp}.csv", index=False)
    with open(out / f"e8b_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({"date": stamp, "gamma": gamma, "gate_l2": gate_l2, "tol": TOL, "tau2": tau2, "tau3": tau3,
                   "val_settings": VAL_SETTINGS, "results_test": rows}, f, ensure_ascii=False, indent=2, default=float)
    print("Збережено:", out / f"e8b_test_{stamp}.csv")


if __name__ == "__main__":
    main()
