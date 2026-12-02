"""E8: стійкість каскаду до відсутніх і неправильних MCC.

Навіщо: у синтетичних даних MCC дуже «чисті», тому правила рівня 1 працюють майже ідеально.
У реальних виписках MCC буває відсутній (ПриватБанк не показує його взагалі) або неточний.
Перевіряємо, чи зберігається висновок гіпотези, коли MCC зіпсовано.

Протокол:
- моделі (правила, рівень 2, база прикладів RAG) навчені на ЧИСТІЙ навчальній вибірці;
- пороги τ2, τ3 — ті самі, що обрані на val в E5 (під шум не підлаштовуються);
- MCC псується лише в тестовій вибірці, у випадково обраній частці p транзакцій (seed = 42):
    missing — MCC видаляється;   wrong — замінюється випадковим ІНШИМ кодом з навчальної вибірки;
- для кожного варіанта: каскад проти LLM-only (LLM + RAG для кожної транзакції),
  macro-F1, тест Мак-Немара, частка звернень до LLM, частка до експерта, вартість.

Запуск:
    .venv/bin/python -m experiments.e8_mcc_noise --estimate            # лише оцінка нових запитів
    .venv/bin/python -m experiments.e8_mcc_noise --only missing:0.1    # пілот одного варіанта
    .venv/bin/python -m experiments.e8_mcc_noise --yes                 # повний прогін
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from core.cascade import Cascade, estimate_llm_cost
from core.config import ROOT, cost_usd, load_settings
from experiments.e5_cascade import mcnemar_test
from experiments.evaluate import summarize

SETTINGS = [("clean", 0.0), ("missing", 0.1), ("missing", 0.25), ("missing", 0.5), ("missing", 1.0),
            ("wrong", 0.1), ("wrong", 0.25), ("wrong", 0.5)]
PREDS = ROOT / "experiments" / "results" / "preds"


def perturb(df: pd.DataFrame, kind: str, p: float, train_mcc: np.ndarray, seed: int) -> pd.DataFrame:
    """Псує MCC у частці p транзакцій. Однаковий seed → однакові транзакції для всіх методів."""
    out = df.copy()
    if kind == "clean" or p == 0:
        return out
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(out), size=int(round(p * len(out))), replace=False)
    if kind == "missing":
        out.loc[out.index[idx], "mcc"] = np.nan
    elif kind == "wrong":
        for i in idx:
            true = out.iat[i, out.columns.get_loc("mcc")]
            choices = train_mcc[train_mcc != true]
            out.iat[i, out.columns.get_loc("mcc")] = rng.choice(choices)
    return out


def parse_only(value: str) -> list[tuple[str, float]]:
    kind, p = value.split(":")
    return [(kind, float(p))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true", help="лише порахувати нові запити й вартість")
    ap.add_argument("--only", type=parse_only, help="один варіант, напр. missing:0.1")
    ap.add_argument("--yes", action="store_true", help="підтвердження прогону > ліміту")
    args = ap.parse_args()

    s = load_settings()
    seed, limit = s["data"]["seed"], s["safety"]["confirm_above_n"]
    tau2, tau3 = s["cascade"]["tau2"], s["cascade"]["tau3"]
    train = pd.read_csv(ROOT / "data" / "labeled" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "labeled" / "test.csv")
    train_mcc = np.unique(train["mcc"].dropna().to_numpy())
    cascade = Cascade(train)
    settings = args.only or SETTINGS

    # ---- Оцінка нових запитів (LLM-only потребує LLM для всіх; каскад — підмножина тих самих запитів) ----
    variants = {(k, p): perturb(test, k, p, train_mcc, seed) for k, p in settings}
    new = {kp: cascade.count_uncached(df) for kp, df in variants.items()}
    total = sum(new.values())
    print("Нових запитів до LLM за варіантами:", {f"{k}:{p}": n for (k, p), n in new.items()})
    print(f"Усього нових запитів: {total} ≈ ${estimate_llm_cost(total):.3f} (решта — з кешу)")
    if args.estimate:
        return
    if total > limit and not args.yes:
        print(f"Більше за ліміт {limit} — потрібне підтвердження (--yes).")
        sys.exit(2)

    # ---- Прогін ----
    rows = []
    PREDS.mkdir(parents=True, exist_ok=True)
    for (kind, p), df in variants.items():
        comp = cascade.level12(df).join(cascade.level3(df))      # LLM для всіх — це і є LLM-only
        casc = Cascade.apply_thresholds(comp, tau2, tau3)
        gold = df["label"]
        llm_only = comp["l3_category"]
        lvl = casc["level"]
        auto = lvl <= 3
        llm_tx = cost_usd(s["models"]["primary"], int(comp.tokens_in.sum()), int(comp.tokens_out.sum()),
                          int(comp.cached_in.sum())) / len(df)
        mc = mcnemar_test(gold, casc["category"], llm_only)
        m_c, m_l = summarize(gold, casc["category"]), summarize(gold, llm_only)
        rows.append({
            "kind": kind, "p": p, "n_perturbed": int(round(p * len(df))) if kind != "clean" else 0,
            "cascade_macro_f1": m_c["macro_f1"], "cascade_accuracy": m_c["accuracy"],
            "llm_only_macro_f1": m_l["macro_f1"], "llm_only_accuracy": m_l["accuracy"],
            "delta_macro_f1": round(m_c["macro_f1"] - m_l["macro_f1"], 4),
            "mcnemar_only_cascade": mc["only_a_correct"], "mcnemar_only_llm": mc["only_b_correct"],
            "mcnemar_p": mc["p_value"],
            "share_l1": round((lvl == 1).mean(), 4), "share_l2": round((lvl == 2).mean(), 4),
            "share_l3": round((lvl == 3).mean(), 4), "share_l4": round((lvl == 4).mean(), 4),
            "llm_share": round((lvl >= 3).mean(), 4),
            "acc_auto": round((casc["category"][auto] == gold[auto]).mean(), 4),
            "cost_1000_cascade": round(1000 * (lvl >= 3).mean() * llm_tx, 4),
            "cost_1000_llm_only": round(1000 * llm_tx, 4),
        })
        pd.DataFrame({"tx_id": df["tx_id"], "gold": gold, "mcc": df["mcc"], "cascade_pred": casc["category"],
                      "cascade_level": lvl, "llm_only_pred": llm_only}).to_csv(
            PREDS / f"e8_{kind}_{p}.csv", index=False)
        r = rows[-1]
        print(f"{kind:7} p={p:<4} каскад={r['cascade_macro_f1']:.3f} LLM-only={r['llm_only_macro_f1']:.3f} "
              f"Δ={r['delta_macro_f1']:+.3f} p(МН)={r['mcnemar_p']:.3f} до LLM={r['llm_share']:.1%} "
              f"до експерта={r['share_l4']:.1%} точн.авто={r['acc_auto']:.3f}")

    if args.only:
        return  # пілот не зберігаємо як результат експерименту
    table = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / s["paths"]["results_dir"]
    table.to_csv(out / f"e8_mcc_noise_{stamp}.csv", index=False)
    with open(out / f"e8_mcc_noise_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({"date": stamp, "seed": seed, "tau2": tau2, "tau3": tau3, "model": s["models"]["primary"],
                   "prompt_version": s["llm"]["prompt_version"], "rag_k": s["cascade"]["rag_k"],
                   "rag_mcc_boost": s["cascade"]["rag_mcc_boost"], "results": rows},
                  f, ensure_ascii=False, indent=2, default=float)
    print("Збережено:", out / f"e8_mcc_noise_{stamp}.csv")


if __name__ == "__main__":
    main()
