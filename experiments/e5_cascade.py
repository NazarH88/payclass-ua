"""E5: каскад — підбір τ2, τ3 на val, фінальна оцінка на test, тест Мак-Немара проти LLM-only.

Правила вибору порогів (лише на val):
  τ2 — найменша частка звернень до LLM за умови, що macro-F1 каскаду ≥ macro-F1 LLM-only − TOL;
  τ3 — найменший поріг, за якого точність відповідей LLM з впевненістю ≥ τ3 на ВСІЙ val ≥ L3_MIN_ACC
       (менший τ3 → менша черга експерта). Оцінюється на всіх 250 відповідях LLM, а не лише на тих
       ~30, що дійшли до рівня 3, — інакше оцінка нестабільна.
На рівні 4 автоматичною відповіддю лишається прогноз LLM (основний режим порівняння);
окремо звітується варіант «з експертом» (рівень 4 виправлено до еталону).

Запуск:
    .venv/bin/python -m experiments.e5_cascade
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

from core.cascade import Cascade
from core.config import ROOT, cost_usd, load_settings
from experiments.evaluate import summarize

TAU2_GRID = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01]  # 1.01 = рівень 2 вимкнено
TAU3_GRID = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
TOL = 0.005        # допустиме відставання macro-F1 від LLM-only на val
L3_MIN_ACC = 0.99  # мінімальна точність автоматично прийнятих відповідей рівня 3 на val
PREDS = ROOT / "experiments" / "results" / "preds"


def evaluate(comp: pd.DataFrame, gold: pd.Series, tau2: float, tau3: float) -> dict:
    out = Cascade.apply_thresholds(comp, tau2, tau3)
    lvl = out["level"]
    auto = lvl <= 3
    l3 = lvl == 3
    with_expert = out["category"].where(lvl < 4, gold)
    m = summarize(gold, out["category"], out["confidence"])
    return {
        "tau2": tau2, "tau3": tau3, **m,
        "macro_f1_with_expert": summarize(gold, with_expert)["macro_f1"],
        "llm_share": round((lvl >= 3).mean(), 4),
        "share_l1": round((lvl == 1).mean(), 4), "share_l2": round((lvl == 2).mean(), 4),
        "share_l3": round(l3.mean(), 4), "share_l4_expert": round((lvl == 4).mean(), 4),
        "acc_auto": round((out["category"][auto] == gold[auto]).mean(), 4),
        "acc_l3_accepted": round((out["category"][l3] == gold[l3]).mean(), 4) if l3.any() else None,
    }


def mcnemar_test(gold, pred_a, pred_b) -> dict:
    """Точний тест Мак-Немара: чи відрізняється частка помилок двох методів на тих самих транзакціях."""
    a, b = np.asarray(pred_a) == np.asarray(gold), np.asarray(pred_b) == np.asarray(gold)
    table = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    res = mcnemar(table, exact=True)
    return {"table": table, "only_a_correct": table[0][1], "only_b_correct": table[1][0],
            "p_value": round(float(res.pvalue), 4), "significant_0.05": bool(res.pvalue < 0.05)}


def main() -> None:
    s = load_settings()
    d = {k: pd.read_csv(ROOT / "data" / "labeled" / f"{k}.csv") for k in ("train", "val", "test")}
    cascade = Cascade(d["train"])

    comps = {}
    for split in ("val", "test"):
        df = d[split]
        comps[split] = cascade.level12(df).join(cascade.level3(df))  # LLM для всіх — для сітки (з кешу)
    llm_only_val = summarize(d["val"].label, comps["val"]["l3_category"])

    # ---- Сітка на val ----
    grid = pd.DataFrame([evaluate(comps["val"], d["val"].label, t2, t3) for t2 in TAU2_GRID for t3 in TAU3_GRID])
    ok_t2 = grid[grid.macro_f1 >= llm_only_val["macro_f1"] - TOL]
    tau2 = float(ok_t2.sort_values(["llm_share", "macro_f1"], ascending=[True, False]).iloc[0].tau2)
    v3 = comps["val"]
    l3_ok = (v3["l3_category"] == d["val"].label).to_numpy()
    l3_conf = v3["l3_conf"].astype(float).to_numpy()
    tau3_table = [{"tau3": t, "share": round((l3_conf >= t).mean(), 4),
                   "acc": round(l3_ok[l3_conf >= t].mean(), 4)} for t in TAU3_GRID]
    ok_t3 = [r["tau3"] for r in tau3_table if r["acc"] >= L3_MIN_ACC]
    tau3 = float(min(ok_t3)) if ok_t3 else max(TAU3_GRID)

    # ---- Фінальна оцінка на test ----
    gold = d["test"].label
    test_c = evaluate(comps["test"], gold, tau2, tau3)
    pred_c = Cascade.apply_thresholds(comps["test"], tau2, tau3)
    rag_only = comps["test"]["l3_category"]
    zs_only = pd.read_csv(PREDS / "zs_nano_test.csv").set_index("tx_id").loc[d["test"].tx_id, "category"].to_numpy()

    # Вартість на 1000 транзакцій: LLM лише для частки llm_share + ембединги для всіх
    c3 = comps["test"]
    llm_cost_tx = cost_usd(s["models"]["primary"], int(c3.tokens_in.sum()), int(c3.tokens_out.sum()),
                           int(c3.cached_in.sum())) / len(c3)
    emb_cost_tx = cost_usd(s["models"]["embedding"], 15, 0)  # ~15 токенів на опис
    zs = pd.read_csv(PREDS / "zs_nano_test.csv")
    zs_cost_tx = cost_usd(s["models"]["primary"], int(zs.tokens_in.sum()), int(zs.tokens_out.sum()),
                          int(zs.cached_in.sum())) / len(zs)

    results = {
        "date": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "selection": {"tau2": tau2, "tau3": tau3, "tol": TOL, "l3_min_acc": L3_MIN_ACC,
                      "llm_only_val": llm_only_val, "tau3_table_val_all_llm": tau3_table},
        "val_at_selected": grid[(grid.tau2 == tau2) & (grid.tau3 == tau3)].iloc[0].to_dict(),
        "test": {
            "cascade": test_c,
            "llm_only_rag3": summarize(gold, rag_only, c3["l3_conf"].astype(float)),
            "llm_only_zero_shot": summarize(gold, zs_only),
            "mcnemar_cascade_vs_rag3": mcnemar_test(gold, pred_c["category"], rag_only),
            "mcnemar_cascade_vs_zero_shot": mcnemar_test(gold, pred_c["category"], zs_only),
            "cost_per_1000_usd": {
                "cascade": round(1000 * (test_c["llm_share"] * llm_cost_tx + emb_cost_tx), 4),
                "llm_only_rag3": round(1000 * (llm_cost_tx + emb_cost_tx), 4),
                "llm_only_zero_shot": round(1000 * zs_cost_tx, 4),
            },
        },
        "config": {"model": s["models"]["primary"], "rag_k": s["cascade"]["rag_k"],
                   "rag_mcc_boost": s["cascade"]["rag_mcc_boost"], "l2_C": s["cascade"]["l2_C"]},
    }

    out_dir = ROOT / s["paths"]["results_dir"]
    stamp = results["date"]
    grid.to_csv(out_dir / f"e5_grid_val_{stamp}.csv", index=False)
    d["test"][["tx_id", "label"]].join(pred_c.reset_index(drop=True)).to_csv(PREDS / "cascade_test.csv", index=False)
    with open(out_dir / f"e5_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)

    # ---- Звіт ----
    piv = grid.pivot(index="tau2", columns="tau3", values="macro_f1")
    print("val macro-F1 (рядки τ2, стовпці τ3):\n" + piv.round(3).to_string())
    print("\nval частка звернень до LLM за τ2:", grid.groupby("tau2").llm_share.first().to_dict())
    print(f"\nLLM-only (RAG k=3) на val: {llm_only_val}")
    print("τ3 на всіх відповідях LLM (val):", tau3_table)
    print(f"Обрано: τ2 = {tau2}, τ3 = {tau3}")
    print("\n=== TEST ===")
    print(json.dumps(results["test"], ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
