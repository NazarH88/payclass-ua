"""Збирає прогнози ВСІХ методів по кожній транзакції val і test в одну таблицю.

Потрібно для бутстреп-інтервалів, парних тестів, матриць помилок і діаграм надійності.
Нових запитів до API немає: ембединги та відповіді LLM беруться з кешу.

Запуск:
    .venv/bin/python -m experiments.collect_preds
    → experiments/results/preds/all_<split>.csv
"""
from __future__ import annotations

import glob
import json

import pandas as pd

from core.cascade import Cascade
from core.clf import EmbeddingClassifier, TfidfClassifier, tx_to_embed_text_plain
from core.config import ROOT, load_settings
from core.embed import embed_texts
from core.rules import apply_rules_df

PREDS = ROOT / "experiments" / "results" / "preds"
LLM_CONFIGS = ["zs_nano", "zs_mini", "fs_nano", "rag3_nano", "rag5_nano"]


def main() -> None:
    s = load_settings()
    d = {k: pd.read_csv(ROOT / "data" / "labeled" / f"{k}.csv") for k in ("train", "val", "test")}
    e1 = json.load(open(sorted(glob.glob(str(ROOT / "experiments" / "results" / "e1_2*.json")))[-1], encoding="utf-8"))

    tfidf = TfidfClassifier(e1["tfidf_logreg"]["C"]).fit(d["train"])
    Xtr, _ = embed_texts(tx_to_embed_text_plain(d["train"]).tolist())
    emb = EmbeddingClassifier(e1["embedding_logreg"]["C"]).fit(Xtr, d["train"])
    emb_raw = EmbeddingClassifier(e1["embedding_logreg"]["C"], calibrate=False).fit(Xtr, d["train"])
    cascade = Cascade(d["train"])

    for split in ("val", "test"):
        df = d[split]
        out = df[["tx_id", "label", "text", "amount", "mcc", "tx_type"]].rename(columns={"label": "gold"}).copy()
        rules = apply_rules_df(df)
        out["rules_pred"] = rules["category"].fillna("Інше")  # без правила — резервний клас
        out["rules_hit"] = rules["category"].notna()
        out["tfidf_pred"], out["tfidf_conf"] = tfidf.predict(df)
        X, _ = embed_texts(tx_to_embed_text_plain(df).tolist())
        out["emb_pred"], out["emb_conf"] = emb.predict(X, df)
        out["embraw_pred"], out["embraw_conf"] = emb_raw.predict(X, df)
        for cfg in LLM_CONFIGS:
            p = pd.read_csv(PREDS / f"{cfg}_{split}.csv").set_index("tx_id").loc[df["tx_id"]]
            out[f"{cfg}_pred"] = p["category"].to_numpy()
            out[f"{cfg}_conf"] = p["confidence"].to_numpy()
        comp = cascade.level12(df).join(cascade.level3(df))
        casc = Cascade.apply_thresholds(comp, s["cascade"]["tau2"], s["cascade"]["tau3"])
        out["cascade_pred"], out["cascade_conf"], out["cascade_level"] = (
            casc["category"].to_numpy(), casc["confidence"].to_numpy(), casc["level"].to_numpy())
        out.to_csv(PREDS / f"all_{split}.csv", index=False)
        print(f"{split}: {len(out)} транзакцій → {PREDS / f'all_{split}.csv'}")


if __name__ == "__main__":
    main()
