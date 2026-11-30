"""Гібридний каскад класифікації транзакцій (ядро методу).

    Рівень 1: правила (ключові слова + MCC)          → confidence 1.0
    Рівень 2: ембединги + MCC → LogReg (калібр.)      → приймаємо, якщо p ≥ τ2
    Рівень 3: LLM + RAG (k найближчих прикладів)       → приймаємо, якщо p ≥ τ3
    Рівень 4: експерт — решта йде в чергу перевірки; як автоматична відповідь
              лишається прогноз LLM (його й бачить експерт як підказку).

LLM викликається ЛИШЕ для транзакцій, які не закрили рівні 1–2, — у цьому економія.

Для експериментів зручно спершу порахувати «компоненти» (відповіді всіх рівнів),
а потім швидко застосовувати різні пороги (apply_thresholds) без нових запитів.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from core.clf import EmbeddingClassifier, tx_to_embed_text_plain
from core.config import load_settings
from core.embed import embed_texts
from core.llm import classify, default_prompt_version
from core.retrieve import ExampleStore
from core.rules import apply_rules_df

log = logging.getLogger(__name__)


# Середні показники запиту рівня 3 (з E4: RAG k=3, nano) — для оцінки вартості перед запуском
AVG_TOKENS_IN, AVG_CACHED_SHARE, AVG_TOKENS_OUT = 2150, 0.85, 22


def estimate_llm_cost(n_requests: int) -> float:
    from core.config import cost_usd
    model = load_settings()["models"]["primary"]
    tin = AVG_TOKENS_IN * n_requests
    return cost_usd(model, tin, AVG_TOKENS_OUT * n_requests, int(tin * AVG_CACHED_SHARE))


class Cascade:
    def __init__(self, train: pd.DataFrame, tau2: float | None = None, tau3: float | None = None) -> None:
        s = load_settings()
        self.tau2 = tau2 if tau2 is not None else s["cascade"]["tau2"]
        self.tau3 = tau3 if tau3 is not None else s["cascade"]["tau3"]
        self.k = s["cascade"]["rag_k"]
        self.mcc_boost = s["cascade"]["rag_mcc_boost"]
        self.model = s["models"]["primary"]
        X, _ = embed_texts(tx_to_embed_text_plain(train).tolist())
        self.l2 = EmbeddingClassifier(C=s["cascade"]["l2_C"]).fit(X, train)
        self.store = ExampleStore(train)

    # ---------- компоненти ----------

    def level12(self, df: pd.DataFrame) -> pd.DataFrame:
        """Відповіді рівнів 1 і 2 (без LLM)."""
        out = pd.DataFrame(index=df.index)
        rules = apply_rules_df(df)
        out["l1_category"], out["l1_rule"] = rules["category"], rules["rule_id"]
        X, _ = embed_texts(tx_to_embed_text_plain(df).tolist())
        out["l2_category"], out["l2_conf"] = self.l2.predict(X, df)
        return out

    def level3(self, df: pd.DataFrame, mask: np.ndarray | None = None, workers: int = 8) -> pd.DataFrame:
        """Відповіді LLM + RAG лише для транзакцій з mask (за замовчуванням — для всіх)."""
        mask = np.ones(len(df), bool) if mask is None else np.asarray(mask)
        sub = df[mask]
        X, _ = embed_texts(tx_to_embed_text_plain(sub).tolist())
        examples = self.store.nearest(X, self.k, sub["mcc"].tolist(), self.mcc_boost)
        records = sub.to_dict("records")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(lambda i: classify(records[i], self.model, examples=examples[i]),
                                range(len(records))))
        out = pd.DataFrame(index=df.index, columns=["l3_category", "l3_conf", "l3_latency_ms",
                                                    "tokens_in", "tokens_out", "cached_in"])
        r = pd.DataFrame(res, index=sub.index)
        out.loc[sub.index, "l3_category"] = r["category"]
        out.loc[sub.index, "l3_conf"] = r["confidence"].astype(float)
        out.loc[sub.index, "l3_latency_ms"] = r["latency_ms"]
        for c in ("tokens_in", "tokens_out", "cached_in"):
            out.loc[sub.index, c] = r[c]
        return out

    # ---------- рішення ----------

    @staticmethod
    def apply_thresholds(comp: pd.DataFrame, tau2: float, tau3: float) -> pd.DataFrame:
        """Маршрутизація за порогами. comp — компоненти рівнів 1–3 для всіх транзакцій."""
        level = np.select(
            [comp["l1_category"].notna(),
             comp["l2_conf"] >= tau2,
             comp["l3_conf"].astype(float) >= tau3],
            [1, 2, 3], default=4)
        category = np.select(
            [level == 1, level == 2],
            [comp["l1_category"], comp["l2_category"]],
            default=comp["l3_category"])  # рівні 3 і 4: відповідь LLM
        confidence = np.select(
            [level == 1, level == 2], [1.0, comp["l2_conf"]], default=comp["l3_conf"].astype(float))
        return pd.DataFrame({"category": category, "confidence": confidence, "level": level}, index=comp.index)

    def plan(self, df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Крок 1 робочого режиму: рівні 1–2 і маска транзакцій, яким потрібна LLM
        (дає змогу показати оцінку вартості ДО запитів до API)."""
        comp = self.level12(df)
        need_llm = (comp["l1_category"].isna() & (comp["l2_conf"] < self.tau2)).to_numpy()
        return comp, need_llm

    def finish(self, df: pd.DataFrame, comp: pd.DataFrame, need_llm: np.ndarray) -> pd.DataFrame:
        """Крок 2: LLM лише для need_llm, потім маршрутизація за порогами."""
        comp = comp.join(self.level3(df, need_llm))
        out = self.apply_thresholds(comp, self.tau2, self.tau3)
        out["model"] = np.where(out["level"] >= 3, self.model, None)
        out["prompt_version"] = np.where(out["level"] >= 3, default_prompt_version(), None)
        out["latency_ms"] = comp["l3_latency_ms"]
        out["tokens_in"], out["tokens_out"] = comp["tokens_in"], comp["tokens_out"]
        out["rule_id"] = comp["l1_rule"]
        return out

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Робочий режим цілком: LLM викликається лише там, де потрібно."""
        comp, need_llm = self.plan(df)
        return self.finish(df, comp, need_llm)

    def add_examples(self, examples: pd.DataFrame) -> None:
        """Виправлення експерта → база прикладів RAG (рівень 4 → рівень 3)."""
        if len(examples):
            self.store.add(examples)
