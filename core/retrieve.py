"""Пошук найближчих розмічених прикладів для RAG (рівень 3) і вибір few-shot прикладів.

База прикладів — навчальна вибірка (train) + виправлення експерта (рівень 4, пізніше).
Подібність — косинусна, у NumPy: ембединги нормалізуються, тож косинус = скалярний добуток.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.clf import tx_to_embed_text_plain
from core.embed import embed_texts

EXAMPLE_COLUMNS = ["tx_id", "text", "mcc", "amount", "label"]


def _normalize(X: np.ndarray) -> np.ndarray:
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)


class ExampleStore:
    """Сховище розмічених прикладів з їхніми ембедингами."""

    def __init__(self, examples: pd.DataFrame) -> None:
        self.df = examples[EXAMPLE_COLUMNS].reset_index(drop=True)
        X, _ = embed_texts(tx_to_embed_text_plain(self.df).tolist())
        self.X = _normalize(X)

    def add(self, examples: pd.DataFrame) -> None:
        """Додати нові приклади (напр. виправлення експерта з черги перевірки)."""
        X, _ = embed_texts(tx_to_embed_text_plain(examples).tolist())
        self.df = pd.concat([self.df, examples[EXAMPLE_COLUMNS]], ignore_index=True)
        self.X = np.vstack([self.X, _normalize(X)])

    def nearest(self, query: np.ndarray, k: int, query_mcc: list | None = None,
                mcc_boost: float = 0.0) -> list[list[dict]]:
        """Для кожного запиту — k найближчих прикладів (з полем similarity), від найсхожішого.
        mcc_boost — бонус до подібності, якщо MCC прикладу збігається з MCC запиту
        (ембединг погано розрізняє короткі назви брендів, а MCC — сильна ознака).
        Однакові описи не дублюються: беремо різноманітніші приклади."""
        sims = _normalize(np.atleast_2d(query)) @ self.X.T
        if mcc_boost and query_mcc is not None:
            ex_mcc = self.df["mcc"].to_numpy()
            same = np.array([[m == m and m == e for e in ex_mcc] for m in query_mcc], dtype=float)
            sims = sims + mcc_boost * same
        out = []
        for row in sims:
            picked, seen = [], set()
            for i in np.argsort(-row):
                text = self.df.at[i, "text"]
                if text in seen:
                    continue
                seen.add(text)
                picked.append({**self.df.iloc[i].to_dict(), "similarity": round(float(row[i]), 3)})
                if len(picked) == k:
                    break
            out.append(picked)
        return out

    def class_medoids(self) -> list[dict]:
        """Few-shot: по одному «найтиповішому» прикладу на клас — найближчому до центру класу."""
        result = []
        for label, idx in self.df.groupby("label").groups.items():
            idx = np.asarray(list(idx))
            centroid = _normalize(self.X[idx].mean(0, keepdims=True))
            best = idx[np.argmax(self.X[idx] @ centroid.ravel())]
            result.append(self.df.iloc[best].to_dict())
        return result
