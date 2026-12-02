"""Рівень 2 каскаду та базові класифікатори.

- TfidfClassifier — базовий метод E1: символьні n-грами опису + токени MCC і знаку суми → LogReg.
- EmbeddingClassifier — рівень 2: [ембединг опису ⊕ one-hot MCC ⊕ знак суми] → LogisticRegression
  + CalibratedClassifierCV. (На val ембединг, де MCC вписано в текст, дав macro-F1 0,70;
  MCC як окрема one-hot ознака — 0,94: ембединг погано «розуміє» числові коди.)
  Калібрування потрібне, щоб «впевненість 0,9» справді означала ~90% правильних відповідей —
  тоді поріг τ2 має зміст.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, normalize


def tx_to_text(df: pd.DataFrame) -> pd.Series:
    """Текст для TF-IDF: опис + службові токени MCC і напрямку платежу."""
    mcc = df["mcc"].map(lambda m: f"mcc{int(m)}" if m == m and m is not None else "mccnone")
    sign = np.where(df["amount"] > 0, "дохід", "витрата")
    return df["text"].fillna("").str.lower() + " " + mcc + " " + sign + " " + df["tx_type"].fillna("")


def tx_to_embed_text(df: pd.DataFrame) -> pd.Series:
    """Варіант ембедингу «опис + MCC + напрямок одним текстом» (абляція; гірший за one-hot)."""
    mcc = df["mcc"].map(lambda m: f"MCC {int(m)}" if m == m and m is not None else "MCC немає")
    sign = np.where(df["amount"] > 0, "надходження", "витрата")
    return df["text"].fillna("") + " | " + mcc + " | " + sign


class TfidfClassifier:
    def __init__(self, C: float = 10.0) -> None:
        self.model = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True),
            LogisticRegression(C=C, max_iter=3000, class_weight="balanced"),
        )

    def fit(self, df: pd.DataFrame) -> "TfidfClassifier":
        self.model.fit(tx_to_text(df), df["label"])
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        proba = self.model.predict_proba(tx_to_text(df))
        classes = self.model.classes_
        return classes[proba.argmax(1)], proba.max(1)


def tx_to_embed_text_plain(df: pd.DataFrame) -> pd.Series:
    """Текст для ембедингу рівня 2: лише знеособлений опис."""
    return df["text"].fillna("")


class EmbeddingClassifier:
    """LogReg на [нормалізований ембединг ⊕ one-hot MCC ⊕ знак суми] + калібрування (sigmoid, 5 фолдів).
    use_tabular=False — лише ембединг (для абляції)."""

    def __init__(self, C: float = 10.0, calibrate: bool = True, use_tabular: bool = True,
                 use_mcc: bool = True) -> None:
        base = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        self.model = CalibratedClassifierCV(base, method="sigmoid", cv=5) if calibrate else base
        self.use_tabular = use_tabular
        self.use_mcc = use_mcc  # False — «текстова» модель: опис + знак суми, без MCC (для перевірки узгодженості)
        self.onehot = OneHotEncoder(handle_unknown="ignore")  # MCC, яких не було в train → нулі

    def _features(self, X: np.ndarray, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        X = normalize(X)
        if not self.use_tabular:
            return X
        sign = (df["amount"].to_numpy() > 0).astype(float)[:, None]
        if not self.use_mcc:
            return np.hstack([X, sign])
        mcc = df[["mcc"]].fillna(-1)
        oh = (self.onehot.fit_transform(mcc) if fit else self.onehot.transform(mcc)).toarray()
        return np.hstack([X, oh, sign])

    def fit(self, X: np.ndarray, df: pd.DataFrame) -> "EmbeddingClassifier":
        self.model.fit(self._features(X, df, fit=True), df["label"])
        return self

    def predict(self, X: np.ndarray, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        proba = self.model.predict_proba(self._features(X, df))
        return self.model.classes_[proba.argmax(1)], proba.max(1)
