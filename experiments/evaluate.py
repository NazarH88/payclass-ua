"""Метрики якості класифікації: macro-F1, accuracy, F1 за класами, ECE."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from core.config import category_names


def expected_calibration_error(y_true, y_pred, confidence, n_bins: int = 10) -> float:
    """ECE: наскільки впевненість моделі збігається з реальною точністю.
    Ділимо прогнози на 10 кошиків за впевненістю; ECE = зважена середня |точність − впевненість|."""
    y_true, y_pred, conf = np.asarray(y_true), np.asarray(y_pred), np.asarray(confidence, dtype=float)
    correct = (y_true == y_pred).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def summarize(y_true, y_pred, confidence=None) -> dict:
    """Основні метрики. Macro-F1 рахується за всіма 14 класами таксономії."""
    labels = category_names()
    m = {
        "n": int(len(y_true)),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 4),
    }
    if confidence is not None:
        m["ece"] = round(expected_calibration_error(y_true, y_pred, confidence), 4)
    return m


def per_class_f1(y_true, y_pred) -> pd.Series:
    labels = category_names()
    return pd.Series(f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0), index=labels).round(3)
