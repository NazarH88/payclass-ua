"""Сховище для інтерфейсу (SQLite): результати класифікації та виправлення експерта.

Таблиці:
    results     — класифіковані транзакції (знеособлені), ключ tx_id;
    corrections — виправлення з черги перевірки (рівень 4) → поповнюють базу прикладів RAG.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from core.config import ROOT

DB_PATH = ROOT / "data" / "processed" / "app.sqlite"  # *.sqlite у .gitignore


def _conn(path: Path | None = None) -> sqlite3.Connection:
    path = path or DB_PATH  # шлях читається під час виклику (можна підмінити в тестах)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def _table_exists(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def load_results() -> pd.DataFrame:
    with _conn() as con:
        if not _table_exists(con, "results"):
            return pd.DataFrame()
        df = pd.read_sql("SELECT * FROM results", con, parse_dates=["date"])
    return df


def save_results(new: pd.DataFrame) -> None:
    """Додає/оновлює результати (за tx_id — новіші записи замінюють старі)."""
    old = load_results()
    df = pd.concat([old, new], ignore_index=True) if len(old) else new.copy()
    df = df.drop_duplicates("tx_id", keep="last")
    with _conn() as con:
        df.to_sql("results", con, if_exists="replace", index=False)


def clear_results() -> None:
    with _conn() as con:
        con.execute("DROP TABLE IF EXISTS results")


def load_corrections() -> pd.DataFrame:
    with _conn() as con:
        if not _table_exists(con, "corrections"):
            return pd.DataFrame(columns=["tx_id", "text", "mcc", "amount", "label", "corrected_at"])
        return pd.read_sql("SELECT * FROM corrections", con)


def save_corrections(rows: pd.DataFrame) -> None:
    """rows: tx_id, text, mcc, amount, label. Також оновлює категорію в results."""
    rows = rows.assign(corrected_at=datetime.now().isoformat(timespec="seconds"))
    old = load_corrections()
    allc = pd.concat([old, rows], ignore_index=True).drop_duplicates("tx_id", keep="last")
    with _conn() as con:
        allc.to_sql("corrections", con, if_exists="replace", index=False)
        if _table_exists(con, "results"):
            con.executemany(
                "UPDATE results SET category = ?, confidence = 1.0, reviewed = 1 WHERE tx_id = ?",
                list(zip(rows["label"], rows["tx_id"])))
