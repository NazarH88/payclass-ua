"""Кеш відповідей API у SQLite: однаковий запит ніколи не оплачується двічі.

Ключ = sha256(модель + версія промпту + текст запиту). Якщо змінюється промпт —
змінюйте prompt_version, і кеш автоматично стане «новим».
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "cache" / "api_cache.sqlite"


def make_key(model: str, prompt_version: str, payload: str) -> str:
    return hashlib.sha256(f"{model}\x1f{prompt_version}\x1f{payload}".encode()).hexdigest()


class ApiCache:
    """Простий key-value кеш: ключ → JSON-відповідь + кількість токенів."""

    def __init__(self, path: Path = DEFAULT_DB) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + замок — щоб кеш можна було використовувати з кількох потоків
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, prompt_version TEXT,"
            " response TEXT, tokens_in INTEGER, tokens_out INTEGER, created REAL)"
        )

    def get(self, key: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, model: str, prompt_version: str, response: dict,
            tokens_in: int, tokens_out: int) -> None:
        with self.lock:
            self._insert(key, model, prompt_version, response, tokens_in, tokens_out)

    def _insert(self, key: str, model: str, prompt_version: str, response: dict,
                tokens_in: int, tokens_out: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, model, prompt_version, json.dumps(response, ensure_ascii=False),
             tokens_in, tokens_out, time.time()),
        )
        self.conn.commit()
