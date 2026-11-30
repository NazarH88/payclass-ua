"""Ембединги OpenAI (text-embedding-3-small) з кешуванням у SQLite.

Кожен текст ембедиться один раз: вектор зберігається як float32 BLOB (ключ — модель + текст).
Тексти проходять знеособлення перед відправкою.

Запуск (оцінка вартості без запитів):
    .venv/bin/python -m core.embed --estimate
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sqlite3
import threading

import numpy as np
import pandas as pd
import tiktoken

from core.anonymize import anonymize_text
from core.config import ROOT, cost_usd, load_settings
from core.llm import get_client

log = logging.getLogger(__name__)
BATCH = 256  # текстів в одному запиті до API


class EmbeddingCache:
    def __init__(self) -> None:
        path = ROOT / load_settings()["paths"]["cache_db"]
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb_cache (key TEXT PRIMARY KEY, vec BLOB)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha256(f"{model}\x1f{text}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        with self.lock:
            rows = []
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                q = f"SELECT key, vec FROM emb_cache WHERE key IN ({','.join('?' * len(chunk))})"
                rows += self.conn.execute(q, chunk).fetchall()
        return {k: np.frombuffer(v, dtype=np.float32) for k, v in rows}

    def put_many(self, items: list[tuple[str, np.ndarray]]) -> None:
        with self.lock:
            self.conn.executemany("INSERT OR REPLACE INTO emb_cache VALUES (?, ?)",
                                  [(k, v.astype(np.float32).tobytes()) for k, v in items])
            self.conn.commit()


def count_tokens(texts: list[str]) -> int:
    enc = tiktoken.get_encoding("cl100k_base")  # токенізатор моделей text-embedding-3
    return sum(len(enc.encode(t)) for t in texts)


def embed_texts(texts: list[str], model: str | None = None) -> tuple[np.ndarray, dict]:
    """Повертає матрицю ембедингів (n × dim) і статистику (нові/кешовані, токени, вартість)."""
    model = model or load_settings()["models"]["embedding"]
    texts = [anonymize_text(t) or "" for t in texts]
    cache = EmbeddingCache()
    keys = [cache.key(model, t) for t in texts]
    found = cache.get_many(list(dict.fromkeys(keys)))

    missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in found))
    tokens = 0
    for i in range(0, len(missing), BATCH):
        chunk = missing[i:i + BATCH]
        resp = get_client().embeddings.create(model=model, input=chunk)
        tokens += resp.usage.prompt_tokens
        new = [(cache.key(model, t), np.array(d.embedding, dtype=np.float32)) for t, d in zip(chunk, resp.data)]
        cache.put_many(new)
        found.update(dict(new))

    stats = {"n": len(texts), "new_texts": len(missing), "from_cache": len(texts) - len(missing),
             "tokens": tokens, "cost_usd": round(cost_usd(model, tokens, 0), 6)}
    return np.vstack([found[k] for k in keys]), stats


def main() -> None:
    from core.clf import tx_to_embed_text
    p = argparse.ArgumentParser()
    p.add_argument("--estimate", action="store_true", help="оцінити кількість токенів і вартість (без запитів)")
    args = p.parse_args()
    if args.estimate:
        df = pd.read_csv(ROOT / "data" / "processed" / "transactions.csv")
        texts = tx_to_embed_text(df).map(anonymize_text).tolist()
        unique = list(dict.fromkeys(texts))
        tok = count_tokens(unique)
        model = load_settings()["models"]["embedding"]
        print(f"Транзакцій: {len(texts)}, унікальних текстів: {len(unique)}, "
              f"запитів до API: {-(-len(unique) // BATCH)}, токенів: ~{tok}, "
              f"вартість: ~${cost_usd(model, tok, 0):.5f}")


if __name__ == "__main__":
    main()
