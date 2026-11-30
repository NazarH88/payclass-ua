"""Імпорт банківських виписок (CSV/XLSX) в єдину схему транзакцій.

Єдина схема:
    tx_id, date, amount (від'ємна = витрата), currency, tx_type, mcc, merchant, purpose, label
Додаткові службові колонки: source_bank, bank_category, source_file.

Результат містить НЕзнеособлені описи, тому зберігається лише в data/raw/
(знеособлення — окремий крок, core/anonymize.py).

Запуск:
    .venv/bin/python -m core.ingest data/raw/*.csv data/raw/*.xlsx
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "raw" / "transactions_unified.csv"
SCHEMA = ["tx_id", "date", "amount", "currency", "tx_type", "mcc", "merchant", "purpose", "label"]
EXTRA = ["source_bank", "bank_category", "source_file"]
REQUIRED = ("date", "description", "amount")
HEADER_SCAN_ROWS = 30  # у скільки перших рядків дивитися, шукаючи рядок заголовків

log = logging.getLogger(__name__)


# ---------- Конфігурація ----------

def load_ingest_config(path: Path = ROOT / "config" / "ingest.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _norm(text: object) -> str:
    """Нормалізує назву колонки: нижній регістр, латинська i → кирилична і, без зайвих пробілів."""
    s = str(text).lower().replace("i", "і").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


# ---------- Читання файлу ----------

def read_raw_table(path: Path) -> pd.DataFrame:
    """Читає файл «як є», без заголовків (заголовок шукаємо самі — у виписках над ним буває шапка)."""
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, header=None, dtype=object)
    for enc in ("utf-8-sig", "cp1251"):  # банки віддають CSV то в UTF-8, то в Windows-1251
        try:
            return pd.read_csv(path, header=None, dtype=object, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Не вдалося визначити кодування файлу {path.name}")


def match_columns(header: list[object], aliases: dict[str, list[str]]) -> dict[str, int]:
    """Зіставляє поля схеми з номерами колонок за списками можливих назв."""
    normalized = [_norm(h) for h in header]
    found: dict[str, int] = {}
    for field, names in aliases.items():
        for alias in names or []:
            idx = next((i for i, h in enumerate(normalized)
                        if _norm(alias) in h and i not in found.values()), None)
            if idx is not None:
                found[field] = idx
                break
    return found


def detect_format(raw: pd.DataFrame, profiles: dict) -> tuple[str, int, dict[str, int]]:
    """Знаходить рядок заголовків і профіль банку, для якого є всі обов'язкові колонки."""
    for row_idx in range(min(HEADER_SCAN_ROWS, len(raw))):
        header = raw.iloc[row_idx].tolist()
        for bank, profile in profiles.items():
            cols = match_columns(header, profile["columns"])
            if all(f in cols for f in REQUIRED):
                return bank, row_idx, cols
    raise ValueError("Формат виписки не розпізнано — додайте профіль у config/ingest.yaml")


# ---------- Перетворення значень ----------

def parse_amount(value: object) -> float | None:
    """'−1 234,56' → -1234.56. Числа з Excel повертаються як є."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).replace("\xa0", "").replace(" ", "").replace("−", "-").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse_mcc(value: object) -> int | None:
    amount = parse_amount(value)
    return int(amount) if amount is not None and amount > 0 else None


def currency_from_header(header_name: object) -> str | None:
    """Monobank пише валюту в назві колонки: 'Сума в валюті картки (UAH)'."""
    m = re.search(r"\(([A-Za-z]{3})\)", str(header_name))
    return m.group(1).upper() if m else None


def detect_tx_type(description: str, mcc: int | None, keywords: dict[str, list[str]],
                   default: str = "other") -> str:
    """Тип операції за ключовими словами опису; якщо є MCC — це оплата карткою."""
    text = description.lower()
    for tx_type in ("cash", "p2p", "transfer"):  # порядок важливий: від конкретнішого до загального
        if any(k in text for k in keywords.get(tx_type, [])):
            return tx_type
    if mcc in (6010, 6011):  # MCC видачі готівки
        return "cash"
    return "card" if mcc is not None else default


def bank_from_filename(path: Path) -> str | None:
    """Банк за префіксом назви файлу (mono_*, privat_*). Формат колонок і банк можуть не збігатися,
    напр. синтетична виписка «ПриватБанку» у форматі Monobank."""
    name = path.name.lower()
    for prefix, bank in (("mono", "monobank"), ("privat", "privatbank")):
        if name.startswith(prefix):
            return bank
    return None


def make_tx_ids(df: pd.DataFrame) -> pd.Series:
    """Стабільний id: хеш (банк, дата, сума, опис) + номер повтору для однакових операцій."""
    base = (df["source_bank"] + "|" + df["date"].astype(str) + "|"
            + df["amount"].astype(str) + "|" + df["_description"])
    occurrence = base.groupby(base).cumcount().astype(str)
    return (base + "|" + occurrence).map(lambda s: hashlib.sha1(s.encode()).hexdigest()[:12])


# ---------- Основна логіка ----------

def load_statement(path: Path, config: dict) -> pd.DataFrame:
    """Читає одну виписку й повертає її в єдиній схемі."""
    raw = read_raw_table(path)
    bank, header_row, cols = detect_format(raw, config["profiles"])
    profile = config["profiles"][bank]
    header = raw.iloc[header_row].tolist()
    body = raw.iloc[header_row + 1:].reset_index(drop=True)

    def col(field: str) -> pd.Series:
        return body.iloc[:, cols[field]] if field in cols else pd.Series([None] * len(body))

    df = pd.DataFrame({
        "date": pd.to_datetime(col("date"), format=profile.get("date_format"), errors="coerce"),
        "amount": col("amount").map(parse_amount),
        "_description": col("description").fillna("").astype(str).str.strip(),
        "mcc": col("mcc").map(parse_mcc),
        "bank_category": col("category_bank"),
        "label": col("label"),  # еталонна мітка, якщо є у файлі (інакше порожньо)
    })
    # Якщо дата не підійшла під формат профілю — пробуємо загальний розбір (день першим)
    bad_dates = df["date"].isna()
    if bad_dates.any():
        df.loc[bad_dates, "date"] = pd.to_datetime(col("date")[bad_dates], dayfirst=True, errors="coerce")

    default_currency = currency_from_header(header[cols["amount"]]) or "UAH"
    df["currency"] = col("currency").fillna(default_currency).astype(str).str.upper() \
        if "currency" in cols else default_currency

    # Відкидаємо підсумкові/порожні рядки (без дати або суми)
    before = len(df)
    df = df.dropna(subset=["date", "amount"]).reset_index(drop=True)
    if before - len(df):
        log.info("%s: пропущено %d службових/порожніх рядків", path.name, before - len(df))

    df["mcc"] = df["mcc"].astype("Int64")
    default_type = profile.get("default_tx_type", "other")
    df["tx_type"] = [detect_tx_type(d, m if pd.notna(m) else None, config["tx_type_keywords"], default_type)
                     for d, m in zip(df["_description"], df["mcc"])]
    # Для оплат карткою опис — це назва продавця; для переказів — призначення платежу
    is_card = df["tx_type"].isin(["card", "cash"])
    df["merchant"] = df["_description"].where(is_card)
    df["purpose"] = df["_description"].where(~is_card)
    df["source_bank"] = bank_from_filename(path) or bank
    df["source_file"] = path.name
    df["tx_id"] = make_tx_ids(df)

    log.info("%s: банк=%s, рядок заголовків=%d, транзакцій=%d", path.name, bank, header_row, len(df))
    return df[SCHEMA + EXTRA]


def ingest(paths: list[Path], config: dict | None = None) -> pd.DataFrame:
    """Імпортує кілька виписок, об'єднує й прибирає дублікати (одна виписка завантажена двічі)."""
    config = config or load_ingest_config()
    frames = [load_statement(p, config) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    dup = df.duplicated(subset="tx_id")
    if dup.any():
        log.info("Видалено %d дублікатів", int(dup.sum()))
    return df[~dup].sort_values("date").reset_index(drop=True)


def summarize(df: pd.DataFrame) -> str:
    """Короткий звіт БЕЗ персональних даних (лише кількості та діапазони)."""
    lines = [
        f"Транзакцій: {len(df)}",
        f"Період: {df['date'].min():%d.%m.%Y} – {df['date'].max():%d.%m.%Y}",
        f"Витрат / надходжень: {(df['amount'] < 0).sum()} / {(df['amount'] > 0).sum()}",
        f"З MCC: {df['mcc'].notna().sum()}",
        "За банками: " + ", ".join(f"{k}={v}" for k, v in df["source_bank"].value_counts().items()),
        "За типами: " + ", ".join(f"{k}={v}" for k, v in df["tx_type"].value_counts().items()),
        "Валюти: " + ", ".join(f"{k}={v}" for k, v in df["currency"].value_counts().items()),
    ]
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Імпорт виписок в єдину схему")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    df = ingest(args.files)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(summarize(df))
    print(f"Збережено: {args.out}")


if __name__ == "__main__":
    main()
