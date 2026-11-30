"""Знеособлення описів транзакцій перед будь-яким запитом до API.

Маскує: IBAN, номери карток, телефони, РНОКПП, email, ПІБ фізосіб.
Кожен тип замінюється на мітку ([IBAN], [CARD], ...), щоб LLM бачила, ЩО тут було
(напр. «переказ на картку»), але не бачила самих даних.

Запуск:
    .venv/bin/python -m core.anonymize                  # data/raw/transactions_unified.csv → data/processed/
"""
from __future__ import annotations

import argparse
import logging
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IN = ROOT / "data" / "raw" / "transactions_unified.csv"
DEFAULT_OUT = ROOT / "data" / "processed" / "transactions.csv"

log = logging.getLogger(__name__)

UP = "А-ЯІЇЄҐ"          # великі українські літери
LO = "а-яіїєґ'’"        # малі українські літери + апостроф

# Поширені українські імена — для шаблону «Ім'я Прізвище» без ініціалів
FIRST_NAMES = (
    "Андрій Олександр Олексій Іван Максим Дмитро Сергій Володимир Микола Петро Тарас Богдан Василь "
    "Юрій Роман Віталій Ігор Олег Михайло Назар Остап Степан Євген Артем Денис Павло Антон Віктор "
    "Олена Марія Анна Ганна Ольга Ірина Наталія Тетяна Оксана Юлія Катерина Христина Софія Галина "
    "Світлана Людмила Віра Надія Леся Мар'яна Дарина Вікторія Анастасія Ярослава Соломія Уляна"
).split()

# Порядок важливий: спершу довші/специфічніші шаблони (IBAN раніше за РНОКПП, телефон раніше за РНОКПП)
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("IBAN", re.compile(r"\bUA\s?\d{2}(?:\s?\d){25}\b", re.IGNORECASE)),
    # 16 цифр (з пробілами/дефісами) або маска на кшталт 5375 41** **** 7788 / **** 6208
    ("CARD", re.compile(r"(?<!\d)(?:[\d*]{4}[ -]?){3}[\d*]{4}(?!\d)|\*{2,4}\s?\d{4}\b")),
    # РНОКПП за контекстом (інакше 10 цифр із 0 на початку схожі на телефон)
    ("RNOKPP", re.compile(r"(?<=РНОКПП )\d{10}|(?<=ІПН )\d{10}|(?<=ІНН )\d{10}", re.IGNORECASE)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?38)?0\d{2}[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)")),
    ("RNOKPP", re.compile(r"(?<!\d)\d{10}(?!\d)")),
    # ПІБ: Прізвище Ім'я По-батькові (по батькові на -ович/-івна/-ївна/-ич)
    ("NAME", re.compile(rf"\b[{UP}][{LO}]+ [{UP}][{LO}]+ [{UP}][{LO}]+(?:ович|евич|івна|ївна|ична)\b")),
    # Прізвище І.Б. / Прізвище І.
    ("NAME", re.compile(rf"\b[{UP}][{LO}]{{2,}} [{UP}]\.\s?(?:[{UP}]\.)?")),
    # Ім'я (зі списку) + Прізвище або ініціал: «Андрій П.», «Іван Тестов»
    ("NAME", re.compile(rf"\b(?:{'|'.join(FIRST_NAMES)}) (?:[{UP}][{LO}]+|[{UP}]\.)")),
    # Після слів-тригерів — два слова з великої літери
    ("NAME", re.compile(rf"(?:(?<=одержувач )|(?<=отримувач )|(?<=контакт )|(?<=ФОП ))"
                        rf"[{UP}][{LO}]+(?: [{UP}][{LO}]+)?")),
]

# Службові маркери генератора синтетичних даних — прибираємо як шум
CLEANUP = [re.compile(r"TEST-DATA:\s*")]


def anonymize_text(text: str | None, counter: Counter | None = None) -> str | None:
    """Повертає текст із замаскованими персональними даними; counter рахує заміни за типами."""
    if not isinstance(text, str) or not text:
        return text
    for pattern in CLEANUP:
        text = pattern.sub("", text)
    for tag, pattern in PATTERNS:
        text, n = pattern.subn(f"[{tag}]", text)
        if counter is not None and n:
            counter[tag] += n
    return text


def residual_digits(text: str | None) -> bool:
    """Чи лишились довгі послідовності цифр (≥ 10) — ознака можливого пропуску."""
    return isinstance(text, str) and re.search(r"\d(?:[ -]?\d){9,}", text) is not None


def anonymize_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    """Знеособлює merchant/purpose і додає колонку text — єдиний текст, що йде в модель."""
    counter: Counter = Counter()
    out = df.copy()
    for col in ("merchant", "purpose"):
        out[col] = out[col].map(lambda t: anonymize_text(t, counter))
    out["text"] = out["merchant"].fillna(out["purpose"]).fillna("")
    out = out.drop(columns=["source_file"], errors="ignore")  # назва файлу не потрібна далі
    return out, counter


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Знеособлення транзакцій")
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    out, counter = anonymize_frame(df)
    suspicious = out["text"].map(residual_digits).sum()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    changed = (out["text"] != df["merchant"].fillna(df["purpose"]).fillna("")).sum()
    print(f"Транзакцій: {len(out)}, змінено описів: {changed}")
    print("Замасковано: " + ", ".join(f"{k}={v}" for k, v in counter.most_common()))
    print(f"Підозрілих залишків (≥10 цифр поспіль): {suspicious}")
    print(f"Збережено: {args.out}")


if __name__ == "__main__":
    main()
