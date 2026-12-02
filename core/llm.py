"""Класифікація транзакції за допомогою LLM (OpenAI) зі структурованою JSON-відповіддю.

- Відповідь строго за pydantic-схемою {category, confidence}; category — лише з таксономії
  (Structured Outputs гарантує валідний JSON і допустиму категорію).
- Усі відповіді кешуються (core/cache.py).
- Перед відправкою текст ще раз проганяється через знеособлення (захист «про всяк випадок»).
"""
from __future__ import annotations

import enum
import logging
import time
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, Field

from core.anonymize import anonymize_text
from core.cache import ApiCache, make_key
from core.config import ROOT, category_names, load_settings, load_taxonomy

log = logging.getLogger(__name__)


# Enum категорій будується з taxonomy.yaml — модель не може повернути іншу назву
Category = enum.Enum("Category", {f"c{i}": n for i, n in enumerate(category_names())}, type=str)


class Classification(BaseModel):
    category: Category
    confidence: float = Field(ge=0, le=1, description="Впевненість від 0 до 1")


def build_system_prompt_v1() -> str:
    """Системний промпт v1: таксономія + правила. Він однаковий для всіх запитів,
    тому OpenAI автоматично кешує цей префікс (дешевші вхідні токени)."""
    cats = "\n".join(f"- {c['name']}: {c['description']}" for c in load_taxonomy())
    return (
        "Ти класифікуєш банківські транзакції українського користувача за категоріями.\n"
        f"Категорії:\n{cats}\n\n"
        "Правила:\n"
        "- Обирай категорію за суттю платежу, а не за формою (переказ фізособі за оренду — «Інше»; "
        "переказ репетитору — «Освіта»).\n"
        "- Додатна сума — надходження: зарплата, повернення коштів, кешбек → «Зарплата та доходи»; "
        "надходження від фізособи → «Перекази між особами».\n"
        "- MCC-код — важлива, але не абсолютна підказка.\n"
        "- [NAME], [CARD], [IBAN], [PHONE], [EMAIL], [RNOKPP] — замасковані персональні дані.\n"
        "- confidence — твоя впевненість від 0 до 1; якщо опис неоднозначний — ставь нижче 0.7."
    )


def build_system_prompt_v2() -> str:
    """Промпт v2: до кожної категорії додано типові MCC (приклад у правилі 1 — вигаданий бренд,
    якого немає в даних, щоб не підказувати відповіді на тестовій вибірці), чіткіше правило пріоритету MCC,
    правило для держпослуг, вказівка ігнорувати технічний шум і шкала впевненості."""
    lines = []
    for c in load_taxonomy():
        mcc = f" [MCC: {', '.join(map(str, c['mcc']))}]" if c["mcc"] else ""
        lines.append(f"- {c['name']}: {c['description']}{mcc}")
    cats = "\n".join(lines)
    return (
        "Ти класифікуєш банківські транзакції українського користувача за категоріями.\n"
        f"Категорії (у дужках — типові MCC-коди):\n{cats}\n\n"
        "Правила:\n"
        "1. Для оплат карткою MCC — надійна ознака типу продавця. Якщо MCC належить категорії, "
        "обирай її, якщо опис прямо не вказує інше. Приклад: «TaxiGo» з MCC 4121 — таксі "
        "(«Транспорт і пальне»), а «TaxiGo Eats» з MCC 5814 — «Кафе та ресторани».\n"
        "2. Для переказів (MCC 4829, 6012) обирай за суттю: переказ фізособі за оренду — «Інше», "
        "репетитору — «Освіта»; без вказаної мети — «Перекази між особами».\n"
        "3. Додатна сума — надходження: зарплата, гонорар, премія, повернення коштів, кешбек → "
        "«Зарплата та доходи»; надходження від фізособи → «Перекази між особами».\n"
        "4. Держпослуги, адмінзбори, довідки, держмито, штрафи, платежі в бюджет → «Податки та збори».\n"
        "5. Номери чеків, терміналів, замовлень і загальні фрази на кшталт «оплата погоджених витрат» "
        "не несуть інформації про категорію — ігноруй їх.\n"
        "6. [NAME], [CARD], [IBAN], [PHONE], [EMAIL], [RNOKPP] — замасковані персональні дані.\n"
        "7. confidence: 0.9–1.0 — категорія очевидна; 0.6–0.85 — ймовірна; нижче 0.6 — опис "
        "неоднозначний або майже не містить інформації."
    )


# Реєстр версій промпту: старі версії не змінюються, щоб результати можна було відтворити
PROMPTS = {"classify_v1": build_system_prompt_v1, "classify_v2": build_system_prompt_v2}


def default_prompt_version() -> str:
    return load_settings()["llm"].get("prompt_version", "classify_v1")


def build_system_prompt(version: str | None = None) -> str:
    return PROMPTS[version or default_prompt_version()]()


def _mcc_str(mcc) -> str:
    return str(int(mcc)) if mcc is not None and mcc == mcc else "—"  # mcc == mcc відсіює NaN


def format_example(ex: dict) -> str:
    """Один розмічений приклад одним рядком: опис | MCC | сума → категорія."""
    return (f"- {anonymize_text(str(ex.get('text') or ''))} | MCC {_mcc_str(ex.get('mcc'))} | "
            f"{float(ex['amount']):+.2f} → {ex['label']}")


def build_fewshot_block(examples: list[dict]) -> str:
    """Few-shot: фіксовані приклади (по одному на клас) — додаються до СИСТЕМНОГО промпту,
    тому однакові для всіх запитів і кешуються OpenAI."""
    return "\n\nПриклади розмічених транзакцій (по одному на категорію):\n" + \
        "\n".join(format_example(e) for e in examples)


def build_user_message(tx: dict, examples: list[dict] | None = None) -> str:
    """Опис однієї транзакції для моделі (лише знеособлені поля).
    examples — RAG: k найсхожіших розмічених транзакцій (різні для кожного запиту)."""
    msg = ""
    if examples:
        msg = ("Схожі розмічені транзакції (підказка, а не правило — вони можуть мати іншу суть):\n"
               + "\n".join(format_example(e) for e in examples) + "\n\nКласифікуй транзакцію:\n")
    return msg + (f"Опис: {anonymize_text(str(tx.get('text') or ''))}\n"
                  f"Сума: {float(tx['amount']):.2f} {tx.get('currency', 'UAH')}\n"
                  f"Тип: {tx.get('tx_type', 'other')}\nMCC: {_mcc_str(tx.get('mcc'))}")


@lru_cache
def get_client() -> OpenAI:
    load_dotenv(ROOT / ".env")
    return OpenAI()


@lru_cache
def get_cache() -> ApiCache:
    return ApiCache(ROOT / load_settings()["paths"]["cache_db"])


def build_request(tx: dict, model: str, pv: str, examples: list[dict] | None = None,
                  fewshot: list[dict] | None = None) -> tuple[str, str, str]:
    """Системний промпт, повідомлення користувача і ключ кешу для одного запиту."""
    system = build_system_prompt(pv) + (build_fewshot_block(fewshot) if fewshot else "")
    user = build_user_message(tx, examples)
    return system, user, make_key(model, pv, system + "\n" + user)


def is_cached(tx: dict, model: str | None = None, prompt_version: str | None = None,
              examples: list[dict] | None = None, fewshot: list[dict] | None = None) -> bool:
    """Чи є відповідь у кеші (для оцінки кількості нових запитів ДО прогону)."""
    model = model or load_settings()["models"]["primary"]
    pv = prompt_version or default_prompt_version()
    return get_cache().get(build_request(tx, model, pv, examples, fewshot)[2]) is not None


def classify(tx: dict, model: str | None = None, prompt_version: str | None = None,
             examples: list[dict] | None = None, fewshot: list[dict] | None = None) -> dict:
    """Класифікує одну транзакцію. Повертає категорію, впевненість і службові метрики.
    examples — RAG-приклади (у повідомленні користувача); fewshot — фіксовані приклади (у системному)."""
    settings = load_settings()
    model = model or settings["models"]["primary"]
    pv = prompt_version or default_prompt_version()
    system, user, key = build_request(tx, model, pv, examples, fewshot)

    cached = get_cache().get(key)
    if cached is not None:
        return {**cached, "cached": True}

    t0 = time.perf_counter()
    try:
        resp = get_client().chat.completions.parse(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=Classification,
            temperature=settings["llm"]["temperature"],
            reasoning_effort=settings["llm"]["reasoning_effort"],
            max_completion_tokens=settings["llm"]["max_tokens_classify"],
        )
        parsed = resp.choices[0].message.parsed
        valid = parsed is not None
        category = parsed.category.value if valid else None
        confidence = parsed.confidence if valid else 0.0
        usage = resp.usage
        tokens_in, tokens_out = usage.prompt_tokens, usage.completion_tokens
        details = getattr(usage, "prompt_tokens_details", None)
        cached_in = getattr(details, "cached_tokens", 0) or 0
    except (OpenAIError, ValueError) as e:  # ValueError — якщо відповідь не пройшла валідацію схеми
        log.warning("LLM помилка (%s): %s", model, type(e).__name__)
        return {"category": None, "confidence": 0.0, "valid_json": False, "model": model,
                "prompt_version": pv, "latency_ms": None,
                "tokens_in": 0, "tokens_out": 0, "cached_in": 0, "cached": False}

    result = {
        "category": category, "confidence": round(float(confidence), 3), "valid_json": valid,
        "model": model, "prompt_version": pv,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "cached_in": cached_in,
    }
    if valid:  # невдалі відповіді не кешуємо, щоб можна було повторити
        get_cache().set(key, model, pv, result, tokens_in, tokens_out)
    return {**result, "cached": False}
