"""Деталізація транзакції: LLM витягує з опису/призначення платежу структуровані поля.

Поля: counterparty_name, counterparty_type, document_ref, period, vat.
Як і в класифікації: знеособлення, Structured Outputs (pydantic), кеш, temperature = 0.
"""
from __future__ import annotations

import logging
import time
from enum import Enum

from openai import OpenAIError
from pydantic import BaseModel, Field

from core.anonymize import anonymize_text
from core.cache import make_key
from core.config import load_settings
from core.llm import _mcc_str, get_cache, get_client

log = logging.getLogger(__name__)
PROMPT_VERSION = "extract_v1"
FIELDS = ["counterparty_name", "counterparty_type", "document_ref", "period", "vat"]


class CounterpartyType(str, Enum):
    shop = "магазин"           # магазин, сервіс, компанія (юрособа-продавець)
    person = "фізособа"
    fop = "ФОП"
    government = "держорган"
    bank = "банк"
    unknown = "невідомо"


class Details(BaseModel):
    counterparty_name: str | None = Field(description="Назва контрагента без номерів чеків; "
                                          "для замаскованої фізособи — [NAME]; null, якщо немає")
    counterparty_type: CounterpartyType
    document_ref: str | None = Field(description="Номер чеку/рахунку/замовлення/квитанції, як у тексті; null, якщо немає")
    period: str | None = Field(description="Період, за який платіж (напр. 'червень 2026', 'III квартал'); null, якщо немає")
    vat: str | None = Field(description="Інформація про ПДВ, якщо згадано (напр. 'без ПДВ', 'ПДВ 20%'); інакше null")


SYSTEM = (
    "Ти витягуєш структуровані дані з опису банківської транзакції українського користувача.\n"
    "Правила:\n"
    "- Бери лише те, що є в тексті; нічого не вигадуй. Якщо поля немає — null.\n"
    "- counterparty_type: магазин — продавець товарів/послуг (компанія, мережа, сервіс); фізособа — "
    "приватна особа ([NAME], переказ знайомому); ФОП — якщо явно вказано «ФОП»; держорган — податкова, "
    "держпослуги, бюджет, ЦНАП; банк — банк, банкомат, комісія банку; невідомо — якщо не зрозуміло.\n"
    "- document_ref — номер документа разом із позначкою, як у тексті (напр. 'чек 803536', '№225790', 'ref-949872').\n"
    "- [NAME], [CARD], [IBAN], [PHONE], [EMAIL], [RNOKPP] — замасковані дані, не розкривай їх."
)


def extract(tx: dict, model: str | None = None) -> dict:
    """Повертає поля деталізації + службові метрики."""
    s = load_settings()
    model = model or s["models"]["primary"]
    user = (f"Опис: {anonymize_text(str(tx.get('text') or ''))}\n"
            f"Сума: {float(tx['amount']):.2f} {tx.get('currency', 'UAH')}\nMCC: {_mcc_str(tx.get('mcc'))}")
    key = make_key(model, PROMPT_VERSION, SYSTEM + "\n" + user)
    cached = get_cache().get(key)
    if cached is not None:
        return {**cached, "cached": True}

    t0 = time.perf_counter()
    try:
        resp = get_client().chat.completions.parse(
            model=model, response_format=Details,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            temperature=s["llm"]["temperature"], reasoning_effort=s["llm"]["reasoning_effort"],
            max_completion_tokens=s["llm"]["max_tokens_extract"],
        )
        parsed = resp.choices[0].message.parsed
    except (OpenAIError, ValueError) as e:
        log.warning("Помилка деталізації: %s", type(e).__name__)
        return {**{f: None for f in FIELDS}, "valid_json": False, "cached": False}

    u = resp.usage
    result = {
        **({f: (getattr(parsed, f).value if f == "counterparty_type" else getattr(parsed, f)) for f in FIELDS}
           if parsed else {f: None for f in FIELDS}),
        "valid_json": parsed is not None, "model": model, "prompt_version": PROMPT_VERSION,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "tokens_in": u.prompt_tokens, "tokens_out": u.completion_tokens,
        "cached_in": getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0,
    }
    if parsed is not None:
        get_cache().set(key, model, PROMPT_VERSION, result, u.prompt_tokens, u.completion_tokens)
    return {**result, "cached": False}
