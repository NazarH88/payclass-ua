"""Перевірка підключення до OpenAI API та перелік доступних моделей.

Запуск:
    .venv/bin/python scripts/check_openai.py          # лише список моделей (0 токенів)
    .venv/bin/python scripts/check_openai.py --ping   # + один мінімальний запит (~20 токенів)

Ключ читається з .env і ніде не друкується.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("check_openai")


def load_settings() -> dict:
    """Читає config/settings.yaml."""
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_client() -> OpenAI:
    """Створює клієнт OpenAI; ключ береться з .env (без виводу на екран)."""
    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        log.error("OPENAI_API_KEY не знайдено. Скопіюйте .env.example у .env і вставте ключ.")
        sys.exit(1)
    return OpenAI()  # клієнт сам читає OPENAI_API_KEY із середовища


def list_models(client: OpenAI) -> list[str]:
    """Повертає відсортований список id моделей, доступних для цього ключа."""
    return sorted(m.id for m in client.models.list())


def is_relevant(model_id: str) -> bool:
    """Чи цікава модель для проєкту: текстові GPT/o-моделі та ембединги."""
    skip = ("audio", "realtime", "tts", "transcribe", "image", "dall-e", "whisper", "search", "moderation")
    if any(s in model_id for s in skip):
        return False
    return model_id.startswith(("gpt-", "o1", "o3", "o4", "text-embedding"))


def ping(client: OpenAI, model: str, llm_cfg: dict) -> None:
    """Один мінімальний запит з робочими параметрами проєкту (temperature, reasoning_effort)."""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Відповідай одним словом: ок"}],
        max_completion_tokens=16,
        temperature=llm_cfg["temperature"],
        reasoning_effort=llm_cfg["reasoning_effort"],
    )
    u = resp.usage
    log.info("Відповідь %s: %r (токени: in=%s, out=%s)",
             model, resp.choices[0].message.content, u.prompt_tokens, u.completion_tokens)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ping", action="store_true", help="тестовий запит до основної та порівняльної моделей")
    args = parser.parse_args()

    settings = load_settings()
    client = get_client()

    try:
        models = list_models(client)
    except OpenAIError as e:
        log.error("Помилка підключення: %s", type(e).__name__)
        sys.exit(1)

    log.info("Підключення OK. Усього моделей: %d", len(models))
    relevant = [m for m in models if is_relevant(m)]
    print("\nРелевантні моделі (текст + ембединги):")
    for m in relevant:
        mark = "  <- mini/nano" if ("mini" in m or "nano" in m) else ""
        print(f"  {m}{mark}")

    # Перевіряємо, чи моделі з settings.yaml реально доступні
    print("\nМоделі з config/settings.yaml:")
    for role, name in settings["models"].items():
        status = "доступна" if name in models else "НЕ ЗНАЙДЕНА — оновіть settings.yaml"
        print(f"  {role:<11} {name:<28} {status}")

    if args.ping:
        # Перевіряємо обидві генеративні моделі (2 запити, ~40 токенів)
        for role in ("primary", "comparison"):
            try:
                ping(client, settings["models"][role], settings["llm"])
            except OpenAIError as e:
                log.error("Тестовий запит (%s) не вдався: %s: %s", role, type(e).__name__, e)
                sys.exit(1)


if __name__ == "__main__":
    main()
