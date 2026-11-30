"""Скриншоти інтерфейсу для тексту роботи (світла й темна тема).

Потрібно: запущений застосунок (streamlit run app/Home.py) і встановлений Google Chrome.
    .venv/bin/pip install playwright        # лише для цього скрипта, у requirements не входить
    .venv/bin/python scripts/screenshots.py
→ experiments/results/screenshots/ui_<сторінка>_<тема>.png
"""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results" / "screenshots"
BASE = "http://localhost:8501"
PAGES = {"home": "", "analytics": "analytics", "review": "review", "settings": "settings"}


def wait_ready(page) -> None:
    """Чекаємо, доки Streamlit намалює сторінку й перестане виконувати скрипт."""
    page.wait_for_selector("[data-testid='stMain'] h1, [data-testid='stMain'] .pc-hero", timeout=60000)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
    page.wait_for_timeout(2500)  # анімації графіків


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for scheme in ("light", "dark"):
            ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2,
                                      color_scheme=scheme)
            page = ctx.new_page()
            for name, path in PAGES.items():
                page.goto(f"{BASE}/{path}")
                wait_ready(page)
                page.screenshot(path=str(OUT / f"ui_{name}_{scheme}.png"), full_page=False)
                print("скриншот:", name, scheme)
            # Класифікація: проходимо сценарій на демо-наборі, щоб показати результати
            page.goto(f"{BASE}/classify")
            wait_ready(page)
            page.get_by_role("button", name="Аналізувати").click()
            page.get_by_role("button", name="Класифікувати").click()
            page.wait_for_selector("text=Результати", timeout=120000)
            wait_ready(page)
            page.get_by_text("Результати").first.scroll_into_view_if_needed()
            page.screenshot(path=str(OUT / f"ui_classify_{scheme}.png"), full_page=False)
            print("скриншот: classify", scheme)
            ctx.close()
        browser.close()


if __name__ == "__main__":
    main()
