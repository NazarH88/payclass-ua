"""Спільні функції для сторінок Streamlit: шляхи, каскад (кешується), обробка виписки."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # щоб працювали імпорти core.* при запуску streamlit
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from core.anonymize import anonymize_frame  # noqa: E402
from core.cascade import Cascade  # noqa: E402
from core.config import category_names, load_settings  # noqa: E402
from core.ingest import ingest  # noqa: E402
from core.storage import load_corrections  # noqa: E402

DEMO_FILE = ROOT / "data" / "demo" / "demo_monobank.csv"
UPLOAD_DIR = ROOT / "data" / "raw" / "uploads"  # сирі файли — лише в data/raw (gitignore)

CATEGORIES = category_names()


def setup_page() -> None:
    """Спільне оформлення сторінки (set_page_config викликається один раз у Home.py)."""
    from ui import inject_css
    inject_css()


def thresholds() -> tuple[float, float]:
    """Пороги з налаштувань або змінені на сторінці «Налаштування» (у межах сесії)."""
    s = load_settings()["cascade"]
    return st.session_state.get("tau2", s["tau2"]), st.session_state.get("tau3", s["tau3"])


@st.cache_resource(show_spinner="Готую каскад: навчаю рівень 2 і завантажую базу прикладів…")
def get_cascade() -> Cascade:
    """Каскад навчається на train; виправлення експерта додаються в базу прикладів RAG."""
    train = pd.read_csv(ROOT / "data" / "labeled" / "train.csv")
    cascade = Cascade(train)
    corr = load_corrections()
    if len(corr):
        cascade.add_examples(corr)
    return cascade


def read_statement(uploaded) -> pd.DataFrame:
    """Зберігає завантажений файл у data/raw/uploads, імпортує та знеособлює."""
    if uploaded is None:
        path = DEMO_FILE
    else:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOAD_DIR / Path(uploaded.name).name
        path.write_bytes(uploaded.getvalue())
    df, _ = anonymize_frame(ingest([path]))
    return df


def merchant_key(text: str) -> str:
    """Коротка назва контрагента для аналітики: частина опису до роздільника."""
    return str(text).split(" • ")[0].split(" | ")[0].strip()
