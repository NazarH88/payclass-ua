"""Точка входу інтерфейсу PayClass-UA: тема, навігація з розділами та іконками.

Запуск:
    .venv/bin/streamlit run app/Home.py
"""
import common  # noqa: F401  (налаштування шляхів до core.*)

import streamlit as st

from core.storage import load_results

st.set_page_config(page_title="PayClass-UA", page_icon=":material/account_balance_wallet:",
                   layout="wide", initial_sidebar_state="expanded")

# Кількість транзакцій у черзі — показуємо прямо в меню
res = load_results()
queue_n = int(((res["level"] == 4) & (res["reviewed"] == 0)).sum()) if len(res) else 0
queue_title = f"Черга перевірки ({queue_n})" if queue_n else "Черга перевірки"

pages = {
    "": [st.Page("pages/home.py", title="Огляд", icon=":material/dashboard:", default=True)],
    "Робота з даними": [
        st.Page("pages/classify.py", title="Класифікація", icon=":material/upload_file:", url_path="classify"),
        st.Page("pages/analytics.py", title="Аналітика", icon=":material/insights:", url_path="analytics"),
        st.Page("pages/review.py", title=queue_title, icon=":material/fact_check:", url_path="review"),
    ],
    "Дослідження": [
        st.Page("pages/settings.py", title="Пороги та експерименти", icon=":material/tune:", url_path="settings"),
    ],
}

with st.sidebar:
    st.markdown("**PayClass-UA**  \n<span style='opacity:.65;font-size:.85rem'>каскадна класифікація транзакцій</span>",
                unsafe_allow_html=True)

st.navigation(pages, position="sidebar", expanded=True).run()
