"""Огляд: що робить система, схема каскаду, поточний стан і швидкий старт."""
from common import setup_page, thresholds
from ui import cascade_flow, hero, level_bar

import streamlit as st

from core.config import load_settings
from core.storage import load_corrections, load_results

setup_page()
s = load_settings()
tau2, tau3 = thresholds()

hero("PayClass-UA",
     "Гібридна каскадна класифікація платіжних транзакцій: правила й ембединги закривають більшість "
     "операцій локально, а LLM викликається лише для складних випадків.",
     ["14 категорій", "4 рівні каскаду", "знеособлення перед API", f"LLM: {s['models']['primary']}"])

res = load_results()
queue = int(((res["level"] == 4) & (res["reviewed"] == 0)).sum()) if len(res) else 0
c = st.columns(4)
c[0].metric("Класифіковано", len(res), border=True, icon=":material/receipt_long:")
c[1].metric("Звернень до LLM", f"{(res['level'] >= 3).mean():.1%}" if len(res) else "—", border=True,
            icon=":material/psychology:", help="Частка транзакцій, які дійшли до рівня 3 або 4")
c[2].metric("У черзі перевірки", queue, border=True, icon=":material/fact_check:")
c[3].metric("Приклади від експерта", len(load_corrections()), border=True, icon=":material/school:",
            help="Виправлення з черги, додані до бази прикладів RAG")

st.subheader("Як працює каскад")
cascade_flow(tau2, tau3, s["models"]["embedding"], s["models"]["primary"], s["cascade"]["rag_k"])
if len(res):
    st.caption("Розподіл збережених транзакцій за рівнями")
    st.plotly_chart(level_bar(res["level"]), config={"displayModeBar": False})

st.subheader("Швидкий старт")
q = st.columns(3)
with q[0].container(border=True):
    st.markdown("**1. Класифікуйте виписку**  \nДемо-набір або власний CSV/XLSX Monobank чи ПриватБанку.")
    st.page_link("pages/classify.py", label="До класифікації", icon=":material/arrow_forward:")
with q[1].container(border=True):
    st.markdown("**2. Перегляньте аналітику**  \nКатегорії, динаміка за місяцями, головні контрагенти.")
    st.page_link("pages/analytics.py", label="До аналітики", icon=":material/arrow_forward:")
with q[2].container(border=True):
    st.markdown("**3. Перевірте сумнівні**  \nВаші виправлення одразу покращують підказки LLM.")
    st.page_link("pages/review.py", label="До черги перевірки", icon=":material/arrow_forward:")

st.caption(":material/lock: Перед будь-яким запитом до API описи знеособлюються: IBAN, номери карток, "
           "телефони, РНОКПП, email, ПІБ. Сирі виписки зберігаються лише локально.")
