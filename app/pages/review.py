"""Черга перевірки (рівень 4): експерт підтверджує або виправляє категорію.
Виправлення зберігаються й одразу додаються в базу прикладів RAG."""
from common import CATEGORIES, get_cascade, setup_page
from ui import page_header

import streamlit as st

from core.storage import load_corrections, load_results, save_corrections

setup_page()
page_header("🧑‍⚖️", "Черга перевірки",
            "Транзакції, які каскад не прийняв автоматично. Кожне ваше рішення стає прикладом для LLM.")

res = load_results()
if res.empty:
    st.info("Ще немає класифікованих транзакцій.", icon=":material/info:")
    st.page_link("pages/classify.py", label="Перейти до класифікації", icon=":material/arrow_forward:")
    st.stop()

with st.expander("Налаштування черги", icon=":material/tune:"):
    extra = st.slider("Додати також транзакції з впевненістю нижче", 0.0, 1.0, 0.0, 0.05,
                      help="0 — лише рівень 4 (те, що каскад не зміг прийняти автоматично)")

in_scope = (res["level"] == 4) | (res["confidence"] < extra)
queue = res[in_scope & (res["reviewed"] == 0)]
done = int((in_scope & (res["reviewed"] == 1)).sum())
total = int(in_scope.sum())

c = st.columns(3)
c[0].metric("Очікують рішення", len(queue), border=True, icon=":material/pending_actions:")
c[1].metric("Перевірено", done, border=True, icon=":material/task_alt:")
c[2].metric("Прикладів у базі RAG від експерта", len(load_corrections()), border=True, icon=":material/school:")
if total:
    st.progress(done / total, text=f"Прогрес перевірки: {done} з {total}")

if queue.empty:
    st.success("Черга порожня — усі сумнівні транзакції перевірено.", icon=":material/celebration:")
    st.stop()

if "accept_all" not in st.session_state:
    st.session_state["accept_all"] = False
table = queue[["tx_id", "date", "text", "amount", "mcc", "category", "confidence"]].assign(
    ok=st.session_state["accept_all"], label=queue["category"])

edited = st.data_editor(
    table, hide_index=True, height=min(440, 36 * (len(table) + 1) + 4), key=f"editor_{st.session_state['accept_all']}",
    disabled=["tx_id", "date", "text", "amount", "mcc", "category", "confidence"],
    column_order=["ok", "date", "text", "amount", "mcc", "category", "confidence", "label"],
    column_config={
        "ok": st.column_config.CheckboxColumn("✔", help="Позначте перевірені рядки", width=40),
        "date": st.column_config.DatetimeColumn("Дата", format="DD.MM.YY", width="small"),
        "text": st.column_config.TextColumn("Опис", width="medium"),
        "amount": st.column_config.NumberColumn("Сума, ₴", format="%.2f"),
        "mcc": st.column_config.NumberColumn("MCC", format="%d", width="small"),
        "category": "Підказка LLM",
        "confidence": st.column_config.ProgressColumn("Впевненість", min_value=0, max_value=1, format="%.2f"),
        "label": st.column_config.SelectboxColumn("✏️ Правильна категорія", options=CATEGORIES, required=True, width="medium"),
    },
)

chosen = edited[edited["ok"]]
b = st.columns([1.3, 1.3, 3])
if b[0].button(f"Зберегти ({len(chosen)})", type="primary", icon=":material/save:", disabled=chosen.empty):
    rows = chosen[["tx_id", "text", "mcc", "amount", "label"]]
    save_corrections(rows)
    get_cascade().add_examples(rows)  # одразу в базу прикладів RAG
    changed = int((chosen["label"] != chosen["category"]).sum())
    st.session_state["accept_all"] = False
    st.toast(f"Збережено {len(rows)}, змінено категорій: {changed}. Приклади додано до RAG.", icon=":material/check:")
    st.rerun()
if b[1].button("Позначити всі", icon=":material/done_all:"):
    st.session_state["accept_all"] = not st.session_state["accept_all"]
    st.rerun()
b[2].caption("Змініть категорію у стовпці «Правильна категорія», позначте ✔ і збережіть.")
