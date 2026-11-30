"""Класифікація: завантаження виписки → оцінка вартості → каскад → результати."""
from common import CATEGORIES, get_cascade, read_statement, setup_page, thresholds
from ui import LEVELS, level_bar, level_label, page_header, step

import streamlit as st

from core.cascade import estimate_llm_cost
from core.config import load_settings
from core.extract import extract
from core.storage import clear_results, save_results

setup_page()
page_header("📥", "Класифікація виписки",
            "Каскад спершу пробує дешеві рівні; до LLM потрапляє лише те, що вони не закрили впевнено.")
limit = load_settings()["safety"]["confirm_above_n"]

# ---------- Крок 1: джерело ----------
with st.container(border=True):
    step(1, "Джерело даних")
    src = st.segmented_control("Джерело", ["Демо-набір", "Моя виписка"], default="Демо-набір",
                               label_visibility="collapsed")
    uploaded = None
    if src == "Моя виписка":
        uploaded = st.file_uploader("CSV або XLSX (Monobank, ПриватБанк)", type=["csv", "xlsx", "xls"])
    else:
        st.caption(":material/info: 269 знеособлених транзакцій у форматі Monobank. Відповіді LLM для них "
                   "уже в кеші — демо працює миттєво й безкоштовно.")
    ready = src == "Демо-набір" or uploaded is not None
    if st.button("Аналізувати", type="primary", icon=":material/play_arrow:", disabled=not ready):
        with st.spinner("Імпорт, знеособлення, рівні 1–2…"):
            df = read_statement(uploaded)
            cascade = get_cascade()
            cascade.tau2, cascade.tau3 = thresholds()
            comp, need = cascade.plan(df)
        st.session_state["pending"] = (df, comp, need)
        st.session_state.pop("result", None)

# ---------- Крок 2: оцінка вартості ----------
if "pending" in st.session_state:
    df, comp, need = st.session_state["pending"]
    n_llm = int(need.sum())
    with st.container(border=True):
        step(2, "Оцінка перед запитами до LLM")
        c = st.columns(3)
        c[0].metric("Транзакцій", len(df))
        c[1].metric("Закрито локально (рівні 1–2)", len(df) - n_llm, f"{(len(df) - n_llm) / len(df):.0%}",
                    delta_color="off", delta_arrow="off")
        c[2].metric("Запитів до LLM", n_llm, f"≈ ${estimate_llm_cost(n_llm):.4f}", delta_color="off", delta_arrow="off",
                    help="Оцінка за середнім розміром запиту; повторні запити беруться з кешу безкоштовно")
        ok = True
        if n_llm > limit:
            ok = st.checkbox(f"Підтверджую {n_llm} запитів до LLM (більше за ліміт {limit})")
        if st.button("Класифікувати", type="primary", icon=":material/auto_awesome:", disabled=not ok):
            with st.spinner("Рівень 3: LLM + RAG…"):
                out = get_cascade().finish(df, comp, need)
            result = df[["tx_id", "date", "amount", "currency", "tx_type", "mcc", "text", "source_bank"]].join(out)
            result["reviewed"] = 0
            save_results(result)
            st.session_state["result"] = result
            del st.session_state["pending"]
            st.rerun()


@st.dialog("Деталізація транзакції", width="large")
def details_dialog(tx: dict) -> None:
    st.caption(tx["text"])
    with st.spinner("LLM витягує поля…"):
        d = extract(tx)
    c = st.columns(2)
    c[0].metric("Контрагент", d.get("counterparty_name") or "—")
    c[1].metric("Тип", d.get("counterparty_type") or "—")
    c = st.columns(3)
    c[0].metric("Документ", d.get("document_ref") or "—")
    c[1].metric("Період", d.get("period") or "—")
    c[2].metric("ПДВ", d.get("vat") or "—")
    st.caption(f"{'з кешу' if d.get('cached') else 'новий запит'} · модель {d.get('model', '—')}")


# ---------- Крок 3: результати ----------
if "result" in st.session_state:
    res = st.session_state["result"]
    tau2, tau3 = thresholds()
    with st.container(border=True):
        step(3, "Результати")
        c = st.columns(5)
        c[0].metric("Усього", len(res), border=True)
        for i, (lvl, m) in enumerate(LEVELS.items(), start=1):
            n = int((res["level"] == lvl).sum())
            c[i].metric(m["name"], n, f"{n / len(res):.1%}", delta_color="off", delta_arrow="off", border=True, icon=m["icon"])
        st.plotly_chart(level_bar(res["level"], height=46), config={"displayModeBar": False})
        st.caption(f"До LLM дійшло **{(res['level'] >= 3).mean():.1%}** транзакцій · пороги τ2 = {tau2}, τ3 = {tau3}")

    # Фільтри
    f = st.columns([2, 3.4, 2])
    query = f[0].text_input("Пошук в описі", placeholder="напр. Сільпо", label_visibility="collapsed",
                            icon=":material/search:")
    levels = f[1].pills("Рівні", list(LEVELS), selection_mode="multi", default=list(LEVELS),
                        format_func=level_label, label_visibility="collapsed")
    cats = f[2].multiselect("Категорії", CATEGORIES, placeholder="Усі категорії", label_visibility="collapsed")
    doubt = st.toggle("Лише сумнівні (рівень 4 або впевненість < 0,8)", value=False)

    view = res[res["level"].isin(levels or list(LEVELS))]
    if query:
        view = view[view["text"].str.contains(query, case=False, regex=False)]
    if cats:
        view = view[view["category"].isin(cats)]
    if doubt:
        view = view[(view["level"] == 4) | (view["confidence"] < 0.8)]
    view = view.assign(Рівень=view["level"].map(level_label),
                       Увага=((view["level"] == 4) | (view["confidence"] < 0.8)).map({True: "⚠️", False: ""}))

    event = st.dataframe(
        view[["Увага", "date", "text", "amount", "category", "confidence", "Рівень", "rule_id"]],
        hide_index=True, height=460, on_select="rerun", selection_mode="single-row",
        column_config={
            "Увага": st.column_config.TextColumn("", width=36),
            "date": st.column_config.DatetimeColumn("Дата", format="DD.MM.YYYY HH:mm"),
            "text": st.column_config.TextColumn("Опис (знеособлений)", width="large"),
            "amount": st.column_config.NumberColumn("Сума, ₴", format="%.2f"),
            "category": "Категорія",
            "confidence": st.column_config.ProgressColumn("Впевненість", min_value=0, max_value=1, format="%.2f"),
            "rule_id": "Правило",
        },
    )
    b = st.columns([1, 1, 3])
    sel = event.selection.rows
    if b[0].button("Деталізувати", icon=":material/manage_search:", disabled=not sel,
                   help="Виберіть рядок у таблиці; 1 запит до LLM"):
        details_dialog(view.iloc[sel[0]].to_dict())
    b[1].download_button("CSV", res.to_csv(index=False).encode("utf-8-sig"), "classified.csv", "text/csv",
                         icon=":material/download:")
    b[2].caption(f"Показано {len(view)} з {len(res)}. Виберіть рядок, щоб деталізувати транзакцію.")

with st.sidebar:
    st.divider()
    if st.button("Очистити збережені результати"):
        clear_results()
        st.session_state.pop("result", None)
        st.toast("Результати очищено", icon=":material/check:")
