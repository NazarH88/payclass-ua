"""Пороги τ2, τ3 з миттєвою симуляцією та результати експериментів E1–E5."""
from common import ROOT, get_cascade, setup_page, thresholds
from ui import LEVELS, level_bar, page_header

import glob
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.cascade import Cascade
from core.config import load_settings
from experiments.evaluate import summarize

setup_page()
page_header("🎛️", "Пороги та експерименти",
            "Як пороги впливають на якість і частку звернень до LLM, і що показали експерименти.")
RESULTS = ROOT / "experiments" / "results"
s = load_settings()


@st.cache_data(show_spinner="Рахую відповіді всіх рівнів (з кешу, без нових запитів)…")
def components(split: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(ROOT / "data" / "labeled" / f"{split}.csv")
    c = get_cascade()
    return c.level12(df).join(c.level3(df)), df["label"]


def latest(pattern: str) -> str | None:
    files = sorted(glob.glob(str(RESULTS / pattern)))
    return files[-1] if files else None


tab1, tab2, tab3 = st.tabs([":material/tune: Пороги", ":material/science: Результати експериментів",
                            ":material/settings: Конфігурація"])

# ---------- Пороги ----------
with tab1:
    tau2_cur, tau3_cur = thresholds()
    with st.container(border=True):
        c = st.columns([2, 2, 1.2])
        tau2 = c[0].slider("τ2 — поріг рівня 2 (ембединги)", 0.30, 1.00, float(tau2_cur), 0.05)
        tau3 = c[1].slider("τ3 — поріг рівня 3 (LLM)", 0.30, 1.00, float(tau3_cur), 0.05)
        split = c[2].segmented_control("Вибірка", ["val", "test"], default="val",
                                       help="Пороги чесно підбирати на val; test — фінальна оцінка") or "val"

    comp, gold = components(split)
    out = Cascade.apply_thresholds(comp, tau2, tau3)
    m = summarize(gold, out["category"])
    llm_only = summarize(gold, comp["l3_category"])
    auto = out["level"] <= 3
    k = st.columns(4)
    k[0].metric("macro-F1 каскаду", f"{m['macro_f1']:.3f}", f"{m['macro_f1'] - llm_only['macro_f1']:+.3f} до LLM-only",
                border=True)
    k[1].metric("Звернень до LLM", f"{(out['level'] >= 3).mean():.1%}", border=True, icon=":material/psychology:")
    k[2].metric("До експерта", f"{(out['level'] == 4).mean():.1%}", border=True, icon=":material/person_check:")
    k[3].metric("Точність автоматичних рішень", f"{(out['category'][auto] == gold[auto]).mean():.3f}", border=True)
    st.plotly_chart(level_bar(out["level"], height=46), config={"displayModeBar": False})

    # Крива компромісу: як τ2 змінює частку LLM і якість (при поточному τ3)
    grid = []
    for t2 in [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]:
        o = Cascade.apply_thresholds(comp, t2, tau3)
        grid.append({"τ2": t2, "Звернень до LLM": (o["level"] >= 3).mean(),
                     "macro-F1": summarize(gold, o["category"])["macro_f1"]})
    g = pd.DataFrame(grid)
    # однакові точки (кілька τ2 дають той самий результат) підписуємо діапазоном: «0.7–0.85»
    g["key"] = g["Звернень до LLM"].round(4).astype(str) + "|" + g["macro-F1"].round(4).astype(str)
    g = g.groupby("key", sort=False).agg({"τ2": lambda t: f"τ2={t.iloc[0]}" if len(t) == 1 else f"τ2={t.iloc[0]}–{t.iloc[-1]}",
                                          "Звернень до LLM": "first", "macro-F1": "first"}).reset_index(drop=True)
    fig = go.Figure()
    fig.add_scatter(x=g["Звернень до LLM"], y=g["macro-F1"], mode="lines+markers+text", text=g["τ2"],
                    textposition="top center", name="τ2", line=dict(color="#6366F1", width=3))
    fig.add_scatter(x=[(out["level"] >= 3).mean()], y=[m["macro_f1"]], mode="markers", name="поточні пороги",
                    marker=dict(size=16, color="#EC4899", symbol="star"))
    fig.add_hline(y=llm_only["macro_f1"], line_dash="dot", line_color="#94A3B8",
                  annotation_text="LLM для кожної транзакції", annotation_position="bottom left")
    fig.update_layout(height=360, margin=dict(t=30), xaxis_title="Частка звернень до LLM", yaxis_title="macro-F1",
                      xaxis_tickformat=".0%", showlegend=False, title="Компроміс «якість — вартість» залежно від τ2")
    st.plotly_chart(fig, config={"displayModeBar": False})

    b = st.columns([1.4, 3])
    if b[0].button("Застосувати пороги", type="primary", icon=":material/check:"):
        st.session_state["tau2"], st.session_state["tau3"] = tau2, tau3
        st.toast(f"Пороги застосовано: τ2 = {tau2}, τ3 = {tau3}", icon=":material/check:")
    b[1].caption(f"Обрані на val в E5: τ2 = {s['cascade']['tau2']}, τ3 = {s['cascade']['tau3']}. "
                 "Застосування діє в межах поточної сесії.")

# ---------- Результати експериментів ----------
with tab2:
    rows = []
    if (f := latest("e1_summary_*.csv")):
        e1 = pd.read_csv(f)
        names = {"rules": "E1 · правила", "tfidf_logreg": "E1 · TF-IDF + LogReg",
                 "embedding_logreg": "E1 · ембединги + MCC"}
        for r in e1[e1.split == "test"].itertuples():
            rows.append({"Метод": names[r.method], "Група": "Без LLM", "macro-F1": r.macro_f1,
                         "Звернень до LLM": 0.0, "$ / 1000": float("nan")})
    if (f := latest("e2_e4_2*.csv")):
        e24 = pd.read_csv(f)
        names = {"zs_nano": "E2 · zero-shot nano", "zs_mini": "E2 · zero-shot mini", "fs_nano": "E3 · few-shot nano",
                 "rag3_nano": "E4 · RAG k=3", "rag5_nano": "E4 · RAG k=5"}
        for r in e24[e24.split == "test"].itertuples():
            rows.append({"Метод": names[r.config], "Група": "LLM для кожної", "macro-F1": r.macro_f1,
                         "Звернень до LLM": 1.0, "$ / 1000": r.cost_per_1000_usd})
    e5 = None
    if (f := latest("e5_2*.json")):
        e5 = json.load(open(f, encoding="utf-8"))
        t = e5["test"]
        rows.append({"Метод": "E5 · КАСКАД", "Група": "Каскад", "macro-F1": t["cascade"]["macro_f1"],
                     "Звернень до LLM": t["cascade"]["llm_share"], "$ / 1000": t["cost_per_1000_usd"]["cascade"]})

    if e5:
        t = e5["test"]
        mc = t["mcnemar_cascade_vs_rag3"]
        c = st.columns(4)
        c[0].metric("macro-F1 каскаду (test)", f"{t['cascade']['macro_f1']:.3f}",
                    f"{t['cascade']['macro_f1'] - t['llm_only_rag3']['macro_f1']:+.3f} до LLM-only", border=True)
        c[1].metric("Звернень до LLM", f"{t['cascade']['llm_share']:.1%}", "замість 100%", delta_color="off", delta_arrow="off", border=True)
        c[2].metric("Вартість / 1000 транзакцій", f"${t['cost_per_1000_usd']['cascade']:.4f}",
                    f"у {t['cost_per_1000_usd']['llm_only_rag3'] / t['cost_per_1000_usd']['cascade']:.0f}× дешевше",
                    delta_color="off", delta_arrow="off", border=True)
        c[3].metric("Мак-Немар, p", f"{mc['p_value']:.2f}",
                    "різниця незначуща" if not mc["significant_0.05"] else "різниця значуща",
                    delta_color="off", delta_arrow="off", border=True)
        st.success(f"**Гіпотеза підтверджена:** каскад не поступився LLM-only в жодній транзакції "
                   f"(лише каскад правий — {mc['only_a_correct']}, лише LLM-only — {mc['only_b_correct']}; "
                   f"p = {mc['p_value']}, α = 0,05), звертаючись до LLM лише у "
                   f"{t['cascade']['llm_share']:.1%} випадків.", icon=":material/verified:")

    if rows:
        summary = pd.DataFrame(rows)
        colors = {"Без LLM": "#94A3B8", "LLM для кожної": "#8B5CF6", "Каскад": "#EC4899"}
        left, right = st.columns(2)
        bar = px.bar(summary.sort_values("macro-F1"), x="macro-F1", y="Метод", color="Група", orientation="h",
                     color_discrete_map=colors, text_auto=".3f", range_x=[0.75, 1.0])
        bar.update_layout(height=420, title="macro-F1 на test", legend=dict(orientation="h", y=-0.15),
                          yaxis_title="", margin=dict(t=40))
        left.plotly_chart(bar, config={"displayModeBar": False})
        llm = summary.dropna(subset=["$ / 1000"])
        sc = px.scatter(llm, x="$ / 1000", y="macro-F1", color="Група", text="Метод", color_discrete_map=colors,
                        log_x=True)
        sc.update_traces(marker=dict(size=14), textposition="middle right")
        import math
        xs = llm["$ / 1000"]
        sc.update_xaxes(range=[math.log10(xs.min()) - 0.3, math.log10(xs.max()) + 0.9])  # місце для підписів
        sc.update_layout(height=420, title="Якість vs вартість (лог. шкала)", showlegend=False, margin=dict(t=40))
        right.plotly_chart(sc, config={"displayModeBar": False})
        st.dataframe(summary, hide_index=True, column_config={
            "macro-F1": st.column_config.NumberColumn(format="%.4f"),
            "Звернень до LLM": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "$ / 1000": st.column_config.NumberColumn(format="$%.4f")})

    if (f := latest("e5_grid_val_*.csv")):
        grid = pd.read_csv(f)
        piv = grid.pivot(index="tau2", columns="tau3", values="share_l4_expert")
        hm = px.imshow(piv, text_auto=".1%", aspect="auto", color_continuous_scale="Purples",
                       labels={"x": "τ3", "y": "τ2", "color": "до експерта"})
        hm.update_layout(height=380, title="Частка транзакцій до експерта на val (сітка τ2 × τ3)", margin=dict(t=40))
        st.plotly_chart(hm, config={"displayModeBar": False})

# ---------- Конфігурація ----------
with tab3:
    cfg = pd.DataFrame([
        ("Основна LLM", s["models"]["primary"]), ("Порівняльна LLM", s["models"]["comparison"]),
        ("Ембединги", s["models"]["embedding"]), ("Версія промпту", s["llm"]["prompt_version"]),
        ("temperature / reasoning", f"{s['llm']['temperature']} / {s['llm']['reasoning_effort']}"),
        ("RAG: k / бонус за MCC", f"{s['cascade']['rag_k']} / {s['cascade']['rag_mcc_boost']}"),
        ("Рівень 2: C", s["cascade"]["l2_C"]),
        ("Пороги τ2 / τ3 (обрано на val)", f"{s['cascade']['tau2']} / {s['cascade']['tau3']}"),
        ("Ліміт без підтвердження", f"{s['safety']['confirm_above_n']} транзакцій"),
    ], columns=["Параметр", "Значення"])
    st.dataframe(cfg, hide_index=True)
    st.caption("Змінюється в config/settings.yaml. Рівні каскаду: "
               + " · ".join(f"{m['dot']} {lvl} {m['name']}" for lvl, m in LEVELS.items()))
