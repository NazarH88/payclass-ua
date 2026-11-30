"""Візуальні елементи інтерфейсу: кольори категорій і рівнів, шапки сторінок, CSS-оздоблення."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import category_names

# Стабільні кольори категорій — однакові на всіх графіках
_PALETTE = ["#6366F1", "#10B981", "#F59E0B", "#EF4444", "#06B6D4", "#8B5CF6", "#EC4899",
            "#84CC16", "#F97316", "#14B8A6", "#3B82F6", "#A855F7", "#64748B", "#EAB308"]
CATEGORY_COLORS = dict(zip(category_names(), _PALETTE))

# Рівні каскаду: назва, колір бейджа Streamlit, hex для графіків, іконка, емодзі для таблиць
LEVELS = {
    1: {"name": "Правила", "color": "green", "hex": "#10B981", "icon": ":material/rule:", "dot": "🟢"},
    2: {"name": "Ембединги", "color": "blue", "hex": "#3B82F6", "icon": ":material/hub:", "dot": "🔵"},
    3: {"name": "LLM + RAG", "color": "violet", "hex": "#8B5CF6", "icon": ":material/psychology:", "dot": "🟣"},
    4: {"name": "Експерт", "color": "orange", "hex": "#F59E0B", "icon": ":material/person_check:", "dot": "🟠"},
}

CSS = """
<style>
/* легке оздоблення поверх теми */
.block-container {padding-top: 2.2rem; max-width: 1280px;}
[data-testid="stMetric"] {transition: transform .15s ease, box-shadow .15s ease;}
[data-testid="stMetric"]:hover {transform: translateY(-1px); box-shadow: 0 6px 18px rgba(79,70,229,.10);}
[data-testid="stMetricLabel"] p {font-weight: 500; opacity: .75;}
.pc-hero {border-radius: 1.1rem; padding: 1.6rem 1.8rem; color: #fff; margin-bottom: .6rem;
          background: radial-gradient(1200px 300px at 0% 0%, rgba(255,255,255,.18), transparent 60%),
                      linear-gradient(120deg, #4F46E5 0%, #7C3AED 55%, #DB2777 100%);
          box-shadow: 0 12px 32px rgba(79,70,229,.25);}
.pc-hero h1 {color:#fff; font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0; letter-spacing: -.02em;}
.pc-hero p {color: rgba(255,255,255,.88); margin: 0; font-size: 1.02rem;}
.pc-hero .pc-chips {margin-top: .9rem; display:flex; gap:.5rem; flex-wrap: wrap;}
.pc-hero .pc-chip {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
                   padding: .25rem .7rem; border-radius: 999px; font-size: .85rem;}
.pc-head {display:flex; align-items:center; gap:.85rem; margin-bottom:.2rem;}
.pc-head .pc-ico {width: 2.6rem; height: 2.6rem; border-radius: .8rem; display:flex; align-items:center;
                  justify-content:center; font-size: 1.35rem; color:#fff;
                  background: linear-gradient(135deg, #6366F1, #8B5CF6); box-shadow: 0 6px 16px rgba(99,102,241,.3);}
.pc-head h1 {font-size: 1.75rem; margin: 0; padding: 0; letter-spacing: -.015em;}
.pc-sub {opacity: .7; margin: 0 0 1.1rem 0; font-size: .98rem;}
.pc-step {display:flex; align-items:center; gap:.6rem; font-weight:600; margin-bottom:.4rem;}
.pc-step .pc-num {width:1.6rem; height:1.6rem; border-radius:999px; display:flex; align-items:center;
                  justify-content:center; font-size:.85rem; color:#fff; background:#6366F1;}
.pc-flow {display:grid; grid-template-columns: repeat(4, 1fr); gap: .8rem;}
.pc-card {border-radius: .9rem; padding: 1rem 1.1rem; border: 1px solid rgba(128,128,160,.22);
          background: rgba(128,128,160,.05); position: relative;}
.pc-card .pc-lvl {font-size:.75rem; font-weight:600; text-transform: uppercase; letter-spacing:.06em; opacity:.65;}
.pc-card .pc-title {font-weight: 650; font-size: 1.05rem; margin: .15rem 0 .35rem 0;}
.pc-card .pc-text {font-size: .88rem; opacity: .8; line-height: 1.35;}
.pc-card .pc-bar {position:absolute; left:0; top:0; bottom:0; width:4px; border-radius: .9rem 0 0 .9rem;}
@media (max-width: 900px) {.pc-flow {grid-template-columns: 1fr 1fr;}}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def page_header(icon: str, title: str, subtitle: str = "") -> None:
    """Шапка сторінки: іконка в градієнтному квадраті + заголовок + підзаголовок."""
    st.html(f'<div class="pc-head"><div class="pc-ico">{icon}</div><h1>{title}</h1></div>'
            + (f'<p class="pc-sub">{subtitle}</p>' if subtitle else ""))


def hero(title: str, subtitle: str, chips: list[str]) -> None:
    chips_html = "".join(f'<span class="pc-chip">{c}</span>' for c in chips)
    st.html(f'<div class="pc-hero"><h1>{title}</h1><p>{subtitle}</p><div class="pc-chips">{chips_html}</div></div>')


def step(num: int, text: str) -> None:
    st.html(f'<div class="pc-step"><span class="pc-num">{num}</span>{text}</div>')


def cascade_flow(tau2: float, tau3: float, embed_model: str, llm_model: str, k: int) -> None:
    """Схема каскаду: 4 картки рівнів."""
    cards = [
        (1, "Ключові слова та таблиця MCC", "Спрацювало правило → категорія з впевненістю 1,0"),
        (2, f"{embed_model} + MCC → LogReg", f"Приймаємо, якщо впевненість ≥ τ2 = {tau2}"),
        (3, f"{llm_model} + {k} схожі приклади", f"Приймаємо, якщо впевненість ≥ τ3 = {tau3}"),
        (4, "Черга перевірки", "Виправлення поповнюють базу прикладів RAG"),
    ]
    html = '<div class="pc-flow">'
    for lvl, title, text in cards:
        m = LEVELS[lvl]
        html += (f'<div class="pc-card"><div class="pc-bar" style="background:{m["hex"]}"></div>'
                 f'<div class="pc-lvl">Рівень {lvl} · {m["name"]}</div><div class="pc-title">{title}</div>'
                 f'<div class="pc-text">{text}</div></div>')
    st.html(html + "</div>")


def level_label(level: int) -> str:
    m = LEVELS[int(level)]
    return f"{m['dot']} {m['name']}"


def level_bar(levels: pd.Series, height: int = 90) -> go.Figure:
    """Горизонтальна 100%-смуга: яку частку транзакцій закрив кожен рівень."""
    n = len(levels)
    fig = go.Figure()
    for lvl, m in LEVELS.items():
        cnt = int((levels == lvl).sum())
        fig.add_bar(y=[""], x=[cnt / n * 100 if n else 0], orientation="h", name=f"{lvl} · {m['name']}",
                    marker_color=m["hex"], text=f"{m['name']} · {cnt}" if cnt / max(n, 1) > 0.06 else "",
                    textposition="inside", insidetextanchor="middle",
                    hovertemplate=f"{m['name']}: {cnt} ({cnt / max(n, 1):.1%})<extra></extra>")
    fig.update_layout(barmode="stack", height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      xaxis=dict(visible=False, range=[0, 100]), yaxis=dict(visible=False),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def money(x: float) -> str:
    return f"{x:,.0f} ₴".replace(",", " ")
