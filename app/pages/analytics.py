"""Аналітика витрат: огляд, динаміка за місяцями, головні контрагенти."""
from common import CATEGORIES, merchant_key, setup_page
from ui import CATEGORY_COLORS, money, page_header

import pandas as pd
import plotly.express as px
import streamlit as st

from core.storage import load_results

setup_page()
page_header("📊", "Аналітика витрат", "Структура та динаміка витрат за категоріями, визначеними каскадом.")

res = load_results()
if res.empty:
    st.info("Ще немає класифікованих транзакцій.", icon=":material/info:")
    st.page_link("pages/classify.py", label="Перейти до класифікації", icon=":material/arrow_forward:")
    st.stop()

res["date"] = pd.to_datetime(res["date"])
res["month"] = res["date"].dt.to_period("M").dt.to_timestamp()

# ---------- Фільтри ----------
with st.container(border=True):
    f = st.columns([3, 2])
    lo, hi = res["date"].min().date(), res["date"].max().date()
    period = f[0].slider("Період", min_value=lo, max_value=hi, value=(lo, hi), format="DD.MM.YYYY")
    cats = f[1].multiselect("Категорії", CATEGORIES, placeholder="Усі категорії")
res = res[(res["date"].dt.date >= period[0]) & (res["date"].dt.date <= period[1])]
if cats:
    res = res[res["category"].isin(cats)]

exp = res[res["amount"] < 0].assign(spent=lambda d: -d["amount"])
inc = res[res["amount"] > 0]
monthly_exp = exp.groupby("month")["spent"].sum()
monthly_inc = inc.groupby("month")["amount"].sum()

# ---------- KPI з міні-графіками ----------
c = st.columns(4)
c[0].metric("Витрати", money(exp["spent"].sum()), border=True, icon=":material/trending_down:",
            chart_data=monthly_exp.tolist(), chart_type="bar")
c[1].metric("Надходження", money(inc["amount"].sum()), border=True, icon=":material/trending_up:",
            chart_data=monthly_inc.tolist(), chart_type="bar")
c[2].metric("Баланс періоду", money(res["amount"].sum()), border=True, icon=":material/account_balance:",
            chart_data=res.groupby("month")["amount"].sum().cumsum().tolist(), chart_type="area")
avg = exp["spent"].sum() / max(len(monthly_exp), 1)
c[3].metric("Середні витрати / місяць", money(avg), border=True, icon=":material/calendar_month:")

COLORS = {"color_discrete_map": CATEGORY_COLORS}
tab1, tab2, tab3 = st.tabs([":material/donut_large: Огляд", ":material/show_chart: Динаміка",
                            ":material/storefront: Контрагенти"])

with tab1:
    by_cat = exp.groupby("category", as_index=False)["spent"].sum().sort_values("spent", ascending=False)
    by_cat["share"] = by_cat["spent"] / by_cat["spent"].sum()
    left, right = st.columns([1, 1.25])
    donut = px.pie(by_cat, values="spent", names="category", hole=0.62, color="category", **COLORS)
    donut.update_traces(textinfo="percent", textposition="inside", sort=False,
                        hovertemplate="%{label}<br>%{value:,.0f} ₴ (%{percent})<extra></extra>")
    donut.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=380,
                        annotations=[dict(text=f"<b>{money(by_cat['spent'].sum())}</b><br>витрати",
                                          showarrow=False, font_size=16)])
    left.plotly_chart(donut, config={"displayModeBar": False})
    right.dataframe(
        by_cat, hide_index=True, height=380,
        column_config={"category": "Категорія",
                       "spent": st.column_config.NumberColumn("Сума, ₴", format="%,.0f"),
                       "share": st.column_config.ProgressColumn("Частка", min_value=0, max_value=1, format="percent")})

with tab2:
    by_month = exp.groupby(["month", "category"], as_index=False)["spent"].sum()
    fig = px.bar(by_month, x="month", y="spent", color="category", **COLORS,
                 labels={"spent": "₴", "month": "", "category": "Категорія"})
    fig.update_layout(height=420, bargap=0.25, legend=dict(orientation="h", y=-0.15), margin=dict(t=10))
    fig.update_xaxes(dtick="M1", tickformat="%b %Y")
    st.plotly_chart(fig, config={"displayModeBar": False})
    flow = pd.DataFrame({"Витрати": monthly_exp, "Надходження": monthly_inc}).fillna(0).reset_index()
    line = px.line(flow.melt("month", var_name="Потік", value_name="₴"), x="month", y="₴", color="Потік",
                   markers=True, color_discrete_map={"Витрати": "#EF4444", "Надходження": "#10B981"})
    line.update_layout(height=300, margin=dict(t=10), legend=dict(orientation="h", y=-0.25), xaxis_title="")
    line.update_xaxes(dtick="M1", tickformat="%b %Y")
    st.plotly_chart(line, config={"displayModeBar": False})

with tab3:
    top = (exp.assign(counterparty=exp["text"].map(merchant_key))
           .groupby("counterparty").agg(spent=("spent", "sum"), n=("spent", "size"),
                                        category=("category", lambda s: s.mode()[0]))
           .sort_values("spent", ascending=False).head(10).reset_index())
    fig = px.bar(top.iloc[::-1], x="spent", y="counterparty", color="category", orientation="h", **COLORS,
                 labels={"spent": "₴", "counterparty": "", "category": "Категорія"}, text_auto=",.0f")
    fig.update_layout(height=420, margin=dict(t=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, config={"displayModeBar": False})
    st.dataframe(top, hide_index=True, column_config={
        "counterparty": "Контрагент", "spent": st.column_config.NumberColumn("Сума, ₴", format="%,.0f"),
        "n": "Операцій", "category": "Категорія"})
