"""Module 1 - Home dashboard."""
from __future__ import annotations

import streamlit as st

from modules.data_analysis import compute_kpis
from utils.helpers import TAGLINE, fmt_num, health_score, kpi_card

FEATURES = [
    ("📤", "Smart Upload", "CSV / Excel with validation"),
    ("🧹", "Data Cleaning", "Preview, apply, and reset"),
    ("📊", "Auto Analysis", "KPIs, stats, correlations"),
    ("📈", "Visualizations", "7 interactive chart types"),
    ("🤖", "AI Assistant", "Ask your data questions"),
    ("💡", "Business Insights", "Evidence-based recommendations"),
    ("🔮", "Forecasting", "Trend-based projections"),
    ("📄", "Reports", "PDF + CSV export"),
]


def render() -> None:
    df = st.session_state.get("df")
    name = st.session_state.get("filename")
    st.markdown(f"### 👋 Welcome to DataMind AI")
    st.caption(TAGLINE)

    if df is None:
        st.info("No dataset yet. Go to **Upload Dataset** (or load the built-in sample) to get started.")
        c = st.columns(4)
        c[0].markdown(kpi_card("📂", "Upload status", "No dataset"), unsafe_allow_html=True)
        c[1].markdown(kpi_card("🧾", "Records", "—"), unsafe_allow_html=True)
        c[2].markdown(kpi_card("🧱", "Columns", "—"), unsafe_allow_html=True)
        c[3].markdown(kpi_card("❤️", "Health score", "—"), unsafe_allow_html=True)
    else:
        h = health_score(df)
        c = st.columns(4)
        c[0].markdown(kpi_card("✅", "Upload status", "Dataset ready", name or ""), unsafe_allow_html=True)
        c[1].markdown(kpi_card("🧾", "Total records", f"{len(df):,}"), unsafe_allow_html=True)
        c[2].markdown(kpi_card("🧱", "Total columns", f"{df.shape[1]:,}"), unsafe_allow_html=True)
        c[3].markdown(
            kpi_card("❤️", "Health score", f"{h['score']}/100",
                     f"Complete {h['completeness']}% · Unique {h['uniqueness']}% · Valid {h['validity']}%"),
            unsafe_allow_html=True,
        )
        st.write("")
        k = compute_kpis(df)
        shown = [(i, n) for i, n in (("💰", "Total Revenue"), ("📈", "Total Profit"), ("🧾", "Total Orders")) if n in k]
        if shown:
            cols = st.columns(len(shown))
            for col, (i, n) in zip(cols, shown):
                col.markdown(kpi_card(i, n, fmt_num(k[n])), unsafe_allow_html=True)
        with st.expander("How is the health score calculated?"):
            st.write(
                "**Score = 50 × completeness + 30 × uniqueness + 20 × validity.** "
                "Completeness = share of non-missing cells; uniqueness = share of non-duplicate rows; "
                "validity = share of numeric values that are not IQR outliers (1.5×IQR rule)."
            )

    st.markdown("#### Available features")
    cols = st.columns(4)
    for i, (ico, t, d) in enumerate(FEATURES):
        cols[i % 4].markdown(kpi_card(ico, t, "", d), unsafe_allow_html=True)
        if i % 4 == 3:
            cols = st.columns(4)

    st.markdown("#### Recent activity (this session)")
    recent = st.session_state.get("recent", [])
    if recent:
        for ts, msg in reversed(recent[-8:]):
            st.write(f"`{ts}` · {msg}")
    else:
        st.caption("Nothing yet – your actions will appear here.")
