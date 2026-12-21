"""Module 4 - Automated data analysis. Calculation functions are UI-free."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.helpers import (
    detect_column_types,
    detect_semantic_columns,
    fmt_num,
    kpi_card,
    log_recent,
    parse_date_column,
)

# --------------------------------------------------------------------------- #
# Pure calculation functions
# --------------------------------------------------------------------------- #

def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    num = detect_column_types(df)["numeric"]
    if not num:
        return pd.DataFrame()
    rows = []
    for c in num:
        s = df[c].dropna()
        if s.empty:
            continue
        mode = s.mode()
        rows.append(
            {
                "Column": c,
                "Count": int(s.count()),
                "Mean": s.mean(),
                "Median": s.median(),
                "Mode": mode.iloc[0] if not mode.empty else np.nan,
                "Std Dev": s.std(),
                "Min": s.min(),
                "Max": s.max(),
            }
        )
    return pd.DataFrame(rows).set_index("Column")


def categorical_summary(df: pd.DataFrame, max_cols: int = 20) -> pd.DataFrame:
    cats = detect_column_types(df)["categorical"][:max_cols]
    rows = []
    for c in cats:
        s = df[c].dropna()
        if s.empty:
            continue
        vc = s.value_counts()
        rows.append(
            {
                "Column": c,
                "Unique": int(s.nunique()),
                "Most Frequent": str(vc.index[0]),
                "Frequency": int(vc.iloc[0]),
                "Mode Share %": round(100 * vc.iloc[0] / len(s), 1),
            }
        )
    return pd.DataFrame(rows).set_index("Column") if rows else pd.DataFrame()


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    num = detect_column_types(df)["numeric"]
    num = [c for c in num if df[c].nunique() > 1]
    if len(num) < 2:
        return pd.DataFrame()
    return df[num].corr(numeric_only=True)


def strong_correlations(corr: pd.DataFrame, threshold: float = 0.6) -> list[tuple[str, str, float]]:
    out = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            v = corr.loc[a, b]
            if pd.notna(v) and abs(v) >= threshold:
                out.append((a, b, float(v)))
    return sorted(out, key=lambda t: -abs(t[2]))


def group_aggregate(df: pd.DataFrame, group_col: str, value_col: str, agg: str = "sum") -> pd.DataFrame:
    if agg not in {"sum", "mean", "median", "min", "max", "count"}:
        raise ValueError(f"Unsupported aggregation: {agg}")
    if group_col not in df.columns or value_col not in df.columns:
        raise KeyError("Unknown column requested.")
    g = df.groupby(group_col, dropna=False)[value_col].agg(agg).reset_index()
    g.columns = [group_col, f"{agg}_{value_col}"]
    return g.sort_values(g.columns[1], ascending=False).reset_index(drop=True)


def top_bottom(df: pd.DataFrame, group_col: str, value_col: str, n: int = 5, agg: str = "sum"):
    g = group_aggregate(df, group_col, value_col, agg)
    return g.head(n), g.tail(n).sort_values(g.columns[1]).reset_index(drop=True)


def monthly_series(df: pd.DataFrame, date_col: str, value_col: str, agg: str = "sum") -> pd.DataFrame:
    d = parse_date_column(df[date_col])
    tmp = pd.DataFrame({"date": d, "v": df[value_col]}).dropna()
    if tmp.empty:
        return pd.DataFrame(columns=["period", value_col])
    tmp["period"] = tmp["date"].dt.to_period("M").dt.to_timestamp()
    out = tmp.groupby("period")["v"].agg(agg).reset_index()
    out.columns = ["period", value_col]
    return out.sort_values("period").reset_index(drop=True)


def compute_kpis(df: pd.DataFrame) -> dict:
    """Return a dict of KPIs; keys are only present when the needed columns exist."""
    m = detect_semantic_columns(df)
    k: dict = {"mapping": m}
    rev, prof, qty, oid = m["revenue"], m["profit"], m["quantity"], m["order_id"]
    if rev:
        k["Total Revenue"] = float(df[rev].sum())
    if prof:
        k["Total Profit"] = float(df[prof].sum())
        if rev and k.get("Total Revenue"):
            k["Profit Margin %"] = 100 * k["Total Profit"] / k["Total Revenue"]
    if oid:
        k["Total Orders"] = int(df[oid].nunique())
        if rev and k["Total Orders"] > 0:
            k["Average Order Value"] = k["Total Revenue"] / k["Total Orders"]
    if qty:
        k["Total Quantity Sold"] = float(df[qty].sum())
    if rev and m["product"]:
        g = group_aggregate(df, m["product"], rev, "sum")
        k["Best-Selling Product"] = (str(g.iloc[0, 0]), float(g.iloc[0, 1]))
    elif qty and m["product"]:
        g = group_aggregate(df, m["product"], qty, "sum")
        k["Best-Selling Product"] = (str(g.iloc[0, 0]), float(g.iloc[0, 1]))
    if rev and m["region"]:
        g = group_aggregate(df, m["region"], rev, "sum")
        k["Best-Performing Region"] = (str(g.iloc[0, 0]), float(g.iloc[0, 1]))
    return k


def kpi_cards_html(k: dict) -> list[str]:
    icons = {
        "Total Revenue": "💰", "Total Profit": "📈", "Profit Margin %": "🎯", "Total Orders": "🧾",
        "Average Order Value": "🛒", "Total Quantity Sold": "📦", "Best-Selling Product": "🏆",
        "Best-Performing Region": "🌍",
    }
    cards = []
    for name, icon in icons.items():
        if name not in k:
            continue
        v = k[name]
        if isinstance(v, tuple):
            cards.append(kpi_card(icon, name, v[0], f"Revenue/units: {fmt_num(v[1])}"))
        elif name == "Profit Margin %":
            cards.append(kpi_card(icon, name, f"{v:.1f}%"))
        else:
            cards.append(kpi_card(icon, name, fmt_num(v)))
    return cards


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def render() -> None:
    st.subheader("📊 Automated Data Analysis")
    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return
    types = detect_column_types(df)

    with st.spinner("Analysing dataset…"):
        k = compute_kpis(df)
        desc = descriptive_stats(df)
        corr = correlation_matrix(df)

    st.markdown("#### Key Performance Indicators")
    cards = kpi_cards_html(k)
    if cards:
        for i in range(0, len(cards), 4):
            cols = st.columns(4)
            for c, html_card in zip(cols, cards[i : i + 4]):
                c.markdown(html_card, unsafe_allow_html=True)
        st.caption("Detected columns: " + ", ".join(f"{r}→`{c}`" for r, c in k["mapping"].items() if c))
    else:
        st.info(
            "No sales-style columns (revenue, profit, quantity, order ID) were detected, "
            "so business KPIs are skipped. Generic statistics are shown below."
        )

    t1, t2, t3, t4 = st.tabs(["Descriptive statistics", "Categorical summary", "Correlations", "Category performance"])
    with t1:
        if desc.empty:
            st.info("No numeric columns found.")
        else:
            st.dataframe(desc.style.format("{:,.2f}"), width="stretch")
    with t2:
        cs = categorical_summary(df)
        st.dataframe(cs, width="stretch") if not cs.empty else st.info("No categorical columns found.")
    with t3:
        if corr.empty:
            st.info("Need at least two numeric columns with variation to compute correlations.")
        else:
            st.dataframe(corr.style.format("{:.2f}").background_gradient(cmap="coolwarm", vmin=-1, vmax=1), width="stretch")
            sc = strong_correlations(corr)
            if sc:
                st.markdown("**Strong relationships (|r| ≥ 0.6):**")
                for a, b, v in sc[:8]:
                    st.write(f"- `{a}` ↔ `{b}`: r = {v:.2f}")
            st.caption("Correlation does not imply causation.")
    with t4:
        if not types["categorical"] or not types["numeric"]:
            st.info("Need at least one categorical and one numeric column.")
        else:
            c1, c2, c3 = st.columns(3)
            gcol = c1.selectbox("Group by", types["categorical"], key="an_group")
            default_val = k["mapping"].get("revenue")
            idx = types["numeric"].index(default_val) if default_val in types["numeric"] else 0
            vcol = c2.selectbox("Measure", types["numeric"], index=idx, key="an_val")
            agg = c3.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "count"], key="an_agg")
            if df[gcol].nunique() > 500:
                st.warning(f"`{gcol}` has {df[gcol].nunique():,} unique values; showing the top 500 groups.")
            g = group_aggregate(df, gcol, vcol, agg).head(500)
            top, bottom = top_bottom(df, gcol, vcol, 5, agg)
            a, b = st.columns(2)
            a.markdown("**🏆 Top 5**")
            a.dataframe(top, width="stretch", hide_index=True)
            b.markdown("**⚠️ Lowest 5**")
            b.dataframe(bottom, width="stretch", hide_index=True)
            with st.expander("Full aggregation table"):
                st.dataframe(g, width="stretch", hide_index=True)

    log_recent("Viewed data analysis")
