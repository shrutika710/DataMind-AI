"""Module 5 - Interactive visualisations (Plotly)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.data_analysis import correlation_matrix, group_aggregate, monthly_series
from utils.helpers import detect_column_types, detect_semantic_columns, log_recent, plotly_layout

CHART_TYPES = ["Bar", "Line", "Pie", "Histogram", "Scatter", "Box", "Correlation heatmap"]
MAX_SCATTER_POINTS = 5000


# --------------------------------------------------------------------------- #
# Pure chart builders
# --------------------------------------------------------------------------- #

def build_chart(
    df: pd.DataFrame,
    kind: str,
    x: str | None = None,
    y: str | None = None,
    color: str | None = None,
    agg: str = "sum",
    title: str | None = None,
    top_n: int = 20,
) -> go.Figure:
    """Build a Plotly figure from real data. Raises ValueError with a friendly message on bad input."""
    kind = kind.lower()
    for col in (x, y, color):
        if col and col not in df.columns:
            raise ValueError(f"Column '{col}' does not exist in the dataset.")
    if df.empty:
        raise ValueError("No rows to plot (filters may be too strict).")
    types = detect_column_types(df)

    if kind == "bar":
        if not x:
            raise ValueError("Choose a category column for the X axis.")
        if y and y in types["numeric"]:
            g = group_aggregate(df, x, y, agg).head(top_n)
            vcol = g.columns[1]
            fig = px.bar(g, x=x, y=vcol, text_auto=".3s", labels={vcol: f"{agg.title()} of {y}"})
        else:
            g = df[x].value_counts().head(top_n).reset_index()
            g.columns = [x, "Count"]
            fig = px.bar(g, x=x, y="Count", text_auto=True)
        default_title = f"{(agg.title() + ' of ' + y) if y else 'Count'} by {x}"

    elif kind == "line":
        if not x or not y:
            raise ValueError("Choose X (date or category) and Y (numeric) columns.")
        if x in types["date"] or pd.api.types.is_datetime64_any_dtype(df[x]):
            g = monthly_series(df, x, y, agg)
            if g.empty:
                raise ValueError(f"Could not parse any dates in '{x}'.")
            fig = px.line(g, x="period", y=y, markers=True, labels={"period": x, y: f"{agg.title()} of {y}"})
            default_title = f"Monthly {agg} of {y}"
        else:
            g = df.groupby(x)[y].agg(agg).reset_index().sort_values(x)
            fig = px.line(g, x=x, y=y, markers=True)
            default_title = f"{agg.title()} of {y} by {x}"

    elif kind == "pie":
        if not x:
            raise ValueError("Choose a category column.")
        if y and y in types["numeric"]:
            g = group_aggregate(df, x, y, "sum" if agg not in ("sum", "count") else agg)
            names, vals = g.columns[0], g.columns[1]
        else:
            g = df[x].value_counts().reset_index()
            g.columns = [x, "Count"]
            names, vals = x, "Count"
        if len(g) > 10:
            other = g.iloc[10:][vals].sum()
            g = pd.concat([g.head(10), pd.DataFrame({names: ["Other"], vals: [other]})], ignore_index=True)
        if (g[vals] < 0).any():
            raise ValueError("Pie charts need non-negative values; this column has negatives.")
        fig = px.pie(g, names=names, values=vals, hole=0.35)
        default_title = f"Share of {y or 'records'} by {x}"

    elif kind == "histogram":
        if not x or x not in types["numeric"]:
            raise ValueError("Histograms need a numeric X column.")
        fig = px.histogram(df, x=x, color=color if color in types["categorical"] else None, nbins=30, marginal="box")
        default_title = f"Distribution of {x}"

    elif kind == "scatter":
        if not x or not y or x not in types["numeric"] or y not in types["numeric"]:
            raise ValueError("Scatter plots need numeric X and Y columns.")
        d = df.sample(MAX_SCATTER_POINTS, random_state=0) if len(df) > MAX_SCATTER_POINTS else df
        fig = px.scatter(d, x=x, y=y, color=color if color in types["categorical"] else None, opacity=0.7)
        default_title = f"{y} vs {x}" + (" (sampled)" if len(df) > MAX_SCATTER_POINTS else "")

    elif kind == "box":
        if not y or y not in types["numeric"]:
            raise ValueError("Box plots need a numeric Y column.")
        xx = x if x in types["categorical"] else None
        if xx and df[xx].nunique() > 30:
            keep = df[xx].value_counts().head(30).index
            d = df[df[xx].isin(keep)]
        else:
            d = df
        fig = px.box(d, x=xx, y=y, points="outliers")
        default_title = f"{y}" + (f" by {xx}" if xx else "")

    elif kind in ("correlation heatmap", "heatmap"):
        corr = correlation_matrix(df)
        if corr.empty:
            raise ValueError("Need at least two numeric columns with variation for a correlation heatmap.")
        fig = px.imshow(corr.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        default_title = "Correlation heatmap"
    else:
        raise ValueError(f"Unsupported chart type: {kind}")

    return plotly_layout(fig, title or default_title)


def recommend_charts(df: pd.DataFrame) -> list[dict]:
    """Return chart specs suited to the dataset's structure."""
    types = detect_column_types(df)
    m = detect_semantic_columns(df)
    num, cat, dates = types["numeric"], types["categorical"], types["date"]
    low_card = [c for c in cat if 2 <= df[c].nunique() <= 30]
    measure = m["revenue"] or (num[0] if num else None)
    recs: list[dict] = []
    if dates and measure:
        recs.append(dict(kind="line", x=dates[0] if m["date"] is None else m["date"], y=measure, agg="sum",
                         why="Time column + measure → trend over time"))
    for gcol in ([m["product"], m["category"], m["region"]] if any([m["product"], m["category"], m["region"]]) else low_card[:2]):
        if gcol and gcol in df.columns and measure and df[gcol].nunique() >= 2:
            recs.append(dict(kind="bar", x=gcol, y=measure, agg="sum", why=f"Compare {measure} across {gcol}"))
    pie_col = m["category"] or m["region"] or (low_card[0] if low_card else None)
    if pie_col and measure and df[pie_col].nunique() <= 12:
        recs.append(dict(kind="pie", x=pie_col, y=measure, agg="sum", why=f"Share of {measure} by {pie_col}"))
    if measure:
        recs.append(dict(kind="histogram", x=measure, why=f"Distribution of {measure}"))
    if len(num) >= 2:
        a, b = (m["revenue"], m["profit"]) if m["revenue"] and m["profit"] else (num[0], num[1])
        recs.append(dict(kind="scatter", x=a, y=b, why=f"Relationship between {a} and {b}"))
    if measure and low_card:
        recs.append(dict(kind="box", x=(m["category"] or low_card[0]), y=measure, why="Spread and outliers per group"))
    if len(num) >= 3:
        recs.append(dict(kind="heatmap", why="Correlations among numeric columns"))
    return recs[:8]


def apply_filters(df: pd.DataFrame, cat_filters: dict[str, list], num_filters: dict[str, tuple[float, float]]) -> pd.DataFrame:
    out = df
    for c, vals in cat_filters.items():
        if c in out.columns and vals:
            out = out[out[c].isin(vals)]
    for c, (lo, hi) in num_filters.items():
        if c in out.columns:
            out = out[(out[c] >= lo) & (out[c] <= hi)]
    return out


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def render() -> None:
    st.subheader("📈 Interactive Visualizations")
    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return
    types = detect_column_types(df)

    # ---- Filters
    with st.expander("🔎 Filters", expanded=False):
        cat_filters, num_filters = {}, {}
        fc = [c for c in types["categorical"] if 2 <= df[c].nunique() <= 50][:6]
        cols = st.columns(3) if fc else []
        for i, c in enumerate(fc):
            cat_filters[c] = cols[i % 3].multiselect(c, sorted(df[c].dropna().astype(str).unique()), key=f"vf_{c}")
        nc = [c for c in types["numeric"] if df[c].nunique() > 1][:4]
        cols = st.columns(2) if nc else []
        for i, c in enumerate(nc):
            lo, hi = float(df[c].min()), float(df[c].max())
            num_filters[c] = cols[i % 2].slider(c, lo, hi, (lo, hi), key=f"vn_{c}")
        # categorical filter values are compared as strings
        fdf = df.copy()
        for c, vals in cat_filters.items():
            if vals:
                fdf = fdf[fdf[c].astype(str).isin(vals)]
        fdf = apply_filters(fdf, {}, {c: r for c, r in num_filters.items() if r != (float(df[c].min()), float(df[c].max()))})
    if len(fdf) != len(df):
        st.caption(f"Filters applied: {len(fdf):,} of {len(df):,} rows.")

    tab_auto, tab_custom = st.tabs(["✨ Recommended charts", "🛠️ Custom chart builder"])

    with tab_auto:
        recs = recommend_charts(fdf)
        if not recs:
            st.info("Not enough structured columns to recommend charts. Try the custom builder.")
        for i in range(0, len(recs), 2):
            cols = st.columns(2)
            for col, r in zip(cols, recs[i : i + 2]):
                with col:
                    try:
                        fig = build_chart(fdf, r["kind"], r.get("x"), r.get("y"), agg=r.get("agg", "sum"))
                        fig.update_layout(height=360)
                        st.plotly_chart(fig, width="stretch", key=f"rec_{i}_{r['kind']}_{r.get('x')}")
                        st.caption(r["why"])
                    except ValueError as e:
                        st.warning(str(e))

    with tab_custom:
        c1, c2, c3 = st.columns(3)
        kind = c1.selectbox("Chart type", CHART_TYPES, key="vc_kind")
        allcols = list(fdf.columns)
        x = y = color = None
        agg = "sum"
        if kind != "Correlation heatmap":
            x = c2.selectbox("X axis", allcols, key="vc_x")
            ycands = ["(none)"] + types["numeric"]
            ysel = c3.selectbox("Y axis (numeric)", ycands, key="vc_y")
            y = None if ysel == "(none)" else ysel
            c4, c5, c6 = st.columns(3)
            if kind in ("Bar", "Line", "Pie"):
                agg = c4.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "count"], key="vc_agg")
            if kind in ("Histogram", "Scatter"):
                csel = c5.selectbox("Colour by", ["(none)"] + types["categorical"], key="vc_col")
                color = None if csel == "(none)" else csel
            title = c6.text_input("Chart title (optional)", key="vc_title")
        else:
            title = c2.text_input("Chart title (optional)", key="vc_title")
        try:
            fig = build_chart(fdf, kind, x, y, color, agg, title or None)
            st.plotly_chart(fig, width="stretch", key="custom_chart")
            log_recent(f"Built {kind} chart")
        except ValueError as e:
            st.warning(str(e))
