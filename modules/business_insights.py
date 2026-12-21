"""Module 7 - Business insights. Every finding is computed from the data; AI only narrates it."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import streamlit as st

from modules.data_analysis import group_aggregate, monthly_series
from utils.helpers import (
    detect_column_types,
    detect_semantic_columns,
    fmt_num,
    log_recent,
    outlier_counts_iqr,
)

# --------------------------------------------------------------------------- #
# Pure insight generation
# --------------------------------------------------------------------------- #

def _dimensions(df: pd.DataFrame, m: dict) -> list[tuple[str, str]]:
    dims = [(r, m[r]) for r in ("product", "category", "region") if m.get(r) and df[m[r]].nunique() >= 2]
    if not dims:
        types = detect_column_types(df)
        low = [c for c in types["categorical"] if 2 <= df[c].nunique() <= 30 and c != m.get("order_id") and c != m.get("customer")]
        dims = [("group", c) for c in low[:2]]
    return dims


def build_insights(df: pd.DataFrame) -> dict:
    types = detect_column_types(df)
    m = detect_semantic_columns(df)
    measure = m["revenue"] or (types["numeric"][0] if types["numeric"] else None)
    out: dict = {"measure": measure, "trends": [], "top": [], "weak": [], "unusual": [], "opportunities": [], "recommendations": [], "facts": {}}
    if measure is None or df.empty:
        return out
    total = float(df[measure].sum())
    out["facts"]["measure"] = measure
    out["facts"]["total"] = total

    # ---- trends --------------------------------------------------------- #
    mon = None
    if m["date"]:
        mon = monthly_series(df, m["date"], measure, "sum")
        if len(mon) >= 2:
            v = mon[measure]
            out["facts"]["months"] = int(len(mon))
            best, worst = mon.loc[v.idxmax()], mon.loc[v.idxmin()]
            out["trends"].append(f"Best month: {best['period']:%b %Y} ({fmt_num(best[measure])}); weakest: {worst['period']:%b %Y} ({fmt_num(worst[measure])}).")
            if len(mon) >= 6:
                recent, prev = v.tail(3).sum(), v.iloc[-6:-3].sum()
                if prev:
                    ch = 100 * (recent - prev) / abs(prev)
                    out["facts"]["recent_change_pct"] = ch
                    word = "Growth" if ch > 0 else "Decline"
                    out["trends"].append(f"{word}: the last 3 months total {fmt_num(recent)} vs {fmt_num(prev)} in the previous 3 months ({ch:+.1f}%).")
                    r_start = mon["period"].iloc[-3]
                    r_end = mon["period"].iloc[-1]
                    if ch <= -5:
                        out["recommendations"].append(dict(
                            observation=f"{measure} has declined recently.",
                            evidence=f"{r_start:%b}–{r_end:%b %Y}: {fmt_num(recent)} vs {fmt_num(prev)} in the prior 3 months ({ch:+.1f}%).",
                            impact=f"At this pace the business is losing about {fmt_num(abs(recent - prev))} per quarter versus the earlier level.",
                            action="Review recent pricing, stock availability and campaigns; compare the weakest segments below to find where the drop is concentrated.",
                            priority=1))
                    elif ch >= 5:
                        out["recommendations"].append(dict(
                            observation=f"{measure} is growing.",
                            evidence=f"Last 3 months {fmt_num(recent)} vs {fmt_num(prev)} before ({ch:+.1f}%).",
                            impact=f"An extra {fmt_num(recent - prev)} per quarter compared with the previous period.",
                            action="Identify which segments drive the growth and make sure inventory and marketing capacity can sustain it.",
                            priority=2))
            if len(mon) >= 13:
                mon["m"] = mon["period"].dt.month
                seas = mon.groupby("m")[measure].mean()
                peak_m, low_m = int(seas.idxmax()), int(seas.idxmin())
                mname = lambda i: pd.Timestamp(2000, i, 1).strftime("%B")
                ratio = seas.max() / seas.mean() if seas.mean() else np.nan
                if pd.notna(ratio) and ratio >= 1.15:
                    out["trends"].append(f"Seasonality: {mname(peak_m)} is typically the strongest month ({ratio:.2f}× the monthly average); {mname(low_m)} the weakest.")
                    out["recommendations"].append(dict(
                        observation=f"Sales are seasonal, peaking in {mname(peak_m)}.",
                        evidence=f"Average {mname(peak_m)} = {fmt_num(seas.max())} vs overall monthly average {fmt_num(seas.mean())} ({ratio:.2f}×); {mname(low_m)} averages {fmt_num(seas.min())}.",
                        impact="Stock-outs in peak months or idle capacity in weak months directly affect revenue.",
                        action=f"Plan inventory and promotions ahead of {mname(peak_m)} and run demand-stimulating offers in {mname(low_m)}.",
                        priority=3))
            # unusual months (z-score)
            if len(mon) >= 6 and v.std() > 0:
                z = (v - v.mean()) / v.std()
                for idx in z[abs(z) >= 2].index:
                    out["unusual"].append(f"{mon.loc[idx, 'period']:%b %Y} was unusual: {fmt_num(v[idx])} ({z[idx]:+.1f} standard deviations from the monthly mean).")

    # ---- performance by dimension ------------------------------------- #
    for role, col in _dimensions(df, m):
        g = group_aggregate(df, col, measure, "sum")
        vcol = g.columns[1]
        if len(g) < 2 or total <= 0:
            continue
        top, low = g.iloc[0], g.iloc[-1]
        top_share, low_share = 100 * top[vcol] / total, 100 * low[vcol] / total
        mean_val = g[vcol].mean()
        out["top"].append(f"{col}: **{top[col]}** leads with {fmt_num(top[vcol])} ({top_share:.1f}% of {measure}).")
        out["weak"].append(f"{col}: **{low[col]}** is lowest with {fmt_num(low[vcol])} ({low_share:.1f}% of {measure}), {100 * (mean_val - low[vcol]) / mean_val:.0f}% below the group average.")
        top3 = g[vcol].head(3).sum() / total * 100
        if len(g) > 4 and top3 >= 60:
            out["opportunities"].append(f"Concentration risk in {col}: the top 3 of {len(g)} account for {top3:.0f}% of {measure}.")
            out["recommendations"].append(dict(
                observation=f"{measure} is concentrated in a few {col} values.",
                evidence=f"Top 3 {col} = {top3:.1f}% of total {measure} ({', '.join(map(str, g[col].head(3)))}).",
                impact="Dependence on a few items increases risk if one of them underperforms.",
                action=f"Grow mid-ranked {col} values through bundling and targeted promotion to diversify.",
                priority=3))
        gap = mean_val - low[vcol]
        out["recommendations"].append(dict(
            observation=f"Lowest-performing {col}: {low[col]}.",
            evidence=f"{fmt_num(low[vcol])} ({low_share:.1f}% of total) vs group average {fmt_num(mean_val)}; best is {top[col]} at {fmt_num(top[vcol])}.",
            impact=f"Illustrative upside: lifting {low[col]} to the average would add about {fmt_num(gap)} ({100 * gap / total:.1f}% of total {measure}).",
            action=f"Investigate why {low[col]} lags (pricing, availability, marketing reach); fix or reduce investment if it is structurally weak.",
            priority=2))
        out["recommendations"].append(dict(
            observation=f"Top-performing {col}: {top[col]}.",
            evidence=f"{fmt_num(top[vcol])} = {top_share:.1f}% of total {measure}.",
            impact=f"Protecting this single segment safeguards {top_share:.1f}% of {measure}.",
            action=f"Ensure supply and visibility for {top[col]} and replicate what works to similar {col} values.",
            priority=3))

        # margin analysis
        if m["profit"] and m["revenue"]:
            mg = df.groupby(col)[[m["revenue"], m["profit"]]].sum()
            mg = mg[mg[m["revenue"]] > 0]
            if len(mg) >= 2:
                mg["margin"] = 100 * mg[m["profit"]] / mg[m["revenue"]]
                avg_margin = 100 * mg[m["profit"]].sum() / mg[m["revenue"]].sum()
                big = mg.sort_values(m["revenue"], ascending=False).head(max(3, len(mg) // 2))
                lowm = big["margin"].idxmin()
                if big.loc[lowm, "margin"] < avg_margin - 2:
                    out["opportunities"].append(f"{col} '{lowm}' sells well but earns only {big.loc[lowm, 'margin']:.1f}% margin (overall {avg_margin:.1f}%).")
                    uplift = big.loc[lowm, m["revenue"]] * (avg_margin - big.loc[lowm, "margin"]) / 100
                    out["recommendations"].append(dict(
                        observation=f"{lowm} has a below-average margin despite high revenue.",
                        evidence=f"Margin {big.loc[lowm, 'margin']:.1f}% vs overall {avg_margin:.1f}%; revenue {fmt_num(big.loc[lowm, m['revenue']])}.",
                        impact=f"Illustrative: reaching the average margin would add about {fmt_num(uplift)} profit.",
                        action="Review supplier cost, discounting and price points for this segment.",
                        priority=1))
                hi = mg["margin"].idxmax()
                out["top"].append(f"Highest margin {col}: **{hi}** at {mg.loc[hi, 'margin']:.1f}%.")

    # ---- customers ------------------------------------------------------ #
    if m["customer"] and m["order_id"]:
        per = df.groupby(m["customer"])[m["order_id"]].nunique()
        if len(per) >= 10:
            repeat = 100 * (per > 1).mean()
            out["facts"]["repeat_pct"] = repeat
            out["opportunities"].append(f"{repeat:.0f}% of {len(per):,} customers ordered more than once.")
            if repeat < 60:
                out["recommendations"].append(dict(
                    observation="A large share of customers buy only once.",
                    evidence=f"{100 - repeat:.0f}% of {len(per):,} customers have a single order; repeat rate {repeat:.0f}%.",
                    impact="Raising repeat purchases is usually cheaper than acquiring new customers.",
                    action="Launch follow-up emails, loyalty offers or bundles for first-time buyers.",
                    priority=2))

    # ---- unusual -------------------------------------------------------- #
    oc = outlier_counts_iqr(df, [measure])
    if measure in oc:
        s = df[measure].dropna()
        out["unusual"].append(f"{oc[measure]} {measure} values ({100 * oc[measure] / len(s):.1f}%) fall outside the 1.5×IQR fences – large transactions or possible data errors.")
    if not out["unusual"]:
        out["unusual"].append("No statistically unusual months or values were detected.")

    out["recommendations"].sort(key=lambda r: r.get("priority", 9))
    if not out["recommendations"]:
        out["opportunities"].append("Not enough structured columns (date, product/category/region) to derive grounded recommendations.")
    return out


def insights_for_ai(ins: dict) -> str:
    """Compact verified findings (no raw rows) for AI narration."""
    payload = {k: ins[k] for k in ("trends", "top", "weak", "unusual", "opportunities")}
    payload["recommendations"] = [{k: r[k] for k in ("observation", "evidence", "impact", "action")} for r in ins["recommendations"][:6]]
    payload["measure"] = ins.get("measure")
    return json.dumps(payload, default=str)[:7000]


def insights_markdown(ins: dict) -> str:
    lines = []
    for title, key in (("Trends", "trends"), ("Top performers", "top"), ("Weak performers", "weak"), ("Unusual observations", "unusual"), ("Opportunities", "opportunities")):
        if ins[key]:
            lines.append(f"## {title}")
            lines += [f"- {x}" for x in ins[key]]
    if ins["recommendations"]:
        lines.append("## Recommendations")
        for i, r in enumerate(ins["recommendations"], 1):
            lines.append(f"{i}. **{r['observation']}** Evidence: {r['evidence']} Impact: {r['impact']} Action: {r['action']}")
    return "\n".join(lines)


SUMMARY_PROMPT = """You are a business analyst. Using ONLY the verified findings below, write an executive summary (max 150 words)
for a non-technical manager: 1 sentence overview, 3 bullet points of the most important takeaways, 1 sentence on what to do first.
Do not introduce new numbers. If something is a hypothesis, say so.

VERIFIED FINDINGS (JSON):
{facts}"""


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def _bullets(items: list[str]) -> None:
    for it in items:
        st.markdown("- " + it)


def render() -> None:
    from modules.ai_assistant import ai_available, call_gemini
    from utils.security import get_api_key

    st.subheader("💡 AI Business Insights")
    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return
    with st.spinner("Analysing your data for insights…"):
        ins = build_insights(df)
    if ins["measure"] is None:
        st.warning("No numeric column found, so numeric insights can't be generated.")
        return
    st.session_state["insights"] = ins
    st.caption(f"All findings below are calculated from your data (measure: `{ins['measure']}`).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 📈 Trends & growth/decline")
        _bullets(ins["trends"] or ["No date column available for trend analysis."])
        st.markdown("##### 🏆 Top performers")
        _bullets(ins["top"] or ["—"])
    with c2:
        st.markdown("##### ⚠️ Weak performers")
        _bullets(ins["weak"] or ["—"])
        st.markdown("##### 🔍 Unusual observations")
        _bullets(ins["unusual"])
    if ins["opportunities"]:
        st.markdown("##### 🚀 Opportunities")
        _bullets(ins["opportunities"])

    st.markdown("#### ✅ Actionable recommendations")
    if not ins["recommendations"]:
        st.info("Not enough structured data to generate grounded recommendations.")
    for i, r in enumerate(ins["recommendations"], 1):
        st.markdown(
            f"<div class='rec'><b>{i}. {html.escape(r['observation'])}</b><br>"
            f"<b>Evidence:</b> {html.escape(r['evidence'])}<br>"
            f"<b>Business impact:</b> {html.escape(r['impact'])}<br>"
            f"<b>Suggested action:</b> {html.escape(r['action'])}</div>",
            unsafe_allow_html=True,
        )
    if ins["recommendations"]:
        st.caption("“Illustrative” impacts are simple arithmetic on your data, not forecasts.")

    st.markdown("#### ✨ AI executive summary")
    if not ai_available():
        st.info("Add a Gemini API key in the sidebar to generate a narrative summary of these verified findings.")
    elif st.button("Generate AI summary"):
        try:
            with st.spinner("Asking Gemini…"):
                txt = call_gemini(SUMMARY_PROMPT.format(facts=insights_for_ai(ins)), get_api_key(st.session_state.get("api_key")), temperature=0.3)
            st.session_state["ai_summary"] = txt
        except RuntimeError as e:
            st.error(str(e))
    if st.session_state.get("ai_summary"):
        st.markdown('<span class="pill ai">✨ AI-generated interpretation of the findings above</span>', unsafe_allow_html=True)
        st.write(st.session_state["ai_summary"])
    log_recent("Viewed business insights")
