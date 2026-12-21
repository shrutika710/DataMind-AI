"""Module 9 - PDF report + CSV export. Charts are drawn natively with ReportLab (no browser/Kaleido needed)."""
from __future__ import annotations

import io
import re
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from modules.business_insights import build_insights
from modules.data_analysis import compute_kpis, descriptive_stats, group_aggregate, monthly_series
from modules.data_cleaning import quality_report
from utils.helpers import APP_NAME, TAGLINE, detect_column_types, fmt_num, is_text, log_recent, memory_mb

NAVY = colors.HexColor("#1b2358")
PURPLE = colors.HexColor("#5b3fd0")
LIGHT = colors.HexColor("#eef0fb")

_REPL = {"≈": "~", "→": "->", "↔": "<->", "–": "-", "—": "-", "…": "...", "×": "x", "≥": ">=", "≤": "<=", "’": "'", "“": '"', "”": '"', "•": "-", "✔": "", "✨": "", "⚠️": "", "ℹ️": ""}


def _clean(text) -> str:
    s = str(text)
    for k, v in _REPL.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "ignore").decode("latin-1")


def _md(text) -> str:
    """Escape for ReportLab and convert **bold**."""
    s = escape(_clean(text))
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s).replace("`", "")


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], textColor=NAVY, fontSize=26, spaceAfter=6, alignment=0),
        "tag": ParagraphStyle("tg", parent=ss["Normal"], textColor=PURPLE, fontSize=12, spaceAfter=18),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], textColor=NAVY, fontSize=16, spaceBefore=14, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], textColor=PURPLE, fontSize=12, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5),
        "small": ParagraphStyle("s", parent=ss["BodyText"], fontSize=8, textColor=colors.HexColor("#555555"), leading=11),
        "cell": ParagraphStyle("c", parent=ss["BodyText"], fontSize=8, leading=10),
    }


def _table(rows: list[list], col_widths=None, header=True) -> Table:
    st_ = _styles()["cell"]
    data = [[Paragraph(_md(c), st_) for c in r] for r in rows]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9cde8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        # header cells use white text
        data[0] = [Paragraph(f'<font color="white"><b>{_md(c)}</b></font>', st_) for c in rows[0]]
        t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(style))
    return t


def _bar_chart(labels: list[str], values: list[float], title: str) -> Drawing:
    d = Drawing(16 * cm, 7 * cm)
    d.add(String(0, 6.6 * cm, _clean(title), fontSize=10, fillColor=NAVY))
    bc = VerticalBarChart()
    bc.x, bc.y, bc.width, bc.height = 40, 40, 14 * cm, 5 * cm
    bc.data = [values]
    bc.categoryAxis.categoryNames = [_clean(l)[:14] for l in labels]
    bc.categoryAxis.labels.angle = 25
    bc.categoryAxis.labels.dy = -12
    bc.categoryAxis.labels.fontSize = 7
    bc.valueAxis.labels.fontSize = 7
    bc.valueAxis.valueMin = min(0, min(values))
    bc.bars[0].fillColor = PURPLE
    d.add(bc)
    return d


def _line_chart(xs: list[float], ys: list[float], x_labels: list[str], title: str) -> Drawing:
    d = Drawing(16 * cm, 7 * cm)
    d.add(String(0, 6.6 * cm, _clean(title), fontSize=10, fillColor=NAVY))
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 45, 35, 14 * cm, 5 * cm
    lp.data = [list(zip(xs, ys))]
    lp.lines[0].strokeColor = PURPLE
    lp.lines[0].strokeWidth = 1.6
    lp.yValueAxis.labels.fontSize = 7
    lp.xValueAxis.labels.fontSize = 7
    step = max(1, len(xs) // 6)
    lp.xValueAxis.valueSteps = xs[::step]
    lp.xValueAxis.labelTextFormat = lambda v: x_labels[int(v)] if 0 <= int(v) < len(x_labels) else ""
    d.add(lp)
    return d


def build_pdf(df: pd.DataFrame, filename: str, ai_summary: str | None = None, forecast: dict | None = None,
              sections: set[str] | None = None, cleaning_log: list[str] | None = None) -> bytes:
    sections = sections or {"overview", "quality", "kpis", "stats", "charts", "insights", "recommendations", "forecast"}
    S = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=f"{APP_NAME} Report", author=APP_NAME)
    story: list = [
        Spacer(1, 3 * cm),
        Paragraph(APP_NAME, S["title"]),
        Paragraph(_md(TAGLINE), S["tag"]),
        Paragraph("<b>Analytical Report</b>", S["h1"]),
        Paragraph(_md(f"Dataset: {filename or 'uploaded dataset'}"), S["body"]),
        Paragraph(f"Generated: {datetime.now():%d %B %Y, %H:%M}", S["body"]),
        Paragraph(f"Rows analysed: {len(df):,} | Columns: {df.shape[1]}", S["body"]),
        Spacer(1, 1 * cm),
        Paragraph("Facts in this report are calculated directly from the dataset. AI-written text, where included, is labelled as an interpretation.", S["small"]),
        PageBreak(),
    ]
    types = detect_column_types(df)
    page_w = A4[0] - 3.6 * cm

    if "overview" in sections:
        story.append(Paragraph("1. Dataset overview", S["h1"]))
        story.append(_table([
            ["Metric", "Value"],
            ["Rows", f"{len(df):,}"], ["Columns", f"{df.shape[1]}"], ["Memory", f"{memory_mb(df):.2f} MB"],
            ["Numerical columns", ", ".join(types["numeric"]) or "-"],
            ["Categorical columns", ", ".join(types["categorical"]) or "-"],
            ["Date columns", ", ".join(types["date"]) or "-"],
        ], [4.5 * cm, page_w - 4.5 * cm]))

    if "quality" in sections:
        rep = quality_report(df)
        h = rep["health"]
        story.append(Paragraph("2. Data quality report", S["h1"]))
        story.append(Paragraph(_md(f"Health score: **{h['score']}/100** = 50 x completeness ({h['completeness']}%) + 30 x uniqueness ({h['uniqueness']}%) + 20 x validity ({h['validity']}%)."), S["body"]))
        rows = [["Check", "Result"], ["Missing cells", f"{h['details']['missing_cells']:,}"], ["Duplicate rows", f"{rep['duplicates']:,}"],
                ["IQR outlier values", f"{h['details']['outlier_values']:,}"]]
        story.append(_table(rows, [5 * cm, page_w - 5 * cm]))
        if not rep["missing"].empty:
            story.append(Paragraph("Columns with missing values", S["h2"]))
            story.append(_table([["Column", "Missing", "Missing %"]] + [[str(i), f"{int(r['Missing'])}", f"{r['Missing %']}"] for i, r in rep["missing"].iterrows()][:20]))
        for msg in (rep["invalid"] + rep["type_issues"])[:10]:
            story.append(Paragraph(_md("- " + msg), S["body"]))
        if cleaning_log:
            story.append(Paragraph("Cleaning actions applied", S["h2"]))
            for line in cleaning_log[:20]:
                story.append(Paragraph(_md("- " + line), S["body"]))

    k = compute_kpis(df)
    if "kpis" in sections:
        story.append(Paragraph("3. Key performance indicators", S["h1"]))
        rows = [["KPI", "Value"]]
        for name, v in k.items():
            if name == "mapping":
                continue
            rows.append([name, f"{v[0]} ({fmt_num(v[1])})" if isinstance(v, tuple) else (f"{v:.1f}%" if name.endswith("%") else fmt_num(v))])
        if len(rows) == 1:
            story.append(Paragraph("No sales-style columns (revenue, profit, quantity, order ID) were detected, so business KPIs were skipped.", S["body"]))
        else:
            story.append(_table(rows, [6 * cm, page_w - 6 * cm]))

    if "stats" in sections:
        story.append(Paragraph("4. Statistical findings", S["h1"]))
        desc = descriptive_stats(df)
        if desc.empty:
            story.append(Paragraph("No numeric columns available.", S["body"]))
        else:
            rows = [["Column", "Mean", "Median", "Std", "Min", "Max"]]
            for i, r in desc.head(12).iterrows():
                rows.append([str(i)] + [fmt_num(r[c]) for c in ("Mean", "Median", "Std Dev", "Min", "Max")])
            story.append(_table(rows))

    if "charts" in sections:
        story.append(CondPageBreak(9 * cm))
        story.append(Paragraph("5. Charts", S["h1"]))
        m = k["mapping"]
        measure = m["revenue"] or (types["numeric"][0] if types["numeric"] else None)
        drawn = False
        if measure:
            for role in ("category", "region", "product"):
                col = m.get(role)
                if col and df[col].nunique() >= 2:
                    g = group_aggregate(df, col, measure, "sum").head(8)
                    story.append(_bar_chart([str(x) for x in g.iloc[:, 0]], [float(x) for x in g.iloc[:, 1]], f"Total {measure} by {col} (top {len(g)})"))
                    drawn = True
            if m["date"]:
                mon = monthly_series(df, m["date"], measure, "sum")
                if len(mon) >= 3:
                    story.append(_line_chart(list(range(len(mon))), [float(x) for x in mon[measure]], [f"{p:%b %y}" for p in mon["period"]], f"Monthly {measure}"))
                    drawn = True
        if not drawn:
            story.append(Paragraph("No suitable category/date columns were found for charts.", S["body"]))

    ins = build_insights(df) if ({"insights", "recommendations"} & sections) else None
    if "insights" in sections and ins:
        story.append(Paragraph("6. Insights", S["h1"]))
        for title, key in (("Trends", "trends"), ("Top performers", "top"), ("Weak performers", "weak"), ("Unusual observations", "unusual"), ("Opportunities", "opportunities")):
            if ins[key]:
                story.append(Paragraph(title, S["h2"]))
                for x in ins[key]:
                    story.append(Paragraph(_md("- " + x), S["body"]))
        if ai_summary:
            story.append(Paragraph("AI-generated interpretation (not a calculated fact)", S["h2"]))
            story.append(Paragraph(_md(ai_summary), S["body"]))

    if "recommendations" in sections and ins:
        story.append(Paragraph("7. Business recommendations", S["h1"]))
        if not ins["recommendations"]:
            story.append(Paragraph("Not enough structured data to produce grounded recommendations.", S["body"]))
        for i, r in enumerate(ins["recommendations"], 1):
            story.append(Paragraph(_md(f"**{i}. {r['observation']}**"), S["body"]))
            story.append(_table([["Evidence", r["evidence"]], ["Business impact", r["impact"]], ["Suggested action", r["action"]]],
                                [3.2 * cm, page_w - 3.2 * cm], header=False))
            story.append(Spacer(1, 6))

    if "forecast" in sections and forecast:
        story.append(Paragraph("8. Forecast", S["h1"]))
        fc = forecast["forecast"]
        story.append(Paragraph(_md(f"Method: **{forecast['method']}** on {forecast['months_used']} months of {forecast['value_col']}. "
                                   f"Backtest MAE: {fmt_num(forecast['backtest'][forecast['method']]['mae'])}."), S["body"]))
        story.append(_table([["Month", "Predicted", "Lower (~95%)", "Upper (~95%)"]] +
                            [[f"{r.period:%b %Y}", fmt_num(r.predicted), fmt_num(r.lower), fmt_num(r.upper)] for r in fc.itertuples()]))
        story.append(Paragraph("Limitations: extrapolates past patterns only and cannot anticipate promotions, price changes or market shocks.", S["small"]))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.grey)
        canvas.drawString(1.8 * cm, 1 * cm, f"{APP_NAME} - {_clean(TAGLINE)}")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1 * cm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def csv_bytes(df: pd.DataFrame, protect_formulas: bool = True) -> bytes:
    out = df.copy()
    if protect_formulas:
        for c in out.columns:
            if is_text(out[c]):
                s = out[c]
                risky = s.notna() & s.astype(str).str.match(r"^[=+@]")
                if risky.any():
                    out.loc[risky, c] = "'" + s[risky].astype(str)
    return out.to_csv(index=False).encode("utf-8-sig")


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

SECTION_LABELS = {
    "overview": "Dataset overview", "quality": "Data quality report", "kpis": "Key KPIs", "stats": "Statistical findings",
    "charts": "Charts", "insights": "Insights (+ AI summary if generated)", "recommendations": "Business recommendations", "forecast": "Forecast (if generated)",
}


def render() -> None:
    st.subheader("📄 Download Reports")
    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return
    name = st.session_state.get("filename", "dataset")

    st.markdown("#### PDF analytical report")
    chosen = st.multiselect("Sections to include", list(SECTION_LABELS), default=list(SECTION_LABELS), format_func=SECTION_LABELS.get)
    if not chosen:
        st.warning("Select at least one section.")
    elif st.button("📄 Generate PDF report", type="primary"):
        try:
            with st.spinner("Building report…"):
                pdf = build_pdf(df, name, st.session_state.get("ai_summary"), st.session_state.get("forecast"), set(chosen),
                                st.session_state.get("cleaning_log"))
            st.session_state["pdf_bytes"] = pdf
            log_recent("Generated PDF report")
            st.success("Report ready.")
        except Exception as e:
            from utils.security import safe_log_error

            safe_log_error("pdf", e)
            st.error("Could not build the PDF report. Try deselecting sections, or check that the dataset has usable columns.")
    if st.session_state.get("pdf_bytes"):
        st.download_button("⬇️ Download PDF report", st.session_state["pdf_bytes"], file_name="datamind_report.pdf", mime="application/pdf")

    st.markdown("#### Processed dataset (CSV)")
    st.caption(f"Exports the current working dataset ({len(df):,} rows) including any cleaning you applied.")
    protect = st.checkbox("Protect against spreadsheet formula injection (prefixes text cells starting with = + @ with an apostrophe)", value=True)
    st.download_button("⬇️ Download processed CSV", csv_bytes(df, protect), file_name="datamind_processed.csv", mime="text/csv")
