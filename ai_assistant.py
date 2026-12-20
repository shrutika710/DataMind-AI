"""Module 6 - DataMind AI Assistant.

Safe analytics pipeline
-----------------------
1. Gemini (or a built-in rule-based fallback) turns the question into a *structured plan* (JSON).
2. `validate_plan` checks the operation and every column name against a whitelist / the real schema.
3. `execute_plan` runs predefined pandas functions - AI-generated code is NEVER executed.
4. Only the verified, aggregated results (never the raw dataset) are sent back to Gemini for a
   plain-English explanation. Calculated facts and AI interpretation are shown separately.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_analysis import (
    correlation_matrix,
    descriptive_stats,
    group_aggregate,
    monthly_series,
    strong_correlations,
)
from utils.helpers import (
    detect_column_types,
    detect_semantic_columns,
    fmt_num,
    log_recent,
    outlier_counts_iqr,
    parse_date_column,
    plotly_layout,
)
from utils.security import ai_safe_sample, get_api_key, looks_sensitive, redact, safe_log_error

DEFAULT_MODEL = "gemini-2.5-flash"
ALLOWED_OPS = {"aggregate", "top_n", "bottom_n", "trend", "compare", "correlation", "outliers", "describe", "recommendations", "none"}
ALLOWED_AGGS = {"sum", "mean", "median", "min", "max", "count", "nunique"}
ALLOWED_FILTER_OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "contains"}
MAX_TABLE_ROWS_TO_AI = 25
EXAMPLES = [
    "What is the total revenue?",
    "Which product generated the highest sales?",
    "What are the top five products?",
    "Which region has the lowest performance?",
    "Show monthly sales trends.",
    "Identify unusual patterns in the dataset.",
    "Compare the performance of different categories.",
    "Give me three business recommendations.",
]


class PlanError(Exception):
    """A plan failed validation; the message is safe to show to the user."""


@dataclass
class AnalysisResult:
    op: str
    title: str
    scalar: float | None = None
    table: pd.DataFrame | None = None
    extra: pd.DataFrame | None = None
    chart: dict | None = None
    facts: list[str] = field(default_factory=list)
    note: str | None = None


# --------------------------------------------------------------------------- #
# Gemini wrapper
# --------------------------------------------------------------------------- #

def get_model_name() -> str:
    try:
        if "GEMINI_MODEL" in st.secrets:
            return str(st.secrets["GEMINI_MODEL"])
    except Exception:
        pass
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def call_gemini(prompt: str, api_key: str, json_mode: bool = False, temperature: float = 0.1) -> str:
    """Single Gemini call. Raises RuntimeError with a redacted, user-safe message on failure."""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=45_000))
        cfg = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        resp = client.models.generate_content(model=get_model_name(), contents=prompt, config=cfg)
        text = (resp.text or "").strip()
        if not text:
            raise RuntimeError("The model returned an empty response.")
        return text
    except RuntimeError:
        raise
    except Exception as e:  # network, quota, invalid key, safety block ...
        safe_log_error("gemini", e)
        msg = redact(str(e))
        low = msg.lower()
        if "api key" in low or "api_key" in low or "permission" in low or "401" in low or "403" in low:
            raise RuntimeError("Gemini rejected the request (invalid API key or no permission). Please check your key.")
        if "quota" in low or "429" in low or "rate" in low:
            raise RuntimeError("Gemini rate limit or quota reached. Please retry in a moment.")
        if "timeout" in low or "timed out" in low or "connect" in low:
            raise RuntimeError("Could not reach Gemini (network/timeout).")
        raise RuntimeError(f"Gemini request failed ({type(e).__name__}).")


def ai_available() -> bool:
    return bool(get_api_key(st.session_state.get("api_key")))


# --------------------------------------------------------------------------- #
# Schema context (privacy-aware)
# --------------------------------------------------------------------------- #

def build_schema_context(df: pd.DataFrame) -> dict:
    types = detect_column_types(df)
    cols = []
    for c in df.columns:
        kind = "numeric" if c in types["numeric"] else "date" if c in types["date"] else "categorical"
        info: dict[str, Any] = {"name": c, "type": kind}
        if looks_sensitive(c):
            info["note"] = "sensitive - values hidden"
        elif kind == "categorical" and df[c].nunique() <= 30:
            info["values"] = [str(v) for v in df[c].dropna().unique()[:30]]
        elif kind == "categorical":
            info["unique_count"] = int(df[c].nunique())
        cols.append(info)
    return {"rows": int(len(df)), "columns": cols, "detected_roles": {k: v for k, v in detect_semantic_columns(df).items() if v}}


PLAN_INSTRUCTIONS = """You are the planning stage of a data-analysis assistant. Convert the user's question into ONE JSON analysis plan.
You must NOT write code. Use only column names from the schema.

Plan fields (use null when not needed):
{
 "operation": one of ["aggregate","top_n","bottom_n","trend","compare","correlation","outliers","describe","recommendations","none"],
 "measure": numeric column to calculate on (or any column when agg is "count"/"nunique"),
 "measure2": second numeric column (correlation only),
 "agg": one of ["sum","mean","median","min","max","count","nunique"],
 "group_by": categorical column to group by,
 "date_column": date column (trend, or when filtering by year/month),
 "n": integer for top/bottom lists (default 5),
 "year": integer year filter or null,
 "month": integer 1-12 filter or null,
 "filters": [{"column": str, "op": one of ["==","!=",">",">=","<","<=","in","contains"], "value": any}],
 "reason": short note; if the question cannot be answered from the schema use operation "none" and explain why
}
Guidance:
- "total/sum" -> aggregate with agg "sum"; "average" -> agg "mean"; "how many X" -> agg "count" or "nunique".
- "which X has highest/best/most" -> top_n with n=1 (group_by = X). "lowest/worst/weakest" -> bottom_n with n=1.
- "top five products" -> top_n, n=5, group_by product column.
- "monthly trend" -> trend with date_column. "compare categories" -> compare with group_by.
- "unusual/anomalies/outliers" -> outliers. "recommendations/advice/what should we do" -> recommendations (n = how many).
- "revenue/sales" refers to the revenue role in detected_roles when present.
Return JSON only."""


def _plan_prompt(question: str, schema: dict, history: list[dict]) -> str:
    prior = [{"question": h["content"], "plan": h.get("plan")} for h in history[-6:] if h["role"] == "user" and h.get("plan")]
    return (
        PLAN_INSTRUCTIONS
        + "\n\nDATASET SCHEMA (no raw rows):\n" + json.dumps(schema, default=str)
        + "\n\nPREVIOUS QUESTIONS (for follow-ups like 'and by region?'):\n" + json.dumps(prior[-3:], default=str)
        + "\n\nUSER QUESTION:\n" + question.strip()[:600]
    )


# --------------------------------------------------------------------------- #
# Rule-based fallback planner (works with no API key / when the API fails)
# --------------------------------------------------------------------------- #

_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def rule_based_plan(question: str, df: pd.DataFrame) -> dict:
    q = question.lower()
    types = detect_column_types(df)
    m = detect_semantic_columns(df)
    plan: dict[str, Any] = {k: None for k in ("operation", "measure", "measure2", "agg", "group_by", "date_column", "n", "year", "month", "filters", "reason")}
    plan["filters"] = []

    # measure
    measure = None
    for c in types["numeric"]:
        if c.lower() in q:
            measure = c
            break
    if not measure:
        for word, role in (("revenue", "revenue"), ("sales", "revenue"), ("profit", "profit"), ("cost", "cost"),
                           ("quantity", "quantity"), ("units", "quantity")):
            if word in q and m.get(role):
                measure = m[role]
                break
    if not measure:
        measure = m.get("revenue") or (types["numeric"][0] if types["numeric"] else None)
    plan["measure"] = measure

    # group by
    group = None
    for c in types["categorical"] + types["date"]:
        if c.lower() in q or c.lower().rstrip("s") in q:
            group = c
            break
    if not group:
        for word, role in (("product", "product"), ("categor", "category"), ("region", "region"), ("customer", "customer"),
                           ("country", "region"), ("city", "region"), ("state", "region")):
            if word in q and m.get(role):
                group = m[role]
                break
    plan["group_by"] = group if group in types["categorical"] else None
    plan["date_column"] = m.get("date")

    ym = re.search(r"\b(19|20)\d{2}\b", q)
    if ym:
        plan["year"] = int(ym.group(0))

    n = None
    nm = re.search(r"\b(?:top|bottom|best|worst|lowest|highest)\s+(\d+|" + "|".join(_NUMBER_WORDS) + r")\b", q)
    if nm:
        t = nm.group(1)
        n = int(t) if t.isdigit() else _NUMBER_WORDS[t]
    plan["n"] = n

    low_words = ("lowest", "worst", "weakest", "least", "bottom", "poor", "underperform", "minimum")
    high_words = ("highest", "best", "most", "top", "largest", "biggest", "maximum", "leading")

    if re.search(r"recommend|advice|what should|suggest|opportunit", q):
        plan["operation"] = "recommendations"
        plan["n"] = n or next((v for k, v in _NUMBER_WORDS.items() if re.search(rf"\b{k}\b", q)), 3)
    elif re.search(r"unusual|outlier|anomal|odd|strange|abnormal", q):
        plan["operation"] = "outliers"
        plan["measure"] = measure if any(c.lower() in q for c in types["numeric"]) or any(w in q for w in ("sales", "revenue", "profit")) else None
    elif re.search(r"correlat|relationship between|related", q):
        plan["operation"] = "correlation"
        found = [c for c in types["numeric"] if c.lower() in q]
        if len(found) >= 2:
            plan["measure"], plan["measure2"] = found[0], found[1]
        else:
            plan["measure"] = None
    elif re.search(r"trend|monthly|over time|by month|per month|growth|seasonal", q):
        plan["operation"] = "trend"
        plan["agg"] = "sum"
    elif re.search(r"compar|performance of different|breakdown|by category|each (category|region|product)", q) and plan["group_by"]:
        plan["operation"] = "compare"
    elif re.search(r"compar|different categor", q) and m.get("category"):
        plan["operation"], plan["group_by"] = "compare", m["category"]
    elif re.search(r"describe|summary|summar|statistics|overview", q):
        plan["operation"] = "describe"
        plan["measure"] = measure if any(c.lower() in q for c in types["numeric"]) else None
    elif plan["group_by"] and any(w in q for w in low_words):
        plan["operation"], plan["agg"], plan["n"] = "bottom_n", "sum", n or 1
    elif plan["group_by"] and (any(w in q for w in high_words) or "which" in q):
        plan["operation"], plan["agg"], plan["n"] = "top_n", "sum", n or 1
        if "average" in q or "mean" in q:
            plan["agg"] = "mean"
    elif re.search(r"how many|number of|count", q):
        plan["operation"] = "aggregate"
        order_col = m.get("order_id")
        cust = m.get("customer")
        if "customer" in q and cust:
            plan["measure"], plan["agg"] = cust, "nunique"
        elif "product" in q and m.get("product"):
            plan["measure"], plan["agg"] = m["product"], "nunique"
        elif order_col:
            plan["measure"], plan["agg"] = order_col, "nunique"
        else:
            plan["measure"], plan["agg"] = None, "count"
    elif re.search(r"average|mean|avg", q):
        plan["operation"], plan["agg"] = "aggregate", "mean"
    elif re.search(r"median", q):
        plan["operation"], plan["agg"] = "aggregate", "median"
    elif re.search(r"total|sum|overall", q):
        plan["operation"], plan["agg"] = "aggregate", "sum"
    elif re.search(r"\bmax|maximum|largest", q):
        plan["operation"], plan["agg"] = "aggregate", "max"
    elif re.search(r"\bmin|minimum|smallest", q):
        plan["operation"], plan["agg"] = "aggregate", "min"
    else:
        plan["operation"] = "none"
        plan["reason"] = "I couldn't map that question to a supported analysis."

    if plan["operation"] in ("top_n", "bottom_n") and not plan["measure"]:
        plan["operation"], plan["reason"] = "none", "No numeric column is available to rank by."
    return plan


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def _resolve_col(name: Any, df: pd.DataFrame, what: str) -> str | None:
    if name is None or (isinstance(name, str) and not name.strip()):
        return None
    name = str(name)
    if name in df.columns:
        return name
    lower = {c.lower(): c for c in df.columns}
    if name.lower() in lower:
        return lower[name.lower()]
    raise PlanError(f"The {what} column '{name}' does not exist. Available columns: {', '.join(map(str, df.columns))}.")


def validate_plan(plan: Any, df: pd.DataFrame) -> dict:
    """Return a cleaned plan or raise PlanError. Nothing from the plan is ever executed as code."""
    if not isinstance(plan, dict):
        raise PlanError("The analysis plan was not in the expected format.")
    types = detect_column_types(df)
    op = str(plan.get("operation") or "none").strip().lower()
    if op not in ALLOWED_OPS:
        raise PlanError(f"Operation '{op}' is not supported.")
    out: dict[str, Any] = {"operation": op, "reason": str(plan.get("reason") or "")[:300], "filters": []}
    if op == "none":
        return out

    out["measure"] = _resolve_col(plan.get("measure"), df, "measure")
    out["measure2"] = _resolve_col(plan.get("measure2"), df, "second measure")
    out["group_by"] = _resolve_col(plan.get("group_by"), df, "group-by")
    out["date_column"] = _resolve_col(plan.get("date_column"), df, "date")

    agg = plan.get("agg")
    agg = str(agg).lower() if agg else None
    if agg is not None and agg not in ALLOWED_AGGS:
        raise PlanError(f"Aggregation '{agg}' is not supported.")
    out["agg"] = agg

    try:
        n = int(plan.get("n") or 5)
    except (TypeError, ValueError):
        n = 5
    out["n"] = max(1, min(n, 50))

    for key, lo, hi in (("year", 1900, 2100), ("month", 1, 12)):
        v = plan.get(key)
        try:
            v = int(v) if v not in (None, "") else None
        except (TypeError, ValueError):
            v = None
        out[key] = v if v is not None and lo <= v <= hi else None

    flt = plan.get("filters") or []
    if not isinstance(flt, list):
        raise PlanError("Filters must be a list.")
    for f in flt[:5]:
        if not isinstance(f, dict):
            continue
        col = _resolve_col(f.get("column"), df, "filter")
        fop = str(f.get("op") or "==")
        if col is None or fop not in ALLOWED_FILTER_OPS:
            raise PlanError(f"Filter operator '{fop}' is not supported.")
        out["filters"].append({"column": col, "op": fop, "value": f.get("value")})

    if out["group_by"] and out["group_by"] == out["measure"] and op == "aggregate":
        out["group_by"] = None  # "how many customers" is not "customers grouped by customers"
    m, g, d = out["measure"], out["group_by"], out["date_column"]
    numeric_needed = out["agg"] not in ("count", "nunique")
    if m and numeric_needed and out["operation"] != "describe" and m not in types["numeric"] and op in ("aggregate", "top_n", "bottom_n", "trend", "compare"):
        raise PlanError(f"'{m}' is not a numeric column, so it can't be summed or averaged. Numeric columns: {', '.join(types['numeric']) or 'none'}.")
    if op in ("top_n", "bottom_n", "compare") and not g:
        raise PlanError("I need a category column to group by (for example Product or Region).")
    if op in ("top_n", "bottom_n", "trend") and not m:
        raise PlanError("No numeric measure was identified for this question.")
    if op == "trend":
        if not d:
            raise PlanError("No date column was found, so I can't show a trend over time.")
        if d not in types["date"]:
            raise PlanError(f"'{d}' does not look like a date column.")
    if op == "aggregate" and not m and out["agg"] != "count":
        raise PlanError("I couldn't determine which column to calculate on.")
    if op == "correlation":
        for c in (out["measure"], out["measure2"]):
            if c and c not in types["numeric"]:
                raise PlanError(f"'{c}' is not numeric; correlations need numeric columns.")
    if (out["year"] or out["month"]) and not (d or detect_semantic_columns(df).get("date")):
        raise PlanError("A year/month filter needs a date column, and none was found.")
    if (out["year"] or out["month"]) and not d:
        out["date_column"] = detect_semantic_columns(df).get("date")
    return out


# --------------------------------------------------------------------------- #
# Execution (predefined functions only)
# --------------------------------------------------------------------------- #

def apply_plan_filters(df: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, list[str]]:
    types = detect_column_types(df)
    out = df
    desc: list[str] = []
    dc = plan.get("date_column")
    if (plan.get("year") or plan.get("month")) and dc:
        d = parse_date_column(out[dc])
        mask = pd.Series(True, index=out.index)
        if plan.get("year"):
            mask &= d.dt.year == plan["year"]
            desc.append(f"year = {plan['year']}")
        if plan.get("month"):
            mask &= d.dt.month == plan["month"]
            desc.append(f"month = {plan['month']}")
        out = out[mask]
    for f in plan.get("filters", []):
        c, op, v = f["column"], f["op"], f["value"]
        s = out[c]
        if c in types["numeric"]:
            try:
                vv = [float(x) for x in v] if op == "in" and isinstance(v, list) else float(v)
            except (TypeError, ValueError):
                raise PlanError(f"Filter value '{v}' is not a number for column '{c}'.")
            ops = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, ">": lambda a, b: a > b,
                   ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}
            if op == "in":
                out = out[s.isin(vv)]
            elif op in ops:
                out = out[ops[op](s, vv)]
            else:
                raise PlanError(f"Operator '{op}' can't be used on numeric column '{c}'.")
        else:
            vals = [str(x).lower() for x in (v if isinstance(v, list) else [v])]
            sl = s.astype(str).str.lower()
            if op in ("==", "in"):
                out = out[sl.isin(vals)]
            elif op == "!=":
                out = out[~sl.isin(vals)]
            elif op == "contains":
                out = out[sl.str.contains(re.escape(vals[0]), na=False)]
            else:
                raise PlanError(f"Operator '{op}' can't be used on text column '{c}'.")
            known = set(s.dropna().astype(str).str.lower().unique())
            if op in ("==", "in") and not (set(vals) & known):
                raise PlanError(f"No value matching {v!r} exists in column '{c}'. Examples: {', '.join(map(str, s.dropna().unique()[:8]))}.")
        desc.append(f"{c} {op} {v}")
    return out, desc


def _agg(s: pd.Series, agg: str) -> float:
    return float({"sum": s.sum, "mean": s.mean, "median": s.median, "min": s.min, "max": s.max,
                  "count": s.count, "nunique": s.nunique}[agg]())


def execute_plan(df: pd.DataFrame, plan: dict) -> AnalysisResult:
    op = plan["operation"]
    types = detect_column_types(df)
    if op == "none":
        raise PlanError(plan.get("reason") or "That question can't be answered from this dataset.")

    data, fdesc = apply_plan_filters(df, plan)
    scope = f" (filtered: {'; '.join(fdesc)})" if fdesc else ""
    if data.empty:
        raise PlanError("No rows match the requested filters, so there is nothing to calculate.")

    m, g, d = plan.get("measure"), plan.get("group_by"), plan.get("date_column")
    agg = plan.get("agg") or "sum"
    n = plan.get("n", 5)

    if op == "aggregate":
        if g:
            if not m and agg != "count":
                raise PlanError("No measure to aggregate.")
            col = m or g
            t = data.groupby(g)[col].agg(agg).reset_index()
            t.columns = [g, f"{agg}_{col}"]
            t = t.sort_values(t.columns[1], ascending=False).reset_index(drop=True)
            res = AnalysisResult(op, f"{agg.title()} of {col} by {g}{scope}", table=t,
                                 chart={"kind": "bar", "x": g, "y": t.columns[1]})
            res.facts = [f"{agg} of {col} grouped by {g}: " + "; ".join(f"{r[0]}={fmt_num(r[1])}" for r in t.head(15).itertuples(index=False))]
            return res
        col = m if m else data.columns[0]
        val = float(len(data)) if (agg == "count" and not m) else _agg(data[col], agg)
        label = "rows" if (agg == "count" and not m) else col
        res = AnalysisResult(op, f"{agg.title()} of {label}{scope}", scalar=val)
        res.facts = [f"{agg} of {label}{scope} = {val:,.2f}", f"Rows used: {len(data):,}"]
        if m and agg in ("sum", "mean", "median") and m in types["numeric"] and data[m].isna().any():
            res.note = f"{int(data[m].isna().sum())} missing values in '{m}' were ignored."
        return res

    if op in ("top_n", "bottom_n"):
        use_agg = agg if agg in ("sum", "mean", "median", "min", "max", "count") else "sum"
        gtab = group_aggregate(data, g, m, use_agg)
        vcol = gtab.columns[1]
        t = (gtab.head(n) if op == "top_n" else gtab.tail(n).sort_values(vcol)).reset_index(drop=True)
        word = "Top" if op == "top_n" else "Lowest"
        res = AnalysisResult(op, f"{word} {len(t)} {g} by {use_agg} of {m}{scope}", table=t,
                             chart={"kind": "bar", "x": g, "y": vcol})
        total = gtab[vcol].sum()
        shares = [f"{r[0]}={fmt_num(r[1])}" + (f" ({100 * r[1] / total:.1f}% of total)" if total and use_agg == "sum" and total > 0 else "") for r in t.itertuples(index=False)]
        res.facts = [f"{word} {len(t)} {g} by {use_agg} of {m}: " + "; ".join(shares),
                     f"Groups compared: {len(gtab)}"]
        return res

    if op == "trend":
        use_agg = agg if agg in ("sum", "mean", "median", "min", "max", "count") else "sum"
        t = monthly_series(data, d, m, use_agg)
        if len(t) < 2:
            raise PlanError("Need at least two months of dated data to show a trend.")
        res = AnalysisResult(op, f"Monthly {use_agg} of {m}{scope}", table=t, chart={"kind": "line", "x": "period", "y": m})
        v = t[m]
        first, last = v.iloc[0], v.iloc[-1]
        best, worst = t.loc[v.idxmax()], t.loc[v.idxmin()]
        facts = [
            f"{len(t)} months from {t['period'].iloc[0]:%b %Y} to {t['period'].iloc[-1]:%b %Y}",
            f"Average per month = {fmt_num(v.mean())}",
            f"Best month = {best['period']:%b %Y} ({fmt_num(best[m])}); weakest month = {worst['period']:%b %Y} ({fmt_num(worst[m])})",
        ]
        if len(t) >= 6:
            recent, prev = v.tail(3).sum(), v.iloc[-6:-3].sum()
            if prev:
                facts.append(f"Last 3 months vs previous 3 months: {100 * (recent - prev) / abs(prev):+.1f}%")
        if first:
            facts.append(f"First month → last month change: {100 * (last - first) / abs(first):+.1f}%")
        res.facts = facts
        if len(t) and (t["period"].iloc[-1].to_period("M") == parse_date_column(data[d]).max().to_period("M")):
            res.note = "The most recent month may be incomplete."
        return res

    if op == "compare":
        grp = data.groupby(g)
        if m and m in types["numeric"]:
            t = grp[m].agg(["sum", "mean", "count"]).reset_index()
            t.columns = [g, f"Total {m}", f"Average {m}", "Records"]
            tot = t[f"Total {m}"].sum()
            if tot:
                t["Share %"] = (100 * t[f"Total {m}"] / tot).round(1)
            t = t.sort_values(f"Total {m}", ascending=False).reset_index(drop=True)
            ycol = f"Total {m}"
        else:
            t = grp.size().reset_index(name="Records").sort_values("Records", ascending=False).reset_index(drop=True)
            ycol = "Records"
        res = AnalysisResult(op, f"Comparison of {g}{(' by ' + m) if m else ''}{scope}", table=t, chart={"kind": "bar", "x": g, "y": ycol})
        res.facts = ["Comparison table: " + " | ".join(
            ", ".join(f"{c}={fmt_num(v) if isinstance(v, (int, float, np.number)) else v}" for c, v in zip(t.columns, row))
            for row in t.head(MAX_TABLE_ROWS_TO_AI).itertuples(index=False))]
        return res

    if op == "correlation":
        m2 = plan.get("measure2")
        if m and m2:
            pair = data[[m, m2]].dropna()
            if len(pair) < 3 or pair[m].nunique() < 2 or pair[m2].nunique() < 2:
                raise PlanError("Not enough varying data to compute a correlation.")
            r = float(pair[m].corr(pair[m2]))
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            res = AnalysisResult(op, f"Correlation between {m} and {m2}{scope}", scalar=r)
            res.facts = [f"Pearson r between {m} and {m2} = {r:.3f} ({strength} {'positive' if r > 0 else 'negative'}), n={len(pair):,}"]
            res.note = "Correlation does not imply causation."
            return res
        corr = correlation_matrix(data)
        if corr.empty:
            raise PlanError("Need at least two numeric columns with variation to compute correlations.")
        pairs = strong_correlations(corr, 0.0)[:10]
        t = pd.DataFrame(pairs, columns=["Column A", "Column B", "Correlation"]).round(3)
        res = AnalysisResult(op, f"Strongest correlations{scope}", table=t)
        res.facts = ["Strongest numeric correlations: " + "; ".join(f"{a}~{b} r={v:.2f}" for a, b, v in pairs[:8])]
        res.note = "Correlation does not imply causation."
        return res

    if op == "outliers":
        cols = [m] if m else types["numeric"]
        oc = outlier_counts_iqr(data, cols)
        if not oc:
            res = AnalysisResult(op, f"Outlier check{scope}", facts=["No IQR outliers were found in the checked columns."])
            return res
        rows = []
        for c in oc:
            s = data[c].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            rows.append({"Column": c, "Outliers": oc[c], "Share %": round(100 * oc[c] / len(s), 2),
                         "Lower fence": q1 - 1.5 * iqr, "Upper fence": q3 + 1.5 * iqr, "Max": s.max(), "Min": s.min()})
        t = pd.DataFrame(rows)
        first = t.sort_values("Outliers", ascending=False).iloc[0]["Column"]
        s = data[first]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        ex = data[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)].copy()
        ex = ex.reindex(s[ex.index].abs().sort_values(ascending=False).index).head(10)
        ex = ex[[c for c in ex.columns if not looks_sensitive(c)]]
        res = AnalysisResult(op, f"Unusual values (IQR rule){scope}", table=t, extra=ex)
        res.facts = ["Outliers found (IQR 1.5× rule): " + "; ".join(
            f"{r['Column']}: {int(r['Outliers'])} values ({r['Share %']}%), fences {fmt_num(r['Lower fence'])} to {fmt_num(r['Upper fence'])}" for r in rows)]
        res.note = "Outliers can be genuine (e.g. big orders) or data errors - verify before removing."
        return res

    if op == "describe":
        desc = descriptive_stats(data[[m]] if m else data)
        if desc.empty:
            raise PlanError("No numeric columns to describe.")
        res = AnalysisResult(op, f"Descriptive statistics{scope}", table=desc.reset_index().round(3))
        res.facts = ["Descriptive stats: " + " | ".join(
            f"{i}: mean={fmt_num(r['Mean'])}, median={fmt_num(r['Median'])}, std={fmt_num(r['Std Dev'])}, min={fmt_num(r['Min'])}, max={fmt_num(r['Max'])}"
            for i, r in desc.head(12).iterrows())]
        return res

    if op == "recommendations":
        from modules.business_insights import build_insights

        recs = build_insights(data)["recommendations"][: max(1, min(int(n or 3), 8))]
        if not recs:
            raise PlanError("There isn't enough structured data to produce evidence-based recommendations.")
        res = AnalysisResult(op, f"Evidence-based recommendations{scope}")
        res.facts = [f"[{i + 1}] Observation: {r['observation']} Evidence: {r['evidence']} Impact: {r['impact']} Action: {r['action']}" for i, r in enumerate(recs)]
        return res

    raise PlanError("Unsupported operation.")


def facts_to_text(res: AnalysisResult) -> str:
    parts = [f"Analysis: {res.title}"]
    if res.scalar is not None:
        parts.append(f"Result value: {res.scalar:,.4f}")
    parts += res.facts
    if res.table is not None and res.op not in ("recommendations",) and res.table.shape[0] <= MAX_TABLE_ROWS_TO_AI:
        parts.append("Table:\n" + res.table.head(MAX_TABLE_ROWS_TO_AI).to_csv(index=False))
    if res.note:
        parts.append("Caveat: " + res.note)
    return "\n".join(parts)[:6000]


def result_chart(res: AnalysisResult):
    if res.table is None or not res.chart:
        return None
    c = res.chart
    t = res.table
    if c["kind"] == "bar":
        fig = px.bar(t.head(25), x=c["x"], y=c["y"], text_auto=".3s")
    else:
        fig = px.line(t, x=c["x"], y=c["y"], markers=True)
    return plotly_layout(fig, res.title, height=360)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

EXPLAIN_PROMPT = """You are a careful business data analyst. Write a short, plain-English answer (max 110 words) to the user's question
using ONLY the verified numbers below. Do not invent numbers, do not use outside knowledge about the company, and do not
claim causes you cannot see in the data - label any speculation as a hypothesis. If the verified results don't fully answer
the question, say what is missing. No code, no markdown tables.

QUESTION: {q}

VERIFIED RESULTS (calculated with pandas from the user's data):
{facts}"""


def template_explanation(res: AnalysisResult) -> str:
    if res.scalar is not None:
        return f"{res.title}: **{res.scalar:,.2f}**."
    if res.facts:
        return res.facts[0]
    return res.title


def answer_question(question: str, df: pd.DataFrame, history: list[dict]) -> dict:
    """Run the full pipeline. Always returns a dict; never raises to the UI."""
    key = get_api_key(st.session_state.get("api_key"))
    out: dict[str, Any] = {"mode": "ai" if key else "rules", "warnings": []}
    cache = st.session_state.setdefault("_ai_cache", {})
    schema = build_schema_context(df)

    raw_plan = None
    if key:
        ck = hashlib.sha256((question + json.dumps(schema, default=str)).encode()).hexdigest()
        if ck in cache:
            raw_plan = cache[ck]
        else:
            try:
                txt = call_gemini(_plan_prompt(question, schema, history), key, json_mode=True)
                raw_plan = json.loads(re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip())
                cache[ck] = raw_plan
            except json.JSONDecodeError:
                out["warnings"].append("The AI returned an unreadable plan, so built-in rules were used instead.")
            except RuntimeError as e:
                out["warnings"].append(f"{e} Built-in rules were used instead.")
    if raw_plan is None:
        out["mode"] = "rules"
        raw_plan = rule_based_plan(question, df)

    try:
        try:
            plan = validate_plan(raw_plan, df)
        except PlanError as first_err:
            if out["mode"] == "ai":  # retry once with the deterministic planner
                out["warnings"].append(f"AI plan was rejected ({first_err}); built-in rules were used instead.")
                out["mode"] = "rules"
                plan = validate_plan(rule_based_plan(question, df), df)
            else:
                raise
        out["plan"] = plan
        res = execute_plan(df, plan)
    except PlanError as e:
        out["error"] = str(e)
        return out
    except Exception as e:  # defensive: unexpected pandas error
        safe_log_error("execute_plan", e)
        out["error"] = "Something went wrong while calculating that. Try rephrasing the question."
        return out

    out["result"] = res
    out["interpretation"] = None
    if key:
        try:
            out["interpretation"] = call_gemini(EXPLAIN_PROMPT.format(q=question.strip()[:600], facts=facts_to_text(res)), key, temperature=0.3)
        except RuntimeError as e:
            out["warnings"].append(f"AI explanation unavailable: {e}")
    if out["interpretation"] is None:
        out["fallback_text"] = template_explanation(res)
    return out


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def _render_result(entry: dict, key_prefix: str) -> None:
    if entry.get("error"):
        st.warning(entry["error"])
        return
    res: AnalysisResult = entry["result"]
    for w in entry.get("warnings", []):
        st.caption("⚠️ " + w)
    st.markdown('<span class="pill fact">✔ Calculated from your data</span>', unsafe_allow_html=True)
    if res.scalar is not None:
        st.metric(res.title, f"{res.scalar:,.2f}")
    else:
        st.markdown(f"**{res.title}**")
    if res.op == "recommendations":
        for f in res.facts:
            st.markdown(f"<div class='rec'>{html.escape(f)}</div>", unsafe_allow_html=True)
    else:
        if res.table is not None:
            st.dataframe(res.table, width="stretch", hide_index=True)
        fig = result_chart(res)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_chart")
        if res.extra is not None and not res.extra.empty:
            with st.expander("Most extreme rows"):
                st.dataframe(res.extra, width="stretch", hide_index=True)
    if res.note:
        st.caption("ℹ️ " + res.note)
    if entry.get("interpretation"):
        st.markdown('<span class="pill ai">✨ AI interpretation</span>', unsafe_allow_html=True)
        st.write(entry["interpretation"])
    elif entry.get("fallback_text") and res.op != "recommendations":
        st.markdown('<span class="pill warn">Rule-based answer (AI explanation not used)</span>', unsafe_allow_html=True)
        st.write(entry["fallback_text"])
    with st.expander("How this was calculated"):
        st.json(entry.get("plan", {}))
        st.caption("Validated plan executed with predefined pandas functions. No AI-generated code is ever run.")


def render() -> None:
    st.subheader("🤖 DataMind AI Assistant")
    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return

    if ai_available():
        st.success("Gemini is connected. Questions are planned by AI; calculations always run locally with pandas.", icon="✨")
    else:
        st.info(
            "No Gemini API key found. The assistant still works using built-in rules for common questions. "
            "Add a key in the sidebar (or secrets) for full natural-language understanding and AI explanations.",
            icon="ℹ️",
        )
    st.caption("🔒 Only your column names, a few category labels and aggregated results are shared with the AI - never the full dataset. Columns that look sensitive are hidden.")

    hist: list[dict] = st.session_state.setdefault("chat_history", [])
    top = st.columns([4, 1])
    with top[0].expander("💡 Example questions"):
        for e in EXAMPLES:
            if st.button(e, key=f"ex_{e}"):
                st.session_state["_pending_q"] = e
                st.rerun()
    if top[1].button("🗑️ Clear chat", width="stretch"):
        st.session_state["chat_history"] = []
        st.rerun()

    for i, h in enumerate(hist):
        if h["role"] == "user":
            with st.chat_message("user"):
                st.write(h["content"])
        else:
            with st.chat_message("assistant"):
                _render_result(h, f"h{i}")

    q = st.chat_input("Ask a question about your data…")
    q = q or st.session_state.pop("_pending_q", None)
    if q:
        q = q.strip()[:600]
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            with st.spinner("Analysing…"):
                entry = answer_question(q, df, hist)
            _render_result(entry, f"new{len(hist)}")
        hist.append({"role": "user", "content": q, "plan": entry.get("plan")})
        entry["role"] = "assistant"
        hist.append(entry)
        del hist[:-40]
        log_recent(f"Asked: {q[:60]}")
