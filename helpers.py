"""Shared helpers: type detection, semantic column mapping, health score, UI theme."""
from __future__ import annotations

import html
import re
from datetime import datetime

import numpy as np
import pandas as pd

TAGLINE = "Turn Your Data Into Intelligent Decisions."
APP_NAME = "DataMind AI"

# --------------------------------------------------------------------------- #
# Column type detection
# --------------------------------------------------------------------------- #

def is_text(s: pd.Series) -> bool:
    """True for object/string columns (works for pandas 2.x object and pandas 3 `str` dtypes)."""
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _looks_like_date_series(s: pd.Series) -> bool:
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        sample = s.dropna().astype(str).head(200)
        if sample.empty:
            return False
        # Avoid treating plain numbers as dates
        if sample.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.8:
            return False
        if not sample.str.contains(r"[-/.:]|[A-Za-z]{3}", regex=True).mean() > 0.8:
            return False
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return parsed.notna().mean() >= 0.85
    return False


def detect_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Classify columns as numeric, date or categorical."""
    numeric, date, categorical = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            categorical.append(c)
        elif pd.api.types.is_datetime64_any_dtype(s):
            date.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            numeric.append(c)
        elif _looks_like_date_series(s):
            date.append(c)
        else:
            categorical.append(c)
    return {"numeric": numeric, "date": date, "categorical": categorical}


def parse_date_column(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce", format="mixed")


# --------------------------------------------------------------------------- #
# Semantic column detection (sales / profit / product ...)
# --------------------------------------------------------------------------- #

_PATTERNS = {
    "revenue": [r"^sales?$", r"revenue", r"^sales?[_ ]?amount", r"total[_ ]?sales?", r"^amount$", r"turnover"],
    "profit": [r"profit", r"margin[_ ]?amount", r"net[_ ]?income"],
    "cost": [r"^cost", r"cogs", r"expense"],
    "quantity": [r"^qty$", r"quantity", r"units?[_ ]?sold", r"^units?$"],
    "order_id": [r"order[_ ]?(id|no|number|num)", r"invoice", r"transaction[_ ]?id"],
    "product": [r"^product", r"item[_ ]?name", r"^item$", r"^sku", r"product[_ ]?name"],
    "category": [r"categor", r"segment", r"department", r"^type$"],
    "region": [r"region", r"^state$", r"^country$", r"^city$", r"territory", r"zone"],
    "customer": [r"customer[_ ]?(id|name|no)", r"client", r"^customer$"],
    "date": [r"date", r"^time$", r"timestamp", r"^month$", r"^day$"],
}


def detect_semantic_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Best-effort mapping of business roles to actual column names (None if absent)."""
    types = detect_column_types(df)
    mapping: dict[str, str | None] = {k: None for k in _PATTERNS}
    for role, pats in _PATTERNS.items():
        for pat in pats:
            for c in df.columns:
                if re.search(pat, str(c).strip(), re.I):
                    if role in ("revenue", "profit", "cost", "quantity") and c not in types["numeric"]:
                        continue
                    if role == "date" and c not in types["date"]:
                        continue
                    if c in mapping.values():
                        continue
                    mapping[role] = c
                    break
            if mapping[role]:
                break
    if mapping["date"] is None and types["date"]:
        mapping["date"] = types["date"][0]
    return mapping


# --------------------------------------------------------------------------- #
# Data quality / health score
# --------------------------------------------------------------------------- #

def outlier_counts_iqr(df: pd.DataFrame, numeric_cols: list[str], k: float = 1.5) -> dict[str, int]:
    out = {}
    for c in numeric_cols:
        s = df[c].dropna()
        if len(s) < 8:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        n = int(((s < q1 - k * iqr) | (s > q3 + k * iqr)).sum())
        if n:
            out[c] = n
    return out


def health_score(df: pd.DataFrame) -> dict:
    """Transparent 0-100 score.

    Completeness (50 pts): share of non-missing cells.
    Uniqueness  (30 pts): share of non-duplicate rows.
    Validity    (20 pts): share of numeric cells that are not IQR outliers.
    """
    if df.empty:
        return {"score": 0, "completeness": 0, "uniqueness": 0, "validity": 0, "details": {}}
    total_cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    completeness = 1 - missing / total_cells
    dups = int(df.duplicated().sum())
    uniqueness = 1 - dups / len(df)
    num = detect_column_types(df)["numeric"]
    oc = outlier_counts_iqr(df, num)
    num_cells = sum(int(df[c].notna().sum()) for c in num) or 1
    validity = 1 - sum(oc.values()) / num_cells
    score = round(50 * completeness + 30 * uniqueness + 20 * validity, 1)
    return {
        "score": score,
        "completeness": round(completeness * 100, 1),
        "uniqueness": round(uniqueness * 100, 1),
        "validity": round(validity * 100, 1),
        "details": {"missing_cells": missing, "duplicate_rows": dups, "outlier_values": sum(oc.values())},
    }


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #

def fmt_num(x, decimals: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "N/A"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    a = abs(x)
    if a >= 1e9:
        return f"{x / 1e9:.{decimals}f}B"
    if a >= 1e6:
        return f"{x / 1e6:.{decimals}f}M"
    if a >= 1e4:
        return f"{x / 1e3:.1f}K"
    if x == int(x):
        return f"{int(x):,}"
    return f"{x:,.{decimals}f}"


def memory_mb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum()) / 1024 / 1024


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_recent(message: str, keep: int = 50) -> None:
    """Append to the session's recent-activity list, skipping immediate repeats."""
    import streamlit as st

    recent = st.session_state.setdefault("recent", [])
    if recent and recent[-1][1] == message:
        return
    recent.append((now_str(), message))
    del recent[:-keep]


# --------------------------------------------------------------------------- #
# Theme / CSS
# --------------------------------------------------------------------------- #

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #1c2250 0%, #0b1020 55%) fixed; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0e1430 0%, #111a3d 100%); border-right: 1px solid #232c55; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }

.dm-header { display:flex; align-items:center; gap:16px; padding:20px 26px; border-radius:18px;
  background: linear-gradient(120deg, #1b2358 0%, #3b2f8f 55%, #5b3fd0 100%);
  box-shadow: 0 10px 30px rgba(60,50,170,.35); margin-bottom: 22px; }
.dm-header img { width:56px; height:56px; border-radius:14px; }
.dm-header h1 { margin:0; font-size:1.7rem; font-weight:800; color:#fff; letter-spacing:-.02em; }
.dm-header p { margin:2px 0 0; color:#c9cffb; font-size:.95rem; }

.kpi { background: linear-gradient(145deg, #151d42, #1a2350); border:1px solid #2a3470; border-radius:16px;
  padding:16px 18px; transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease; height:100%; }
.kpi:hover { transform: translateY(-3px); box-shadow: 0 10px 24px rgba(91,63,208,.28); border-color:#6d5ce8; }
.kpi .ico { font-size:1.4rem; }
.kpi .lbl { color:#9aa5d6; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; margin-top:6px; }
.kpi .val { color:#fff; font-size:1.65rem; font-weight:700; margin-top:2px; line-height:1.15; }
.kpi .sub { color:#7f8ac0; font-size:.76rem; margin-top:4px; }

.card { background:#131a38; border:1px solid #263066; border-radius:14px; padding:16px 18px; margin-bottom:12px; }
.card h4 { margin:0 0 6px; color:#e8ecf8; }
.pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600; margin-right:6px; }
.pill.fact { background:#12351f; color:#6ee7a0; border:1px solid #1f5a35; }
.pill.ai { background:#2a2060; color:#b9a8ff; border:1px solid #4a3a9a; }
.pill.warn { background:#3a2a10; color:#fbbf24; border:1px solid #6b4a14; }
.rec { border-left:4px solid #7c6cf0; background:#141b3f; border-radius:10px; padding:12px 16px; margin-bottom:12px; }
.rec b { color:#c9cffb; }

div[data-testid="stSidebar"] .stRadio label { padding:6px 10px; border-radius:10px; transition: background .15s; }
div[data-testid="stSidebar"] .stRadio label:hover { background:#1c2656; }
.stButton>button, .stDownloadButton>button { border-radius:10px; font-weight:600; transition: transform .12s ease; }
.stButton>button:hover, .stDownloadButton>button:hover { transform: translateY(-1px); }
@media (max-width: 768px) {
  .dm-header { padding:14px 16px; } .dm-header h1 { font-size:1.2rem; } .kpi .val { font-size:1.3rem; }
}
</style>
"""


def kpi_card(icon: str, label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi"><div class="ico">{html.escape(icon)}</div>'
        f'<div class="lbl">{html.escape(label)}</div><div class="val">{html.escape(str(value))}</div>'
        f'<div class="sub">{html.escape(sub)}</div></div>'
    )


def plotly_layout(fig, title: str | None = None, height: int = 420):
    fig.update_layout(
        template="plotly_dark",
        title=title if title is not None else (fig.layout.title.text or None),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,26,56,0.6)",
        font=dict(family="Inter, sans-serif", color="#e8ecf8"),
        height=height,
        margin=dict(l=20, r=20, t=60 if title else 30, b=20),
        colorway=["#7c6cf0", "#38bdf8", "#34d399", "#fbbf24", "#f472b6", "#fb923c", "#a78bfa", "#22d3ee"],
    )
    return fig
