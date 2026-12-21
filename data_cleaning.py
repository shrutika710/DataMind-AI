"""Module 3 - Intelligent data cleaning. Original data is never modified."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.helpers import (
    detect_column_types,
    health_score,
    is_text,
    now_str,
    outlier_counts_iqr,
    parse_date_column,
)

# --------------------------------------------------------------------------- #
# Pure functions
# --------------------------------------------------------------------------- #

def quality_report(df: pd.DataFrame) -> dict:
    types = detect_column_types(df)
    miss = df.isna().sum()
    miss = miss[miss > 0]
    missing_df = pd.DataFrame(
        {"Missing": miss, "Missing %": (100 * miss / len(df)).round(2), "Type": [str(df[c].dtype) for c in miss.index]}
    )
    dup_rows = int(df.duplicated().sum())
    outliers = outlier_counts_iqr(df, types["numeric"])

    invalid: list[str] = []
    for c in types["numeric"]:
        lc = c.lower()
        if any(w in lc for w in ("qty", "quantity", "price", "sales", "revenue", "cost", "units", "amount", "age")):
            neg = int((df[c] < 0).sum())
            if neg:
                invalid.append(f"`{c}` has {neg} negative value(s), which is unusual for this kind of column.")
    # numbers stored as text
    type_issues: list[str] = []
    for c in types["categorical"]:
        s = df[c].dropna().astype(str).str.replace(",", "", regex=False).str.strip()
        if len(s) and pd.to_numeric(s, errors="coerce").notna().mean() > 0.9:
            type_issues.append(f"`{c}` looks numeric but is stored as text.")
    for c in types["categorical"]:
        s = df[c]
        if is_text(s) and len(s.dropna()):
            parsed = pd.to_datetime(s.dropna().astype(str).head(200), errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9 and c not in types["date"]:
                type_issues.append(f"`{c}` looks like dates but is stored as text.")
    for c in types["date"]:
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            type_issues.append(f"`{c}` contains dates stored as text; converting to datetime is recommended.")
    ws = []
    for c in types["categorical"]:
        s = df[c].dropna()
        if is_text(s) and len(s) and (s.astype(str) != s.astype(str).str.strip()).any():
            ws.append(c)
    if ws:
        invalid.append("Leading/trailing whitespace found in: " + ", ".join(f"`{c}`" for c in ws))
    return {
        "missing": missing_df,
        "duplicates": dup_rows,
        "outliers": outliers,
        "invalid": invalid,
        "type_issues": type_issues,
        "health": health_score(df),
    }


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    n = int(df.duplicated().sum())
    return df.drop_duplicates().reset_index(drop=True), n


def fill_numeric(df: pd.DataFrame, col: str, method: str, custom: float | None = None) -> tuple[pd.DataFrame, int]:
    if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
        raise ValueError(f"'{col}' is not a numeric column.")
    n = int(df[col].isna().sum())
    out = df.copy()
    if method == "mean":
        val = out[col].mean()
    elif method == "median":
        val = out[col].median()
    elif method == "mode":
        m = out[col].mode()
        val = m.iloc[0] if not m.empty else np.nan
    elif method == "zero":
        val = 0
    elif method == "custom":
        if custom is None:
            raise ValueError("Enter a custom value.")
        val = custom
    elif method == "drop":
        out = out.dropna(subset=[col]).reset_index(drop=True)
        return out, n
    else:
        raise ValueError("Unknown fill method.")
    if pd.isna(val):
        raise ValueError(f"Cannot compute a fill value for '{col}' (all values missing).")
    out[col] = out[col].fillna(val)
    return out, n


def fill_categorical(df: pd.DataFrame, col: str, method: str, custom: str | None = None) -> tuple[pd.DataFrame, int]:
    if col not in df.columns:
        raise ValueError("Unknown column.")
    n = int(df[col].isna().sum())
    out = df.copy()
    if method == "mode":
        m = out[col].mode()
        if m.empty:
            raise ValueError("No mode available.")
        val = m.iloc[0]
    elif method == "unknown":
        val = "Unknown"
    elif method == "custom":
        if not custom:
            raise ValueError("Enter a custom value.")
        val = custom
    elif method == "drop":
        return out.dropna(subset=[col]).reset_index(drop=True), n
    else:
        raise ValueError("Unknown fill method.")
    out[col] = out[col].fillna(val)
    return out, n


def convert_dtype(df: pd.DataFrame, col: str, target: str) -> tuple[pd.DataFrame, int]:
    """Convert a column; returns the number of values that failed to convert (set to NaN)."""
    if col not in df.columns:
        raise ValueError("Unknown column.")
    out = df.copy()
    before_na = int(out[col].isna().sum())
    if target == "numeric":
        s = out[col].astype(str).str.replace(r"[,\s$€£₹%]", "", regex=True)
        out[col] = pd.to_numeric(s.where(out[col].notna()), errors="coerce")
    elif target == "datetime":
        out[col] = parse_date_column(out[col])
    elif target == "text":
        out[col] = out[col].astype("string").astype(object).where(out[col].notna(), np.nan)
    elif target == "category":
        out[col] = out[col].astype("category")
    else:
        raise ValueError("Unknown target type.")
    return out, int(out[col].isna().sum()) - before_na


def strip_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    changed = 0
    for c in out.columns:
        if is_text(out[c]):
            s = out[c]
            mask = s.notna()
            stripped = s[mask].astype(str).str.strip()
            changed += int((stripped != s[mask].astype(str)).sum())
            out.loc[mask, c] = stripped
    return out, changed


def cap_outliers(df: pd.DataFrame, col: str, k: float = 1.5) -> tuple[pd.DataFrame, int]:
    if not pd.api.types.is_numeric_dtype(df[col]):
        raise ValueError("Column must be numeric.")
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    n = int(((df[col] < lo) | (df[col] > hi)).sum())
    out = df.copy()
    out[col] = out[col].clip(lo, hi)
    return out, n


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def _apply(new_df: pd.DataFrame, message: str) -> None:
    st.session_state["df"] = new_df
    st.session_state.setdefault("cleaning_log", []).append(f"{now_str()} – {message}")
    st.session_state.setdefault("recent", []).append((now_str(), message))


def render() -> None:
    st.subheader("🧹 Intelligent Data Cleaning")
    df = st.session_state.get("df")
    orig = st.session_state.get("df_original")
    if df is None or orig is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return

    top = st.columns([3, 1])
    top[0].caption(
        "Your original upload is always preserved. Every action below is previewed first and can be undone with **Reset**."
    )
    if top[1].button("↩️ Reset all cleaning", width="stretch"):
        st.session_state["df"] = orig.copy()
        st.session_state["cleaning_log"] = []
        st.session_state.setdefault("recent", []).append((now_str(), "Reset cleaning changes"))
        st.rerun()

    rep = quality_report(df)
    h = rep["health"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Health score", f"{h['score']}/100")
    c2.metric("Missing cells", f"{h['details']['missing_cells']:,}")
    c3.metric("Duplicate rows", f"{rep['duplicates']:,}")
    c4.metric("Outlier values (IQR)", f"{h['details']['outlier_values']:,}")
    st.caption(
        f"Score = 50 × completeness ({h['completeness']}%) + 30 × uniqueness ({h['uniqueness']}%) "
        f"+ 20 × validity ({h['validity']}%)."
    )

    with st.expander("📋 Data quality report", expanded=True):
        if rep["missing"].empty:
            st.success("No missing values.")
        else:
            st.markdown("**Missing values**")
            st.dataframe(rep["missing"], width="stretch")
        if rep["outliers"]:
            st.markdown("**Outliers (IQR rule, 1.5×)** – flagged, not removed automatically")
            st.dataframe(pd.DataFrame({"Outliers": rep["outliers"]}), width="stretch")
        for msg in rep["invalid"] + rep["type_issues"]:
            st.warning(msg)
        if not (rep["invalid"] or rep["type_issues"]) and rep["missing"].empty and not rep["duplicates"]:
            st.success("No issues detected.")

    types = detect_column_types(df)
    tabs = st.tabs(["Duplicates", "Missing numeric", "Missing categorical", "Data types", "Whitespace", "Outliers"])

    with tabs[0]:
        if rep["duplicates"] == 0:
            st.success("No duplicate rows.")
        else:
            st.write(f"**{rep['duplicates']}** exact duplicate rows would be removed (first occurrence kept).")
            st.dataframe(df[df.duplicated(keep="first")].head(10), width="stretch")
            if st.button("Remove duplicates", key="cl_dup"):
                new, n = remove_duplicates(df)
                _apply(new, f"Removed {n} duplicate rows")
                st.rerun()

    with tabs[1]:
        cols = [c for c in types["numeric"] if df[c].isna().any()]
        if not cols:
            st.success("No missing numeric values.")
        else:
            col = st.selectbox("Column", cols, key="cl_nc")
            method = st.selectbox("Method", ["median", "mean", "mode", "zero", "custom", "drop"], key="cl_nm",
                                  help="Median is robust to outliers; mean suits symmetric data; 'drop' removes the rows.")
            custom = st.number_input("Custom value", value=0.0, key="cl_ncv") if method == "custom" else None
            try:
                prev, n = fill_numeric(df, col, method, custom)
                st.info(f"Preview: {n} missing value(s) in `{col}` will be handled ({method}). Rows after: {len(prev):,}.")
                if st.button("Apply", key="cl_napply"):
                    _apply(prev, f"Filled {n} missing in '{col}' using {method}")
                    st.rerun()
            except ValueError as e:
                st.error(str(e))

    with tabs[2]:
        cols = [c for c in types["categorical"] + types["date"] if df[c].isna().any()]
        if not cols:
            st.success("No missing categorical values.")
        else:
            col = st.selectbox("Column", cols, key="cl_cc")
            method = st.selectbox("Method", ["mode", "unknown", "custom", "drop"], key="cl_cm")
            custom = st.text_input("Custom value", key="cl_ccv") if method == "custom" else None
            try:
                prev, n = fill_categorical(df, col, method, custom)
                st.info(f"Preview: {n} missing value(s) in `{col}` will be handled ({method}). Rows after: {len(prev):,}.")
                if st.button("Apply", key="cl_capply"):
                    _apply(prev, f"Filled {n} missing in '{col}' using {method}")
                    st.rerun()
            except ValueError as e:
                st.error(str(e))

    with tabs[3]:
        col = st.selectbox("Column", list(df.columns), key="cl_tc")
        target = st.selectbox("Convert to", ["numeric", "datetime", "text", "category"], key="cl_tt")
        st.caption(f"Current type: `{df[col].dtype}`")
        try:
            prev, failed = convert_dtype(df, col, target)
            if failed > 0:
                st.warning(f"{failed} value(s) can't be converted and would become missing.")
            else:
                st.info("All values convert cleanly.")
            if st.button("Apply conversion", key="cl_tapply"):
                _apply(prev, f"Converted '{col}' to {target} ({failed} became missing)")
                st.rerun()
        except ValueError as e:
            st.error(str(e))

    with tabs[4]:
        _, n = strip_whitespace(df)
        if n == 0:
            st.success("No leading/trailing whitespace.")
        else:
            st.info(f"{n} text value(s) have stray whitespace.")
            if st.button("Trim whitespace", key="cl_ws"):
                new, n = strip_whitespace(df)
                _apply(new, f"Trimmed whitespace in {n} values")
                st.rerun()

    with tabs[5]:
        cols = list(rep["outliers"].keys())
        if not cols:
            st.success("No IQR outliers detected.")
        else:
            col = st.selectbox("Column", cols, key="cl_oc")
            prev, n = cap_outliers(df, col)
            st.info(f"{n} value(s) in `{col}` fall outside 1.5×IQR. Capping (winsorising) clips them to the fence; no rows are deleted.")
            if st.button("Cap outliers", key="cl_oapply"):
                _apply(prev, f"Capped {n} outliers in '{col}'")
                st.rerun()
            st.caption("Outliers may be genuine (e.g. a very large order). Review before capping.")

    log = st.session_state.get("cleaning_log", [])
    st.markdown("#### Cleaning log")
    if log:
        for line in log:
            st.write("• " + line)
        st.caption(f"Rows: original {len(orig):,} → current {len(df):,}")
    else:
        st.caption("No cleaning actions applied yet.")
