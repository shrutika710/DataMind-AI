"""Module 2 - Smart data upload."""
from __future__ import annotations

import streamlit as st

from database.connection import SessionLocal
from database.models import Dataset

from utils.helpers import detect_column_types, fmt_num, log_recent, memory_mb
from utils.security import safe_log_error, sensitive_columns
from utils.validation import MAX_FILE_MB, ValidationError, load_dataframe



SAMPLE_PATH = "sample_data/sample_sales.csv"


@st.cache_data(show_spinner=False, max_entries=5)
def _cached_load(filename: str, raw: bytes):
    res = load_dataframe(filename, raw)
    return res.df, res.notes


def _set_dataset(df, name: str) -> None:
    st.session_state["df_original"] = df.copy()
    st.session_state["df"] = df.copy()
    st.session_state["filename"] = name
    st.session_state["cleaning_log"] = []
    st.session_state["chat_history"] = []
    for k in ("insights", "ai_summary", "forecast", "pdf_bytes", "_ai_cache"):
        st.session_state[k] = None
    st.session_state["_ai_cache"] = {}
    st.session_state["recent"] = []
    log_recent(f"Loaded dataset '{name}'")

def save_dataset_metadata(df, filename):
    db = SessionLocal()

    try:
        file_type = filename.rsplit(".", 1)[-1].lower()

        dataset = Dataset(
            filename=filename,
            file_type=file_type,
            row_count=int(df.shape[0]),
            column_count=int(df.shape[1])
        )

        db.add(dataset)
        db.commit()

        return True

    except Exception as e:
        db.rollback()
        st.warning(f"Dataset loaded, but database saving failed: {e}")
        return False

    finally:
        db.close()

def render() -> None:
    st.subheader("📤 Upload Dataset")
    st.caption(f"Supported: CSV, XLSX, XLS · Max {MAX_FILE_MB} MB · Your data stays in this session only.")

    up = st.file_uploader("Drop a file here", type=["csv", "xlsx", "xls"], key="uploader")
    c1, c2 = st.columns([1, 3])
    use_sample = c1.button("📦 Load sample sales data", width="stretch")

    if use_sample:
        try:
            with open(SAMPLE_PATH, "rb") as f:
                df, notes = _cached_load("sample_sales.csv", f.read())
            _set_dataset(df, "sample_sales.csv")
            st.success("Sample dataset loaded.")
        except FileNotFoundError:
            st.error(f"Sample file not found at `{SAMPLE_PATH}`. Run the app from the project root folder.")
        except ValidationError as e:
            st.error(str(e))

    if up is not None and st.session_state.get("_upload_id") != (up.name, up.size):
        try:
            with st.spinner("Reading and validating file…"):
                df, notes = _cached_load(up.name, up.getvalue())
            _set_dataset(df, up.name)
            st.session_state["_upload_id"] = (up.name, up.size)
            st.success(f"Loaded **{up.name}** successfully.")
            for n in notes:
                st.info(n)
        except ValidationError as e:
            st.error(f"❌ {e}")
        except Exception as e:  # last-resort guard, never leak data
            safe_log_error("upload", e)
            st.error("❌ Unexpected error while reading the file. Please check that it is a valid CSV/Excel file.")

    df = st.session_state.get("df_original")
    if df is None:
        st.info("Upload a file or load the sample dataset to begin.")
        return

    working = st.session_state["df"]
    types = detect_column_types(working)
    st.markdown(f"#### Overview – `{st.session_state.get('filename')}`")
    c = st.columns(4)
    c[0].metric("Rows", f"{len(working):,}")
    c[1].metric("Columns", f"{working.shape[1]:,}")
    c[2].metric("Memory", f"{memory_mb(working):.2f} MB")
    c[3].metric("Missing cells", f"{int(working.isna().sum().sum()):,}")

    sens = sensitive_columns(working)
    if sens:
        st.warning(
            "Columns that look sensitive were detected: " + ", ".join(f"`{s}`" for s in sens)
            + ". These are never sent to the AI model."
        )

    st.markdown("**First 10 rows**")
    st.dataframe(working.head(10), width="stretch")

    st.markdown("**Columns & detected types**")
    t1, t2, t3 = st.columns(3)
    t1.markdown(f"🔢 **Numerical ({len(types['numeric'])})**")
    t1.write(", ".join(types["numeric"]) or "—")
    t2.markdown(f"🔤 **Categorical ({len(types['categorical'])})**")
    t2.write(", ".join(types["categorical"]) or "—")
    t3.markdown(f"📅 **Date ({len(types['date'])})**")
    t3.write(", ".join(types["date"]) or "—")

    with st.expander("Column details"):
        import pandas as pd

        info = pd.DataFrame(
            {
                "dtype": working.dtypes.astype(str),
                "non-null": working.notna().sum(),
                "unique": working.nunique(),
            }
        )
        st.dataframe(info, width="stretch")
