"""Secret handling, log-safe messaging and data minimisation for AI calls."""
from __future__ import annotations

import logging
import os
import re

import pandas as pd

logger = logging.getLogger("datamind")
if not logger.handlers:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


def get_api_key(session_key: str | None = None) -> str | None:
    """Resolve the Gemini API key without ever logging it.

    Priority: key typed in the session sidebar > st.secrets > environment variable.
    """
    if session_key and session_key.strip():
        return session_key.strip()
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip() or None
    except Exception:
        pass
    env = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return env.strip() if env else None


def redact(text: str) -> str:
    """Remove anything resembling an API key from a string."""
    return _KEY_PATTERN.sub("[REDACTED_KEY]", str(text))


def safe_log_error(context: str, exc: Exception) -> None:
    """Log the exception type and a redacted message - never data values."""
    logger.warning("%s: %s: %s", context, type(exc).__name__, redact(str(exc))[:200])


def looks_sensitive(column_name: str) -> bool:
    return bool(
        re.search(
            r"(password|passwd|secret|token|ssn|social|aadhaar|pan|credit|card|cvv|iban|email|phone|mobile|address|dob|birth)",
            column_name,
            re.I,
        )
    )


def ai_safe_sample(df: pd.DataFrame, max_rows: int = 5) -> list[dict]:
    """A tiny sample for schema context, excluding sensitive-looking columns."""
    cols = [c for c in df.columns if not looks_sensitive(c)]
    return df[cols].head(max_rows).astype(str).to_dict(orient="records")


def sensitive_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if looks_sensitive(c)]
