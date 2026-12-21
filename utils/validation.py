"""File and input validation. No Streamlit imports - pure logic."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass

import pandas as pd

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_MB = 50
MAX_ROWS = 500_000
MAX_COLS = 200


class ValidationError(Exception):
    """Raised with a user-friendly message when input is invalid."""


@dataclass
class LoadResult:
    df: pd.DataFrame
    notes: list[str]


def validate_file_meta(filename: str, size_bytes: int) -> None:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext or 'none'}'. Please upload a CSV, XLSX or XLS file."
        )
    if size_bytes == 0:
        raise ValidationError("The uploaded file is empty (0 bytes).")
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        raise ValidationError(
            f"File is {size_bytes / 1024 / 1024:.1f} MB, above the {MAX_FILE_MB} MB limit."
        )


def _read_csv(raw: bytes) -> pd.DataFrame:
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
        except UnicodeDecodeError as e:
            last_err = e
        except pd.errors.EmptyDataError:
            raise ValidationError("The CSV file contains no data.")
        except pd.errors.ParserError as e:
            raise ValidationError(f"The CSV file appears to be corrupted or malformed: {e}")
    raise ValidationError(f"Could not decode the CSV file ({last_err}).")


def load_dataframe(filename: str, raw: bytes) -> LoadResult:
    """Validate and parse an uploaded file into a DataFrame."""
    validate_file_meta(filename, len(raw))
    ext = os.path.splitext(filename)[1].lower()
    notes: list[str] = []
    try:
        if ext == ".csv":
            df = _read_csv(raw)
        elif ext == ".xlsx":
            df = pd.read_excel(io.BytesIO(raw), engine="openpyxl")
        else:
            try:
                df = pd.read_excel(io.BytesIO(raw), engine="xlrd")
            except ImportError:
                raise ValidationError(
                    "Reading .xls needs the 'xlrd' package. Install it or save the file as .xlsx."
                )
    except ValidationError:
        raise
    except Exception as e:  # corrupted workbook, bad zip, etc.
        raise ValidationError(f"Could not read the file. It may be corrupted ({type(e).__name__}).")

    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty or df.shape[1] == 0:
        raise ValidationError("The file was read but contains no usable rows or columns.")
    if df.shape[1] > MAX_COLS:
        raise ValidationError(f"Too many columns ({df.shape[1]}); the limit is {MAX_COLS}.")
    if len(df) > MAX_ROWS:
        df = df.head(MAX_ROWS)
        notes.append(f"Dataset truncated to the first {MAX_ROWS:,} rows for performance.")

    # Clean headers: strip whitespace, make unique, name blanks
    seen: dict[str, int] = {}
    new_cols = []
    for i, c in enumerate(df.columns):
        name = str(c).strip() or f"Column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)
    if new_cols != [str(c) for c in df.columns]:
        notes.append("Column names were trimmed or de-duplicated.")
    df.columns = new_cols
    return LoadResult(df.reset_index(drop=True), notes)


def require_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Return the columns from `columns` that are missing in df."""
    return [c for c in columns if c not in df.columns]
