"""Core logic tests. Run from the project root:  python -m pytest -q   (or: python tests/test_core.py)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from modules import ai_assistant as aa
from modules import business_insights as bi
from modules import data_analysis as da
from modules import data_cleaning as dc
from modules import predictive_analytics as pa
from modules import report_generator as rg
from modules import visualizations as viz
from utils.helpers import detect_column_types, detect_semantic_columns, health_score
from utils.validation import ValidationError, load_dataframe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def sales():
    p = os.path.join(ROOT, "sample_data", "sample_sales.csv")
    return load_dataframe("sample_sales.csv", open(p, "rb").read()).df


@pytest.fixture()
def messy(sales):
    rng = np.random.default_rng(0)
    m = sales.copy()
    m.loc[rng.choice(m.index, 40, replace=False), "Sales"] = np.nan
    m.loc[rng.choice(m.index, 25, replace=False), "Region"] = np.nan
    return pd.concat([m, m.sample(30, random_state=1)], ignore_index=True)


# ---- upload validation -------------------------------------------------- #
def test_rejects_bad_files():
    for name, raw in [("x.txt", b"a,b\n1,2"), ("x.csv", b""), ("x.csv", b"\n\n"), ("x.xlsx", b"not a workbook")]:
        with pytest.raises(ValidationError):
            load_dataframe(name, raw)


def test_oversize_rejected():
    with pytest.raises(ValidationError):
        load_dataframe("big.csv", b"a\n" + b"1\n" * (51 * 1024 * 1024 // 2))


# ---- detection / kpis --------------------------------------------------- #
def test_types_and_roles(sales):
    t = detect_column_types(sales)
    assert "Sales" in t["numeric"] and "Order Date" in t["date"] and "Region" in t["categorical"]
    m = detect_semantic_columns(sales)
    assert m["revenue"] == "Sales" and m["profit"] == "Profit" and m["order_id"] == "Order ID"


def test_kpis_match_pandas(sales):
    k = da.compute_kpis(sales)
    assert k["Total Revenue"] == pytest.approx(sales["Sales"].sum())
    assert k["Total Orders"] == sales["Order ID"].nunique()
    assert k["Best-Selling Product"][0] == sales.groupby("Product")["Sales"].sum().idxmax()


def test_kpis_on_non_sales_data():
    df = pd.DataFrame({"temp": [1.0, 2.5, 3.1, 4.0], "city": list("abab")})
    k = da.compute_kpis(df)
    assert "Total Revenue" not in k and "Total Profit" not in k


# ---- cleaning ----------------------------------------------------------- #
def test_cleaning_ops_do_not_mutate_input(messy):
    before = messy.copy()
    out, n = dc.remove_duplicates(messy)
    assert n == 30 and len(out) == len(messy) - 30
    out2, n2 = dc.fill_numeric(messy, "Sales", "median")
    assert out2["Sales"].isna().sum() == 0 and n2 == messy["Sales"].isna().sum()
    out3, _ = dc.fill_categorical(messy, "Region", "unknown")
    assert (out3["Region"] == "Unknown").sum() >= 25
    pd.testing.assert_frame_equal(messy, before)


def test_cleaning_errors(sales):
    with pytest.raises(ValueError):
        dc.fill_numeric(sales, "Region", "mean")
    out, failed = dc.convert_dtype(sales, "Region", "numeric")
    assert failed == len(sales)  # nothing numeric: would all become missing -> UI warns first


def test_whitespace_and_health(sales):
    df = sales.copy()
    df.loc[0, "Product"] = "  Laptop Pro 15  "
    out, n = dc.strip_whitespace(df)
    assert n >= 1 and out.loc[0, "Product"] == "Laptop Pro 15"
    assert 0 <= health_score(df)["score"] <= 100


# ---- charts ------------------------------------------------------------- #
@pytest.mark.parametrize("kind,x,y", [("bar", "Region", "Sales"), ("line", "Order Date", "Sales"), ("pie", "Category", "Sales"),
                                       ("histogram", "Sales", None), ("scatter", "Sales", "Profit"), ("box", "Category", "Sales"),
                                       ("heatmap", None, None)])
def test_every_chart_type(sales, kind, x, y):
    fig = viz.build_chart(sales, kind, x, y)
    assert len(fig.data) >= 1


def test_chart_uses_real_values(sales):
    fig = viz.build_chart(sales, "bar", "Region", "Sales")
    assert sum(fig.data[0].y) == pytest.approx(sales["Sales"].sum())


def test_chart_bad_input(sales):
    with pytest.raises(ValueError):
        viz.build_chart(sales, "bar", "Nope", "Sales")
    with pytest.raises(ValueError):
        viz.build_chart(sales.iloc[0:0], "bar", "Region", "Sales")
    assert viz.recommend_charts(sales)


# ---- assistant: plan validation + execution ---------------------------- #
def test_plan_validation_blocks_bad_input(sales):
    for bad in [
        {"operation": "exec", "measure": "Sales"},
        {"operation": "aggregate", "measure": "Revenue_X", "agg": "sum"},
        {"operation": "aggregate", "measure": "Sales", "agg": "__import__('os').system('x')"},
        {"operation": "aggregate", "measure": "Region", "agg": "sum"},
        {"operation": "top_n", "measure": "Sales"},  # no group_by
        {"operation": "aggregate", "measure": "Sales", "agg": "sum", "filters": [{"column": "Region", "op": "eval", "value": "x"}]},
        "import os",
    ]:
        with pytest.raises(aa.PlanError):
            aa.validate_plan(bad, sales)


def test_plan_resolves_case_insensitive_columns(sales):
    p = aa.validate_plan({"operation": "aggregate", "measure": "sales", "agg": "sum"}, sales)
    assert p["measure"] == "Sales"


def _ask(q, df):
    plan = aa.validate_plan(aa.rule_based_plan(q, df), df)
    return aa.execute_plan(df, plan)


def test_all_example_questions_run_and_are_correct(sales):
    r = _ask("What is the total revenue?", sales)
    assert r.scalar == pytest.approx(sales["Sales"].sum())
    r = _ask("What is the average profit?", sales)
    assert r.scalar == pytest.approx(sales["Profit"].mean())
    r = _ask("Which product generated the highest sales?", sales)
    assert r.table.iloc[0, 0] == sales.groupby("Product")["Sales"].sum().idxmax()
    r = _ask("What are the top five products?", sales)
    assert len(r.table) == 5
    r = _ask("Which region has the lowest performance?", sales)
    assert r.table.iloc[0, 0] == sales.groupby("Region")["Sales"].sum().idxmin()
    r = _ask("Show monthly sales trends.", sales)
    assert r.op == "trend" and len(r.table) >= 12
    r = _ask("Identify unusual patterns in the dataset.", sales)
    assert r.op == "outliers"
    r = _ask("Compare the performance of different categories.", sales)
    assert r.op == "compare" and set(r.table["Category"]) == set(sales["Category"])
    r = _ask("Give me three business recommendations.", sales)
    assert r.op == "recommendations" and len(r.facts) == 3
    r = _ask("How many customers do we have?", sales)
    assert r.scalar == sales["Customer ID"].nunique()
    r = _ask("total sales in 2024", sales)
    d = pd.to_datetime(sales["Order Date"])
    assert r.scalar == pytest.approx(sales.loc[d.dt.year == 2024, "Sales"].sum())


def test_never_fabricates_when_data_missing():
    df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["p", "q", "r"]})
    with pytest.raises(aa.PlanError):
        _ask("What is the total revenue?", df)
    with pytest.raises(aa.PlanError):
        _ask("Show monthly sales trends", df)


def test_filter_value_not_found(sales):
    plan = aa.validate_plan({"operation": "aggregate", "measure": "Sales", "agg": "sum",
                             "filters": [{"column": "Region", "op": "==", "value": "Atlantis"}]}, sales)
    with pytest.raises(aa.PlanError):
        aa.execute_plan(sales, plan)


def test_schema_sent_to_ai_hides_sensitive_and_raw_rows():
    df = pd.DataFrame({"email": [f"u{i}@x.com" for i in range(5)], "region": list("ababa"), "sales": range(5)})
    ctx = str(aa.build_schema_context(df))
    assert "@x.com" not in ctx


def test_ai_text_is_not_executed(sales, monkeypatch):
    """A malicious 'AI' plan/explanation is validated, never run as code."""
    import streamlit as st

    monkeypatch.setattr(aa, "get_api_key", lambda *_: "fake")
    calls = []

    def fake(prompt, key, json_mode=False, temperature=0.1):
        calls.append(json_mode)
        if json_mode:
            return '{"operation":"aggregate","measure":"Sales; __import__(\'os\').system(\'echo hi\')","agg":"sum"}'
        return "ok"

    monkeypatch.setattr(aa, "call_gemini", fake)
    out = aa.answer_question("total sales", sales, [])
    # bad AI plan rejected -> falls back to rules -> correct value
    assert out["result"].scalar == pytest.approx(sales["Sales"].sum())
    assert out["mode"] == "rules"


def test_api_failure_handled(sales, monkeypatch):
    monkeypatch.setattr(aa, "get_api_key", lambda *_: "fake")

    def boom(*a, **k):
        raise RuntimeError("Could not reach Gemini (network/timeout).")

    monkeypatch.setattr(aa, "call_gemini", boom)
    out = aa.answer_question("total sales", sales, [])
    assert out["result"].scalar == pytest.approx(sales["Sales"].sum()) and out["warnings"] and out.get("fallback_text")


def test_api_happy_path(sales, monkeypatch):
    monkeypatch.setattr(aa, "get_api_key", lambda *_: "fake")
    seen = {}

    def fake(prompt, key, json_mode=False, temperature=0.1):
        if json_mode:
            return '```json\n{"operation":"top_n","measure":"Sales","agg":"sum","group_by":"Region","n":2}\n```'
        seen["explain_prompt"] = prompt
        return "East leads."

    monkeypatch.setattr(aa, "call_gemini", fake)
    out = aa.answer_question("two best regions?", sales, [])
    assert out["mode"] == "ai" and out["interpretation"] == "East leads." and len(out["result"].table) == 2
    assert sales["Customer ID"].iloc[0] not in seen["explain_prompt"]  # raw rows never sent


# ---- insights / forecast / report -------------------------------------- #
def test_insights_grounded(sales):
    ins = bi.build_insights(sales)
    assert ins["recommendations"] and all(r["evidence"] and r["impact"] and r["action"] and r["observation"] for r in ins["recommendations"])
    top_product = sales.groupby("Product")["Sales"].sum().idxmax()
    assert any(top_product in t for t in ins["top"])


def test_insights_generic_dataset():
    df = pd.DataFrame({"score": np.random.default_rng(0).normal(50, 10, 60), "team": list("abc") * 20})
    ins = bi.build_insights(df)
    assert ins["measure"] == "score"


def test_forecast_and_unsuitable(sales):
    mon = da.monthly_series(sales, "Order Date", "Sales")
    res = pa.forecast_series(mon, "Sales", 6)
    assert len(res["forecast"]) == 6 and (res["forecast"]["predicted"] >= 0).all()
    assert (res["forecast"]["lower"] <= res["forecast"]["upper"]).all()
    with pytest.raises(pa.ForecastError):
        pa.forecast_series(mon.head(5), "Sales", 3)


def test_pdf_and_csv(sales, messy):
    pdf = rg.build_pdf(sales, "sample_sales.csv", ai_summary="Test **summary** ≈ ok",
                       forecast=pa.forecast_series(da.monthly_series(sales, "Order Date", "Sales"), "Sales", 3))
    assert pdf[:4] == b"%PDF" and len(pdf) > 5000
    generic = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert rg.build_pdf(generic, "g.csv")[:4] == b"%PDF"
    assert rg.build_pdf(messy, "m.csv")[:4] == b"%PDF"
    df = pd.DataFrame({"t": ["=1+1", "ok", "@x"]})
    assert b"'=1+1" in rg.csv_bytes(df) and b"'=1+1" not in rg.csv_bytes(df, False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
