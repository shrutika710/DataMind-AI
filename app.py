"""DataMind AI - entry point. Run with:  streamlit run app.py"""
from __future__ import annotations

import base64
import os

import streamlit as st

st.set_page_config(page_title="DataMind AI", page_icon="assets/logo.png" if os.path.exists("assets/logo.png") else "🧠",
                   layout="wide", initial_sidebar_state="expanded")

from modules import (  # noqa: E402
    ai_assistant,
    business_insights,
    dashboard,
    data_analysis,
    data_cleaning,
    data_upload,
    predictive_analytics,
    report_generator,
    visualizations,
)
from utils.helpers import APP_NAME, CSS, TAGLINE  # noqa: E402
from utils.security import get_api_key  # noqa: E402

LOGO = "assets/logo.png"

PAGES = {
    "🏠 Home Dashboard": dashboard.render,
    "📤 Upload Dataset": data_upload.render,
    "🧹 Data Cleaning": data_cleaning.render,
    "📊 Data Analysis": data_analysis.render,
    "📈 Visualizations": visualizations.render,
    "🤖 AI Data Assistant": ai_assistant.render,
    "💡 Business Insights": business_insights.render,
    "🔮 Predictive Analytics": predictive_analytics.render,
    "📄 Download Reports": report_generator.render,
    "ℹ️ About Project": None,  # defined below
}


def logo_b64() -> str:
    try:
        with open(LOGO, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except OSError:
        return ""


def header() -> None:
    img = f'<img src="data:image/png;base64,{logo_b64()}" alt="logo"/>' if logo_b64() else ""
    st.markdown(
        f'<div class="dm-header">{img}<div><h1>{APP_NAME}</h1><p>{TAGLINE}</p></div></div>',
        unsafe_allow_html=True,
    )


def about() -> None:
    st.subheader("ℹ️ About DataMind AI")
    st.markdown(
        f"""
**{APP_NAME}** is an AI-assisted data analyst copilot: upload a business dataset, clean it, explore it,
ask questions in plain English and export a report - without writing code.

#### How the AI assistant stays trustworthy
1. Your question is turned into a **structured plan** (by Gemini, or by built-in rules if no key is set).
2. The plan is **validated** against an operation whitelist and your real column names.
3. Calculations run with **predefined pandas functions** - AI-generated code is never executed.
4. Only **aggregated, verified results** (never the full dataset) go back to Gemini for a plain-English explanation.
5. The UI separates **✔ calculated facts** from **✨ AI interpretation**.

#### Tech stack
Python · Streamlit · Pandas · NumPy · Plotly · Google Gemini API · scikit-learn · OpenPyXL · ReportLab

#### Privacy & security
- Data lives only in your browser session; nothing is written to disk by the app.
- API keys come from the sidebar (session only), `st.secrets` or environment variables and are never logged.
- Columns that look sensitive (e.g. email, phone, password) are hidden from AI prompts.

#### Known limitations
- Forecasts are simple trend/seasonality models, not guarantees.
- Rule-based fallback understands common business questions only; full natural language needs a Gemini key.
- Files are limited to 50 MB / 500,000 rows.
"""
    )


PAGES["ℹ️ About Project"] = about


def sidebar() -> str:
    with st.sidebar:
        if logo_b64():
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">'
                f'<img src="data:image/png;base64,{logo_b64()}" width="38" style="border-radius:10px"/>'
                f'<span style="font-size:1.25rem;font-weight:800">{APP_NAME}</span></div>',
                unsafe_allow_html=True,
            )
        st.caption(TAGLINE)
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="nav")
        st.divider()
        if st.session_state.get("df") is not None:
            st.success(f"📂 {st.session_state.get('filename')}\n\n{len(st.session_state['df']):,} rows", icon="✅")
        else:
            st.info("No dataset loaded", icon="📂")
        with st.expander("🔑 Gemini API key"):
            st.text_input("API key (session only)", type="password", key="api_key",
                          help="Stored only in this browser session. For deployments use Streamlit secrets.")
            st.caption("✨ AI enabled" if get_api_key(st.session_state.get("api_key")) else "AI off - built-in rules in use")
    return page


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    page = sidebar()
    header()
    try:
        PAGES[page]()
    except Exception as e:  # last line of defence: never show a raw traceback with data
        from utils.security import safe_log_error

        safe_log_error(f"page:{page}", e)
        st.error("Something went wrong on this page. Please try again or reload the dataset.")


if __name__ == "__main__":
    main()
