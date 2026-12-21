# 🧠 DataMind AI – Your Personal AI Data Analyst Copilot

> **Turn Your Data Into Intelligent Decisions.**

DataMind AI is a Streamlit app that lets anyone upload a business dataset (CSV/Excel), clean it, explore it with
interactive charts, **ask questions in plain English**, and export a PDF report – without writing code.

## Screenshots
_Add your screenshots to `assets/screenshots/` after running the app, then link them here:_

| Dashboard | AI Assistant | Insights |
|---|---|---|
| `assets/screenshots/dashboard.png` | `assets/screenshots/assistant.png` | `assets/screenshots/insights.png` |

## Features
| Page | What it does |
|---|---|
| Home Dashboard | Upload status, rows/columns, transparent health score, feature overview, session activity |
| Upload Dataset | CSV / XLSX / XLS, size + format validation, first 10 rows, type detection, memory usage |
| Data Cleaning | Missing values, duplicates, wrong types, invalid values, IQR outliers. Preview → apply → **reset to original** |
| Data Analysis | Mean/median/mode/std/min/max, correlations, category aggregations, top & bottom groups, sales KPIs (only when the columns exist) |
| Visualizations | Auto-recommended charts + custom builder: bar, line, pie, histogram, scatter, box, correlation heatmap; filters; custom titles |
| AI Data Assistant | Natural-language Q&A with a validated, code-free pipeline (see below) |
| Business Insights | Trends, top/weak performers, unusual observations, recommendations with *observation → evidence → impact → action* |
| Predictive Analytics | Backtested monthly forecast (moving average / linear trend / trend + seasonality) with limitations |
| Download Reports | PDF report (overview, quality, KPIs, stats, charts, insights, recommendations, forecast) and processed CSV |

### Health score (transparent)
`score = 50 × completeness + 30 × uniqueness + 20 × validity`
(share of non-missing cells, non-duplicate rows, and numeric values that are not 1.5×IQR outliers).

## How the AI assistant works (and why it is safe)
1. **Plan** – Gemini converts the question into a JSON plan (operation, columns, filters). If no key is set, a built-in rule-based planner is used instead.
2. **Validate** – operation must be on a whitelist; every column, aggregation and filter operator is checked against the real schema.
3. **Execute** – predefined pandas functions run the calculation. **AI-generated code is never executed.**
4. **Explain** – only the verified, aggregated result (never the full dataset) is sent back to Gemini for a short explanation.
5. **Display** – the UI separates `✔ Calculated from your data` from `✨ AI interpretation`, and shows the validated plan.

If data is missing (e.g. no date column for a trend) the assistant says so instead of guessing.
Columns that look sensitive (email, phone, password, card…) are hidden from AI prompts.

## Project structure
```
DataMind-AI/
├── app.py                    # entry point, theme, sidebar navigation
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml           # dark theme, upload limit
│   └── secrets.toml.example  # copy to secrets.toml (git-ignored)
├── modules/                  # one file per feature (pure calculation functions + render())
│   ├── dashboard.py  data_upload.py  data_cleaning.py  data_analysis.py
│   ├── visualizations.py  ai_assistant.py  business_insights.py
│   └── predictive_analytics.py  report_generator.py
├── utils/
│   ├── helpers.py            # type/role detection, health score, theme CSS
│   ├── validation.py         # file validation & safe loading
│   └── security.py           # key handling, redaction, data minimisation
├── tests/test_core.py        # 30 automated tests
├── assets/logo.png
└── sample_data/sample_sales.csv
```

## Run locally (Windows PowerShell)
```powershell
# 1. Open PowerShell in the project folder
cd C:\path\to\DataMind-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#   If activation is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) add your Gemini key – see below

# 5. Run
streamlit run app.py
```
The app opens at http://localhost:8501. Click **Upload Dataset → Load sample sales data** to try everything immediately.

## Gemini API key
Get a key from [Google AI Studio](https://aistudio.google.com/apikey). The app works without one (rule-based answers), but natural-language understanding and AI explanations need it. Use **one** of:

* **Sidebar** – paste it in *🔑 Gemini API key* (kept only in your browser session).
* **Secrets file** – copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set `GEMINI_API_KEY`.
* **Environment variable (PowerShell)** – `$env:GEMINI_API_KEY = "your-key"` before `streamlit run app.py`.

Optional: set `GEMINI_MODEL` (default `gemini-2.5-flash`) the same way if you want a different model.
`.gitignore` already excludes `.env` and `secrets.toml` – **never commit keys**.

## Tests
```powershell
pip install pytest
python -m pytest -q
```

## Deploy to Streamlit Community Cloud
1. Push the project to a GitHub repo (`git init`, `git add .`, `git commit`, `git remote add origin …`, `git push`). Confirm `secrets.toml` is **not** tracked.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo, branch `main`, main file `app.py`.
3. *Advanced settings → Secrets*: add `GEMINI_API_KEY = "your-key"`.
4. Deploy. Dependencies install from `requirements.txt`.

## Privacy & limits
* Data stays in the user's session; the app writes nothing to disk.
* Max upload 50 MB / 500,000 rows / 200 columns (configurable in `utils/validation.py` and `.streamlit/config.toml`).
* Forecasts are simple statistical projections, not guarantees. The rule-based fallback understands common business questions only.
