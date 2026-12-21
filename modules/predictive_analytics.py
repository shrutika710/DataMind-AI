"""Module 8 - Simple, transparent forecasting (scikit-learn)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

from modules.data_analysis import monthly_series
from utils.helpers import detect_column_types, detect_semantic_columns, fmt_num, log_recent, parse_date_column, plotly_layout

MIN_MONTHS = 12


class ForecastError(Exception):
    """Dataset is unsuitable for forecasting; message is user-safe."""


def _design(t: np.ndarray, months: np.ndarray, seasonal: bool) -> np.ndarray:
    X = [t.reshape(-1, 1).astype(float)]
    if seasonal:
        dummies = np.zeros((len(t), 11))
        for i, mth in enumerate(months):
            if mth > 1:
                dummies[i, mth - 2] = 1.0
        X.append(dummies)
    return np.hstack(X)


def _fit_predict(y: np.ndarray, months: np.ndarray, t_future: np.ndarray, months_future: np.ndarray, method: str):
    n = len(y)
    t = np.arange(n)
    if method == "moving average":
        level = float(np.mean(y[-3:]))
        fitted = np.full(n, level)
        return fitted, np.full(len(t_future), level), 1
    seasonal = method == "linear + seasonality"
    model = LinearRegression().fit(_design(t, months, seasonal), y)
    fitted = model.predict(_design(t, months, seasonal))
    pred = model.predict(_design(t_future, months_future, seasonal))
    return fitted, pred, (12 if seasonal else 2)


def is_last_month_partial(df: pd.DataFrame, date_col: str) -> bool:
    d = parse_date_column(df[date_col]).dropna()
    if d.empty:
        return False
    last = d.max()
    return last.day < last.days_in_month - 3


def forecast_series(monthly: pd.DataFrame, value_col: str, horizon: int = 6) -> dict:
    """Backtest candidate methods and forecast `horizon` months with the best one."""
    monthly = monthly.dropna().sort_values("period").reset_index(drop=True)
    # fill gaps with NaN-safe reindex to keep time index honest
    full = pd.date_range(monthly["period"].min(), monthly["period"].max(), freq="MS")
    monthly = monthly.set_index("period").reindex(full).rename_axis("period").reset_index()
    if monthly[value_col].isna().any():
        if monthly[value_col].isna().mean() > 0.2:
            raise ForecastError("Too many months have no data; the series is too sparse to forecast reliably.")
        monthly[value_col] = monthly[value_col].interpolate()
    n = len(monthly)
    if n < MIN_MONTHS:
        raise ForecastError(f"Only {n} month(s) of history found. At least {MIN_MONTHS} are needed for a meaningful forecast.")
    y = monthly[value_col].to_numpy(dtype=float)
    months = monthly["period"].dt.month.to_numpy()
    if np.nanstd(y) == 0:
        raise ForecastError("The series is constant, so there is no pattern to forecast.")

    h = max(2, min(3, n // 4))
    candidates = ["moving average", "linear trend"] + (["linear + seasonality"] if n >= 24 else [])
    scores = {}
    for c in candidates:
        _, pred, _ = _fit_predict(y[:-h], months[:-h], np.arange(n - h, n), months[-h:], c)
        mae = float(np.mean(np.abs(y[-h:] - pred)))
        nz = y[-h:] != 0
        mape = float(np.mean(np.abs((y[-h:][nz] - pred[nz]) / y[-h:][nz])) * 100) if nz.any() else float("nan")
        scores[c] = {"mae": mae, "mape": mape}
    best = min(scores, key=lambda k: scores[k]["mae"])

    future_periods = pd.date_range(monthly["period"].iloc[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    t_future = np.arange(n, n + horizon)
    fitted, pred, p = _fit_predict(y, months, t_future, future_periods.month.to_numpy(), best)
    dof = max(n - p, 1)
    sigma = float(np.sqrt(np.sum((y - fitted) ** 2) / dof))
    lower, upper = pred - 1.96 * sigma, pred + 1.96 * sigma
    if (y >= 0).all():
        pred, lower, upper = np.maximum(pred, 0), np.maximum(lower, 0), np.maximum(upper, 0)
    fc = pd.DataFrame({"period": future_periods, "predicted": pred, "lower": lower, "upper": upper})
    return {"history": monthly, "forecast": fc, "method": best, "backtest": scores, "holdout_months": h, "value_col": value_col, "months_used": n}


def forecast_figure(res: dict) -> go.Figure:
    hist, fc, col = res["history"], res["forecast"], res["value_col"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["period"], y=hist[col], mode="lines+markers", name="Historical"))
    # connect last actual point to the forecast for readability
    x = [hist["period"].iloc[-1]] + list(fc["period"])
    fig.add_trace(go.Scatter(x=list(fc["period"]) + list(fc["period"])[::-1], y=list(fc["upper"]) + list(fc["lower"])[::-1],
                             fill="toself", fillcolor="rgba(124,108,240,0.18)", line=dict(width=0), name="≈95% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=[hist[col].iloc[-1]] + list(fc["predicted"]), mode="lines+markers", name="Forecast", line=dict(dash="dash", color="#fbbf24")))
    fig.update_yaxes(title=f"Monthly {col}")
    return plotly_layout(fig, f"Forecast of monthly {col} ({res['method']})", 440)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #

def render() -> None:
    st.subheader("🔮 Predictive Analytics")
    df = st.session_state.get("df")
    if df is None:
        st.info("Upload a dataset first (sidebar → Upload Dataset).")
        return
    types = detect_column_types(df)
    m = detect_semantic_columns(df)
    if not types["date"] or not types["numeric"]:
        st.warning("Forecasting needs at least one date column and one numeric column. This dataset doesn't have both, so forecasting is not offered.")
        return

    c1, c2, c3 = st.columns(3)
    dcol = c1.selectbox("Date column", types["date"], index=types["date"].index(m["date"]) if m["date"] in types["date"] else 0)
    default = types["numeric"].index(m["revenue"]) if m["revenue"] in types["numeric"] else 0
    vcol = c2.selectbox("Value to forecast", types["numeric"], index=default)
    horizon = c3.slider("Months ahead", 1, 12, 6)

    partial = is_last_month_partial(df, dcol)
    drop_last = False
    if partial:
        drop_last = st.checkbox("Exclude the most recent month (appears incomplete)", value=True)

    monthly = monthly_series(df, dcol, vcol, "sum")
    if drop_last and len(monthly):
        monthly = monthly.iloc[:-1]
    if monthly.empty:
        st.error("No valid dates could be parsed in the selected column.")
        return

    if not st.button("🔮 Generate forecast", type="primary"):
        st.caption(f"{len(monthly)} monthly data point(s) available. Click to run.")
        res = st.session_state.get("forecast")
        if not res:
            return
    else:
        try:
            with st.spinner("Fitting and backtesting models…"):
                res = forecast_series(monthly, vcol, horizon)
            st.session_state["forecast"] = res
            log_recent(f"Generated {horizon}-month forecast of {vcol}")
        except ForecastError as e:
            st.warning(str(e))
            return

    best = res["backtest"][res["method"]]
    a, b, c = st.columns(3)
    a.metric("Method selected", res["method"].title())
    b.metric(f"Backtest MAE (last {res['holdout_months']} mo)", fmt_num(best["mae"]))
    b2 = f"{best['mape']:.1f}%" if pd.notna(best["mape"]) else "n/a"
    c.metric("Backtest MAPE", b2)
    if pd.notna(best["mape"]) and best["mape"] > 30:
        st.warning(f"Backtest error is high ({best['mape']:.0f}% MAPE): the monthly series is noisy, so treat this forecast as a rough guide only.", icon="📉")
    st.plotly_chart(forecast_figure(res), width="stretch", key="fc_chart")
    out = res["forecast"].copy()
    out["period"] = out["period"].dt.strftime("%b %Y")
    st.dataframe(out.rename(columns={"period": "Month", "predicted": "Predicted", "lower": "Lower (≈95%)", "upper": "Upper (≈95%)"}).round(2),
                 width="stretch", hide_index=True)
    with st.expander("Model comparison (backtest)"):
        st.dataframe(pd.DataFrame(res["backtest"]).T.rename(columns={"mae": "MAE", "mape": "MAPE %"}).round(2), width="stretch")
        st.caption("Each candidate was trained on the earlier months and scored on the most recent months it had not seen. The lowest MAE was selected.")
    st.warning(
        "**Limitations:** forecasts extrapolate past patterns only; they cannot anticipate promotions, price changes, "
        "market shocks or new products. The shaded range is an approximation assuming stable, roughly normal errors. "
        f"This model uses {res['months_used']} months of history; treat it as a planning aid, not a guarantee.",
        icon="⚠️",
    )
