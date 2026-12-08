import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lightgbm import LGBMRegressor
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "processed_data.csv"

MUTED = "#5E6B72"
LINE = "#DCE3E1"
GRID = "#E8EDEB"
ACCENT = "#0B6E5F"
ACCENT_SOFT = "#9CCFC4"
NEUTRAL = "#C5CECB"
FONT_BODY = "Public Sans, sans-serif"
FONT_HEAD = "Bricolage Grotesque, sans-serif"

st.set_page_config(
    page_title="Store sales",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500..800&family=Public+Sans:wght@400;500;600&display=swap');
:root { --ink:#13222B; --muted:#5E6B72; --line:#DCE3E1; --accent:#0B6E5F; --paper:#F6F8F7; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button, .stApp textarea {
  font-family: 'Public Sans', sans-serif;
}
.stApp { background: var(--paper); color: var(--ink); font-variant-numeric: tabular-nums; }
footer { visibility: hidden; }
.block-container { max-width: 1240px; padding-top: 2.4rem; padding-bottom: 4rem; }

[data-testid="stSidebar"] { background: #EDF2F0; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .side-title { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.15rem; font-weight: 600; margin: 0 0 1rem 0; }

.stApp .app-title { font-family: 'Bricolage Grotesque', sans-serif !important; font-size: 2.4rem !important; font-weight: 700 !important;
  letter-spacing: -0.03em; line-height: 1.1 !important; margin: 0 !important; padding: 0 !important; color: var(--ink); }
.stApp .app-sub { color: var(--muted); font-size: 0.95rem; margin: 0.45rem 0 1.4rem 0; }

.stTabs [data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 0.5rem 0; height: auto; color: var(--muted); font-weight: 500; }
.stTabs [aria-selected="true"] { color: var(--ink); font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); height: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); margin: 1.4rem 0 2.2rem 0; }
.kpi { padding: 1.05rem 1.3rem; border-left: 1px solid var(--line); }
.kpi:first-child { border-left: 0; padding-left: 0; }
.kpi .l { color: var(--muted); font-size: 0.82rem; margin-bottom: 0.35rem; }
.kpi .v { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.95rem; font-weight: 600; letter-spacing: -0.02em; line-height: 1.1; }
.kpi .n { color: var(--muted); font-size: 0.8rem; margin-top: 0.35rem; }
@media (max-width: 700px) {
  .kpi { border-left: 0; border-top: 1px solid var(--line); padding-left: 0; }
  .kpi:first-child { border-top: 0; }
}

.stApp .sec { margin: 0.2rem 0 0.5rem 0; }
.stApp .sec h3 { font-family: 'Bricolage Grotesque', sans-serif !important; font-size: 1.08rem !important; font-weight: 600 !important;
  letter-spacing: -0.01em; margin: 0 !important; padding: 0 !important; color: var(--ink); }
.stApp .sec p { color: var(--muted); font-size: 0.87rem; margin: 0.2rem 0 0 0; max-width: 62ch; line-height: 1.45; }
.stApp .gap { height: 1.8rem; }

.tbl { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.tbl th { text-align: right; font-weight: 500; color: var(--muted); padding: 0.55rem 0.9rem; border-bottom: 1px solid var(--ink); }
.tbl td { text-align: right; padding: 0.65rem 0.9rem; border-bottom: 1px solid var(--line); }
.tbl th:first-child, .tbl td:first-child { text-align: left; padding-left: 0; }
.tbl tr.base td { color: var(--muted); }

.spec { display: grid; grid-template-columns: max-content 1fr; gap: 0.5rem 1.6rem; font-size: 0.92rem; margin: 0; }
.spec dt { color: var(--muted); }
.spec dd { margin: 0; }

.stButton > button { border-radius: 6px; font-weight: 600; padding: 0.55rem 1.2rem; }
.stApp .prose { max-width: 66ch; line-height: 1.6; font-size: 0.95rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- helpers ----------

def fmt(n) -> str:
    n = float(n)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:,.1f}{unit}"
    return f"{n:,.0f}"


def section(title: str, note: str | None = None) -> None:
    body = f"<h3>{title}</h3>" + (f"<p>{note}</p>" if note else "")
    st.markdown(f'<div class="sec">{body}</div>', unsafe_allow_html=True)


def gap() -> None:
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)


def kpi_strip(items) -> None:
    cells = "".join(
        f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
        + (f'<div class="n">{note}</div>' if note else "")
        + "</div>"
        for label, value, note in items
    )
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


_NEW_WIDTH_API = "width" in inspect.signature(st.plotly_chart).parameters


def plot(fig: go.Figure, height: int = 340, legend: bool = False, **layout) -> None:
    fig.update_layout(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY, size=12, color=INK),
        margin=dict(l=0, r=8, t=8, b=0),
        showlegend=legend,
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT_BODY, color=INK)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE,
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)",
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12))
    if layout:
        fig.update_layout(**layout)
    config = {"displayModeBar": False}
    if _NEW_WIDTH_API:
        st.plotly_chart(fig, width="stretch", theme=None, config=config)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None, config=config)


def bars_vertical(labels, values, colors, height=300) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        text=[fmt(v) for v in values], textposition="outside", cliponaxis=False,
        hoverinfo="skip",
    ))
    fig.update_yaxes(visible=False, range=[0, max(values) * 1.18])
    fig.update_traces(width=0.55)
    return fig


# ---------- data and model ----------

@st.cache_resource(show_spinner="Loading sales data")
def load_data() -> pd.DataFrame:
    usecols = [
        "date", "store_nbr", "family", "sales", "onpromotion", "store_type",
        "cluster", "city_grouped", "holiday_national", "holiday_regional",
        "holiday_local", "year", "day", "is_weekend", "week_of_month",
        "is_payday", "days_to_holiday", "xmas_window", "new_year_window",
        "sales_lag_28", "sales_rolling_mean_7", "sales_rolling_mean_28",
        "sales_dow_mean_4w", "sales_dow_zero_share_4w",
    ]
    df = pd.read_csv(DATA_PATH, usecols=usecols)
    df["date"] = pd.to_datetime(df["date"])
    df["sales"] = df["sales"].clip(lower=0)
    return df


@st.cache_resource(show_spinner="Training on the 180 days before the holdout")
def train_forecast_model(_df: pd.DataFrame):
    cutoff = _df["date"].max()
    train_end = cutoff - pd.Timedelta(days=30)
    model_df = _df[_df["date"] >= cutoff - pd.Timedelta(days=210)].sort_values("date")
    train_df = model_df[model_df["date"] <= train_end]
    valid_df = model_df[model_df["date"] > train_end]

    target = "sales"
    cat_cols = ["store_nbr", "family", "store_type", "city_grouped", "cluster"]
    feature_cols = [
        c for c in model_df.columns
        if c not in [target, "date"] and pd.api.types.is_numeric_dtype(model_df[c])
    ] + cat_cols
    feature_cols = list(dict.fromkeys(feature_cols))

    X_train = train_df[feature_cols].copy()
    X_valid = valid_df[feature_cols].copy()
    y_train = np.log1p(train_df[target])
    y_valid = np.log1p(valid_df[target])
    for c in cat_cols:
        X_train[c] = X_train[c].astype("category")
        X_valid[c] = X_valid[c].astype("category")

    model = LGBMRegressor(
        objective="regression", n_estimators=500, learning_rate=0.05, num_leaves=31,
        subsample=0.85, colsample_bytree=0.85, random_state=42, verbosity=-1,
    )
    model.fit(X_train, y_train)
    pred_log = model.predict(X_valid)
    actual = valid_df[target].to_numpy()
    pred = np.clip(np.expm1(pred_log), 0, None)

    naive_log = np.log1p(valid_df["sales_lag_28"].clip(lower=0))
    metrics = {
        "RMSLE": float(np.sqrt(np.mean((y_valid - pred_log) ** 2))),
        "Naive RMSLE": float(np.sqrt(np.mean((y_valid - naive_log) ** 2))),
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
        "R2": float(r2_score(actual, pred)),
    }
    importance = (pd.Series(model.feature_importances_, index=feature_cols)
                  .sort_values(ascending=False).head(12))
    result = pd.DataFrame({"date": valid_df["date"].to_numpy(), "Actual": actual, "Predicted": pred})
    return metrics, importance, result


# ---------- page header and filters ----------

if not DATA_PATH.exists():
    st.error(f"Data file not found at {DATA_PATH}. Run the feature engineering notebook to create it, then reload.")
    st.stop()

df = load_data()
date_min, date_max = df["date"].min(), df["date"].max()

st.markdown(
    '<h1 class="app-title">Store sales</h1>'
    f'<p class="app-sub">{df["store_nbr"].nunique()} stores and {df["family"].nunique()} product families, '
    f'{date_min:%b %Y} to {date_max:%b %Y}</p>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<p class="side-title">Filters</p>', unsafe_allow_html=True)
    date_range = st.date_input("Date range", value=(date_min, date_max),
                               min_value=date_min, max_value=date_max)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_date, end_date = date_min, date_max

    city_options = sorted(df["city_grouped"].dropna().unique())
    selected_city = st.selectbox("City", ["All cities"] + city_options)
    in_city = df["city_grouped"].eq(selected_city) if selected_city != "All cities" else slice(None)
    store_options = sorted(df.loc[in_city, "store_nbr"].unique())
    selected_store = st.selectbox("Store", ["All stores"] + [str(v) for v in store_options])
    selected_family = st.selectbox("Product family", ["All families"] + sorted(df["family"].dropna().unique()))

mask = (df["date"] >= start_date) & (df["date"] <= end_date)
if selected_city != "All cities":
    mask &= df["city_grouped"].eq(selected_city)
if selected_store != "All stores":
    mask &= df["store_nbr"].eq(int(selected_store))
if selected_family != "All families":
    mask &= df["family"].eq(selected_family)
filtered = df[mask]

with st.sidebar:
    st.caption(f"{len(filtered):,} of {len(df):,} rows match")

if filtered.empty:
    st.warning("No rows match these filters. Widen the date range or set a filter back to All.")
    st.stop()

tabs = st.tabs(["Overview", "Demand patterns", "Forecast check", "Model results"])

# ---------- Overview ----------

with tabs[0]:
    daily = filtered.groupby("date")["sales"].sum()
    kpi_strip([
        ("Total sales", fmt(daily.sum()), None),
        ("Average per day", fmt(daily.mean()), None),
        ("Stores in view", f"{filtered['store_nbr'].nunique()}", None),
        ("Items on promotion", fmt(filtered["onpromotion"].sum()), None),
        ("Rows with zero sales", f"{(filtered['sales'] == 0).mean():.1%}", None),
    ])

    section("Daily sales",
            f"The highest day was {daily.idxmax():%d %b %Y} at {fmt(daily.max())}. The dark line is a 28-day average.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily.index, y=daily.values, name="Daily", mode="lines",
                             line=dict(color=ACCENT_SOFT, width=1), hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=daily.index, y=daily.rolling(28, min_periods=1).mean().values,
                             name="28-day average", mode="lines",
                             line=dict(color=INK, width=2), hovertemplate="%{y:,.0f}"))
    fig.update_layout(hovermode="x unified")
    plot(fig, height=380, legend=True)

    gap()
    c1, c2, c3 = st.columns([1.5, 1, 1], gap="large")

    with c1:
        section("Top product families", "Ten largest by total sales in the selection.")
        fam = filtered.groupby("family")["sales"].sum().nlargest(10).sort_values()
        fig = go.Figure(go.Bar(
            x=fam.values, y=fam.index, orientation="h", marker_color=ACCENT,
            text=[fmt(v) for v in fam.values], textposition="outside", cliponaxis=False, hoverinfo="skip",
        ))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(showgrid=False)
        plot(fig, height=340, margin=dict(l=0, r=52, t=8, b=0))

    with c2:
        promo = (filtered.groupby(np.where(filtered["onpromotion"] > 0, "On promotion", "No promotion"))["sales"]
                 .mean().reindex(["No promotion", "On promotion"]).dropna())
        note = "Average sales per row."
        if len(promo) == 2 and promo.iloc[0] > 0:
            note = (f"Rows with a promotion average {promo.iloc[1] / promo.iloc[0]:.1f} times the sales of rows "
                    "without one. This compares groups; it is not a measured promotion lift.")
        section("Promotion", note)
        fig = bars_vertical(list(promo.index), list(promo.values),
                            [NEUTRAL if i == "No promotion" else ACCENT for i in promo.index])
        plot(fig, height=340)

    with c3:
        is_holiday = filtered[["holiday_national", "holiday_regional", "holiday_local"]].sum(axis=1) > 0
        hol = (filtered.groupby(np.where(is_holiday, "Holiday", "Regular day"))["sales"]
               .mean().reindex(["Regular day", "Holiday"]).dropna())
        section("Holidays", "Average sales per row. Holiday flags are matched to each store's city and region.")
        fig = bars_vertical(list(hol.index), list(hol.values),
                            [NEUTRAL if i == "Regular day" else ACCENT for i in hol.index])
        plot(fig, height=340)

# ---------- Demand patterns ----------

with tabs[1]:
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")

    with c1:
        dow = filtered.groupby(filtered["date"].dt.dayofweek)["sales"].mean().reindex(range(7))
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        section("Day of week", f"{names[int(dow.idxmax())]} has the highest average sales per row.")
        fig = bars_vertical(names, [0 if pd.isna(v) else v for v in dow.values],
                            [ACCENT if i == dow.idxmax() else NEUTRAL for i in range(7)])
        plot(fig, height=320)

    with c2:
        monthly = filtered.groupby(filtered["date"].dt.month)["sales"].mean()
        section("Month of year", "Average sales per row. Years with partial coverage affect the months they include.")
        fig = go.Figure(go.Scatter(x=monthly.index, y=monthly.values, mode="lines+markers",
                                   line=dict(color=ACCENT, width=2.5), marker=dict(size=7, color=ACCENT),
                                   hovertemplate="%{y:,.0f}"))
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=month_names)
        fig.update_layout(hovermode="x unified")
        plot(fig, height=320)

    gap()
    c1, c2 = st.columns([1.5, 1], gap="large")

    with c1:
        section("Average sales by store and product family",
                "Colour is on a log scale so smaller families stay visible next to the largest ones.")
        heat = filtered.groupby(["family", "store_nbr"])["sales"].mean().unstack("store_nbr")
        fig = go.Figure(go.Heatmap(
            z=np.log1p(heat.values), x=[str(c) for c in heat.columns], y=list(heat.index),
            customdata=heat.values, showscale=False, xgap=1, ygap=1,
            colorscale=[[0, "#EEF5F3"], [0.5, ACCENT_SOFT], [1, "#0A4A40"]],
            hovertemplate="Store %{x}, %{y}<br>Average sales: %{customdata:,.0f}<extra></extra>",
        ))
        fig.update_xaxes(type="category", tickfont=dict(size=9, color=MUTED), title_text="Store")
        fig.update_yaxes(autorange="reversed", tickfont=dict(size=10, color=MUTED), showgrid=False)
        plot(fig, height=520, margin=dict(l=0, r=0, t=8, b=0))

    with c2:
        section("Distribution of sales", "Shown as log(1 + sales). The spike on the left is days with no sales.")
        fig = go.Figure(go.Histogram(x=np.log1p(filtered["sales"]), nbinsx=50, marker_color=ACCENT))
        fig.update_xaxes(title_text="log(1 + sales)")
        fig.update_yaxes(title_text="Rows")
        fig.update_layout(bargap=0.04)
        plot(fig, height=520)

    gap()
    with st.expander("How the data was prepared"):
        st.markdown(
            '<div class="prose">'
            "<p><b>Zero sales.</b> 574,266 rows (19.1%) were removed: 1 January, closed stores, days before a store "
            "or product first sold, and store and product pairs that never sold. The share of zeros fell from 31.3% "
            "to 15.0%. The remaining zeros are kept as real intermittent demand, mostly in Baby Care (about 82%), "
            "Home Appliances (about 70%) and Books (about 65%).</p>"
            "<p><b>Stores.</b> Median daily sales vary widely between clusters, from about 4,500 to 37,000. "
            "Cluster adds detail beyond store type, but clusters with a single store are unreliable on their own.</p>"
            "<p><b>Holidays and oil.</b> Holiday names were dropped as sparse and redundant. Holiday scope is "
            "represented by national, regional and local flags. Oil prices have a structural break and are not "
            "available for future dates, so they are not used in forecasting.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

# ---------- Forecast check ----------

with tabs[2]:
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)
    section("Forecast check on the latest 30 days",
            "Trains a lighter LightGBM on the 180 days before the holdout, then predicts the final 30 days it has not seen. "
            "The notebook's final model uses the full history and more trees, so its metrics differ (see Model results).")
    st.markdown("")
    if st.button("Run forecast check", type="primary"):
        st.session_state.model_ready = True

    if st.session_state.get("model_ready"):
        metrics, importance, result = train_forecast_model(df)
        better = 1 - metrics["RMSLE"] / metrics["Naive RMSLE"]
        naive_note = (f"{better:.0%} lower than repeating the value from 28 days earlier"
                      if better > 0 else "not better than repeating the value from 28 days earlier")
        kpi_strip([
            ("RMSLE", f"{metrics['RMSLE']:.3f}", naive_note),
            ("MAE", f"{metrics['MAE']:,.1f}", None),
            ("RMSE", f"{metrics['RMSE']:,.1f}", None),
            ("R²", f"{metrics['R2']:.3f}", None),
        ])

        c1, c2 = st.columns([1.5, 1], gap="large")
        with c1:
            section("Actual and forecast", "Daily totals for the holdout. The lower panel shows the forecast error in percent.")
            daily = result.groupby("date", as_index=False)[["Actual", "Predicted"]].sum()
            err = (daily["Predicted"] - daily["Actual"]) / daily["Actual"].where(daily["Actual"] > 0) * 100
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
            fig.add_trace(go.Scatter(x=daily["date"], y=daily["Actual"], name="Actual",
                                     line=dict(color=INK, width=2)), row=1, col=1)
            fig.add_trace(go.Scatter(x=daily["date"], y=daily["Predicted"], name="Forecast",
                                     line=dict(color=ACCENT, width=2)), row=1, col=1)
            fig.add_trace(go.Bar(x=daily["date"], y=err, name="Error, %", marker_color=NEUTRAL,
                                 showlegend=False, hovertemplate="%{y:.1f}%"), row=2, col=1)
            fig.update_yaxes(title_text="Error, %", row=2, col=1)
            fig.update_layout(hovermode="x unified")
            plot(fig, height=460, legend=True)
        with c2:
            section("What the model relies on", "Number of splits made on each feature.")
            imp = importance.sort_values()
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=ACCENT,
                                   hovertemplate="%{x}<extra></extra>"))
            fig.update_yaxes(showgrid=False)
            plot(fig, height=460)
    else:
        st.caption("Training takes a short while on the full dataset. Results stay on screen while you change filters.")

# ---------- Model results ----------

with tabs[3]:
    # Final model results recorded in the modelling notebook.
    kpi_strip([
        ("Test RMSLE", "0.437", "typical error of about 1.5 times on the original scale"),
        ("Versus best naive baseline", "36% lower", "naive forecast: sales 28 days earlier"),
        ("Test R²", "0.960", None),
        ("Test MAE", "67.9", "median absolute error is 7.0"),
    ])

    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        section("RMSLE by model", "Lower is better. The baselines repeat the value from 16 or 28 days earlier.")
        labels = ["Naive, 16 days", "Naive, 28 days", "LightGBM"]
        valid_vals = [0.7168, 0.6768, 0.4267]
        test_vals = [0.7202, 0.6866, 0.4373]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=labels, y=valid_vals, name="Validation", marker_color=ACCENT_SOFT,
                             text=[f"{v:.3f}" for v in valid_vals], textposition="outside", hoverinfo="skip"))
        fig.add_trace(go.Bar(x=labels, y=test_vals, name="Test", marker_color=ACCENT,
                             text=[f"{v:.3f}" for v in test_vals], textposition="outside", hoverinfo="skip"))
        fig.update_yaxes(visible=False, range=[0, 0.86])
        fig.update_layout(barmode="group", bargap=0.35)
        plot(fig, height=340, legend=True)

    with c2:
        section("All metrics")
        rows = [
            ("LightGBM, validation", "0.427", "309.8", "65.2", "7.08", "0.948", False),
            ("LightGBM, test", "0.437", "274.2", "67.9", "7.00", "0.960", False),
            ("Naive 28 days, test", "0.687", "–", "–", "–", "–", True),
            ("Naive 16 days, test", "0.720", "–", "–", "–", "–", True),
        ]
        body = "".join(
            f'<tr class="{"base" if base else ""}"><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td><td>{f}</td></tr>'
            for a, b, c, d, e, f, base in rows
        )
        st.markdown(
            '<table class="tbl"><thead><tr><th></th><th>RMSLE</th><th>RMSE</th><th>MAE</th><th>Median AE</th><th>R²</th></tr></thead>'
            f"<tbody>{body}</tbody></table>",
            unsafe_allow_html=True,
        )

    gap()
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        section("Training setup")
        st.markdown(
            '<dl class="spec">'
            "<dt>Split</dt><dd>70% train, 15% validation, 15% test, in time order</dd>"
            "<dt>Target</dt><dd>log(1 + sales)</dd>"
            "<dt>Trees</dt><dd>60 leaves, learning rate 0.01</dd>"
            "<dt>Stopping</dt><dd>100 rounds, best at 4,368 of 8,000</dd>"
            "<dt>Shortest lag</dt><dd>16 days, matching the forecast horizon</dd>"
            "</dl>",
            unsafe_allow_html=True,
        )
    with c2:
        section("Reading the results")
        st.markdown(
            '<div class="prose">'
            "<p>Test error is within 3% of validation error, so tuning on the validation period did not inflate the result. "
            "Median absolute error is 7 units against a mean of 68: most predictions are close, and a few high-volume "
            "series account for the largest misses. R² on the original scale is driven by those large series, so "
            "judge low-volume products by RMSLE instead.</p>"
            "</div>",
            unsafe_allow_html=True,
        )