# app.py — Risk-Based Best Diversified Portfolio Dashboard
# Run:  streamlit run app.py

import io, zipfile, datetime as dt
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------
# ---------- SETTINGS ----------
# ------------------------------
APP_TITLE = "Risk-Based Best Diversified Portfolio Dashboard"
TRADING_DAYS = 252  # for annualization
MAX_YEARS = 20      # cap the look-back window

# Objective → default key metrics mapping
OBJECTIVE_MAP: Dict[str, List[str]] = {
    "Absolute Return (Total Return Maximization)": ["Sharpe", "Sortino", "CVaR"],
    "Alpha Generation (Benchmark Outperformance)": ["Beta", "Sharpe", "Sortino", "RSI"],
    "Downside Protection (Tail-Risk Management)": ["Max Drawdown", "CVaR", "Volatility"],
    "Volatility Targeting (Stable Risk Exposure)": ["Volatility", "Beta", "Sharpe"],
    "Momentum & Trend Following": ["RSI", "Sharpe", "Sortino", "Beta"],
    "Income / Yield Optimization": ["CVaR", "Max Drawdown", "Sharpe", "Sortino", "Beta"],
    "Diversification & Low Correlation": ["Beta", "Volatility", "CVaR"],
    "Sustainability / ESG-Adjusted Efficiency": ["Sharpe", "Sortino", "CVaR", "Max Drawdown"],
}

# Suggested threshold "keys" (guides, editable by user)
SUGGESTED_THRESHOLDS = {
    "Sharpe": 1.0,
    "Sortino": 1.2,
    "Max Drawdown": 0.15,     # 15%
    "CVaR": 0.10,             # 10% (95% daily tail loss, annualized to taste)
    "Volatility": 0.20,       # 20% annualized
    "Beta": 1.0,              # <= 1 for defensive; =1 neutral
    "RSI": 70,                # example: use <=30 oversold or >=70 overbought
}

# Direction: True = higher is better; False = lower is better; "custom" = depends
METRIC_DIRECTION = {
    "Sharpe": True,
    "Sortino": True,
    "Max Drawdown": False,
    "CVaR": False,
    "Volatility": False,
    "Beta": "custom",   # user chooses ≤ or ≥
    "RSI": "custom",    # user chooses band/≥/≤
}

# ------------------------------
# --------- UTILITIES ----------
# ------------------------------
def read_zip_to_prices(upload: io.BytesIO) -> Dict[str, pd.Series]:
    """Accepts a ZIP with CSVs. Each CSV must have columns: Date, Price."""
    result = {}
    with zipfile.ZipFile(upload) as z:
        for info in z.infolist():
            if info.filename.lower().endswith(".csv"):
                with z.open(info) as f:
                    df = pd.read_csv(f)
                # try flexible column detection
                cols = {c.lower(): c for c in df.columns}
                date_col = cols.get("date")
                price_col = cols.get("price") or cols.get("close") or cols.get("adj close")
                if not date_col or not price_col:
                    continue
                s = pd.Series(
                    df[price_col].values,
                    index=pd.to_datetime(df[date_col], errors="coerce"),
                    name=info.filename.split("/")[-1].replace(".csv", "")
                )
                # normalize index (drop NaT), dedupe by last occurrence
                s = s[~s.index.isna()]
                s.index = s.index.tz_localize(None).normalize()
                s = s[~s.index.duplicated(keep="last")].sort_index()
                result[s.name] = s
    return result

def trim_to_last_n_years(prices: Dict[str, pd.Series], n_years: int = MAX_YEARS) -> Dict[str, pd.Series]:
    if not prices:
        return prices
    latest = max(s.index.max() for s in prices.values())
    cutoff = latest - pd.DateOffset(years=n_years)
    return {k: v[v.index >= cutoff] for k, v in prices.items()}

def align_prices(prices: Dict[str, pd.Series], inner: bool = True) -> pd.DataFrame:
    if not prices:
        return pd.DataFrame()
    how = "inner" if inner else "outer"
    df = pd.concat(prices.values(), axis=1, join=how)
    df = df.sort_index().ffill()  # ensure continuity BEFORE pct_change; avoids FutureWarning
    return df

def daily_returns(prices_df: pd.DataFrame) -> pd.DataFrame:
    rets = prices_df.pct_change(fill_method=None)   # explicit to silence pandas future warning
    return rets.dropna(how="all")

def annualize_ret_std(rets: pd.Series) -> Tuple[float, float]:
    mu_d = rets.mean()
    sd_d = rets.std()
    mu_a = (1 + mu_d) ** TRADING_DAYS - 1
    sd_a = sd_d * np.sqrt(TRADING_DAYS)
    return mu_a, sd_a

def downside_std(rets: pd.Series, rf_daily: float) -> float:
    downside = rets - rf_daily
    downside = downside[downside < 0]
    return downside.std()

def max_drawdown_from_prices(price: pd.Series) -> float:
    running_max = price.cummax()
    drawdown = (running_max - price) / running_max
    return float(drawdown.max())

def empirical_cvar(rets: pd.Series, alpha: float = 0.95) -> float:
    """Return CVaR as a positive loss (e.g., 0.10 = 10% tail loss) on daily scale."""
    if rets.empty:
        return np.nan
    # losses
    losses = -rets.dropna()
    var = losses.quantile(alpha)  # VaR at alpha on loss distribution
    tail = losses[losses >= var]
    return float(tail.mean())

def rsi(price: pd.Series, window: int = 14) -> float:
    delta = price.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = -delta.clip(upper=0).rolling(window=window).mean()
    rs = gain.iloc[-1] / (loss.iloc[-1] if loss.iloc[-1] != 0 else np.nan)
    return float(100 - (100 / (1 + rs))) if pd.notna(rs) else np.nan

def beta_vs(pr: pd.Series, mr: pd.Series) -> float:
    valid = pr.dropna().index.intersection(mr.dropna().index)
    x = pr.loc[valid] - pr.loc[valid].mean()
    y = mr.loc[valid] - mr.loc[valid].mean()
    denom = (y**2).sum()
    return float((x*y).sum() / denom) if denom != 0 else np.nan

def compute_all_metrics(prices_df: pd.DataFrame, benchmark: str, rf_pct: float) -> pd.DataFrame:
    rf_daily = (1 + rf_pct) ** (1/TRADING_DAYS) - 1
    rets = daily_returns(prices_df)
    bench_ret = rets[benchmark]

    rows = []
    for col in prices_df.columns:
        p = prices_df[col]
        r = rets[col].dropna()

        ann_ret, ann_vol = annualize_ret_std(r)
        sharpe = (r.mean() - rf_daily) / (r.std() + 1e-12) * np.sqrt(TRADING_DAYS)
        dstd = downside_std(r, rf_daily)
        sortino = ((r.mean() - rf_daily) / (dstd + 1e-12)) * np.sqrt(TRADING_DAYS)
        mdd = max_drawdown_from_prices(p)
        cvar = empirical_cvar(r, alpha=0.95) * np.sqrt(TRADING_DAYS)  # scale to annual-ish units
        beta = beta_vs(r, bench_ret) if col != benchmark else 1.0
        rsi14 = rsi(p, window=14)

        rows.append({
            "Fund": col,
            "Ann Return": ann_ret,
            "Volatility": ann_vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Max Drawdown": mdd,
            "CVaR": cvar,
            f"Beta vs {benchmark}": beta,
            "RSI(14)": rsi14
        })
    df = pd.DataFrame(rows).set_index("Fund")
    # friendly rounding
    return df

def apply_thresholds(df: pd.DataFrame, keys: Dict[str, Tuple[str, float]], benchmark: str) -> pd.DataFrame:
    """keys: metric -> (op, value) where op in {'>=','<=','between'}."""
    mask = pd.Series(True, index=df.index)
    for metric, (op, val) in keys.items():
        # normalize metric column name for beta
        col = metric if metric not in ("Beta",) else f"Beta vs {benchmark}"
        if col not in df.columns: 
            continue
        if op == ">=":
            mask &= (df[col] >= val)
        elif op == "<=":
            mask &= (df[col] <= val)
        elif op == "between":
            lo, hi = val if isinstance(val, tuple) else (None, None)
            if lo is not None:
                mask &= (df[col] >= lo)
            if hi is not None:
                mask &= (df[col] <= hi)
    return df[mask]

def plain_recommendation(filtered: pd.DataFrame, objective: str, benchmark: str) -> str:
    if filtered.empty:
        return f"No funds met the thresholds for '{objective}'. Consider relaxing one or two constraints, or widening the date range."
    # pick top by Sharpe if available, else lowest CVaR
    if "Sharpe" in filtered.columns:
        top = filtered.sort_values("Sharpe", ascending=False).head(3)
        best = top.index[0]
        why = "highest Sharpe (risk-adjusted return)"
    else:
        top = filtered.sort_values("CVaR", ascending=True).head(3)
        best = top.index[0]
        why = "lowest CVaR (tail-risk)"
    note = f"Top candidates: {', '.join(top.index.tolist())}. Best: **{best}** due to {why}. "
    deff = f"For diversification, blend 2–3 of the shortlisted funds with low pairwise beta vs {benchmark}."
    return note + deff

# ------------------------------
# ------------- UI -------------
# ------------------------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption("Upload a ZIP of CSVs (columns: Date, Price). The app aligns dates, computes risk metrics, screens by thresholds, and suggests a diversified shortlist for Plaza.")

with st.expander("📎 Data requirements & tips", expanded=False):
    st.markdown("""
    - **Input**: A single **.zip** containing multiple **.csv** files.  
    - Each CSV must have columns **Date** and **Price** (case-insensitive).  
    - The app aligns common dates across funds and forward-fills small gaps.  
    - Analysis window is capped at **20 years** (most recent).  
    """)

up = st.file_uploader("Upload ZIP with fund CSVs", type=["zip"])

if up is None:
    st.stop()

fund_series = read_zip_to_prices(up)
fund_series = trim_to_last_n_years(fund_series, MAX_YEARS)

if not fund_series:
    st.error("No valid CSVs found. Ensure each file has 'Date' and 'Price' columns.")
    st.stop()

prices_df = align_prices(fund_series, inner=True)

st.success(f"Loaded {prices_df.shape[1]} funds | {prices_df.index.min().date()} → {prices_df.index.max().date()} | {len(prices_df):,} rows")

left, right = st.columns([2,1])
with left:
    st.subheader("Price Preview")
    st.dataframe(prices_df.tail(10))

with right:
    benchmark = st.selectbox("Choose Benchmark (for Beta)", options=list(prices_df.columns))
    rf_pct = st.slider("Risk-free rate (annual, %)", min_value=0.0, max_value=10.0, value=2.0, step=0.10) / 100.0

st.markdown("---")
st.subheader("🎯 Objective & Key Metrics")

objective = st.selectbox("Select investor objective", options=list(OBJECTIVE_MAP.keys()))
mapped = OBJECTIVE_MAP[objective]
st.write("**Auto-mapped key metrics:** ", ", ".join(mapped))

st.markdown("#### Suggested Keys (editable)")
th_cols = st.columns(len(mapped))
thresholds = {}
for i, m in enumerate(mapped):
    with th_cols[i]:
        default = SUGGESTED_THRESHOLDS.get(m, 0.0)
        direction = METRIC_DIRECTION.get(m, True)

        if m == "RSI":
            mode = st.radio(f"{m} rule", ["≥", "≤", "between 30–70"], index=2, horizontal=True, key=f"op_{m}")
            if mode == "≥":
                val = st.number_input(f"{m} min", value=float(default), step=1.0, key=f"val_{m}")
                thresholds[m] = (">=", val)
            elif mode == "≤":
                val = st.number_input(f"{m} max", value=30.0, step=1.0, key=f"val2_{m}")
                thresholds[m] = ("<=", val)
            else:
                thresholds[m] = ("between", (30.0, 70.0))
        elif m == "Beta":
            mode = st.radio(f"{m} rule", ["≤", "≥"], index=0, horizontal=True, key=f"op_{m}")
            val = st.number_input(f"{m} threshold", value=float(default), step=0.05, key=f"val_{m}")
            thresholds[m] = (mode, val)
        else:
            if direction is True:
                val = st.number_input(f"{m} ≥", value=float(default), step=0.05, key=f"val_{m}")
                thresholds[m] = (">=", val)
            else:
                val = st.number_input(f"{m} ≤", value=float(default), step=0.01, key=f"val_{m}")
                thresholds[m] = ("<=", val)

st.markdown("---")
if st.button("▶️ Run Analysis"):
    with st.spinner("Computing metrics..."):
        metrics = compute_all_metrics(prices_df, benchmark, rf_pct)

        # Screening: apply only to mapped metrics
        key_rules = {}
        for k, (op, val) in thresholds.items():
            key_rules[k] = (op, val)
        screened = apply_thresholds(metrics, key_rules, benchmark)

    st.subheader("Results (All Funds)")
    st.dataframe(metrics.style.format({
        "Ann Return": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}",
        "Sortino": "{:.2f}", "Max Drawdown": "{:.2%}", "CVaR": "{:.2%}",
        f"Beta vs {benchmark}": "{:.2f}", "RSI(14)": "{:.1f}"
    }))

    st.subheader("Screened by Key Metrics")
    st.dataframe(screened.style.format({
        "Ann Return": "{:.2%}", "Volatility": "{:.2%}", "Sharpe": "{:.2f}",
        "Sortino": "{:.2f}", "Max Drawdown": "{:.2%}", "CVaR": "{:.2%}",
        f"Beta vs {benchmark}": "{:.2f}", "RSI(14)": "{:.1f}"
    }))

    # --- Charts ---
    st.markdown("### 📊 Comparison Charts")

    # 1) Bar chart for one selected metric (or Sharpe by default)
    primary_metric = st.selectbox(
        "Primary chart metric",
        options=["Sharpe", "Sortino", "Ann Return", "Volatility", "Max Drawdown", "CVaR", f"Beta vs {benchmark}", "RSI(14)"],
        index=0
    )
    fig1 = px.bar(metrics.reset_index(), x="Fund", y=primary_metric, title=f"{primary_metric} by Fund")
    st.plotly_chart(fig1, use_container_width=True)

    # 2) Cumulative return lines
    st.markdown("#### Cumulative Returns (normalized to 100)")
    norm = prices_df / prices_df.iloc[0] * 100
    fig2 = go.Figure()
    for c in norm.columns:
        fig2.add_trace(go.Scatter(x=norm.index, y=norm[c], mode="lines", name=c))
    fig2.update_layout(legend=dict(orientation="h"), yaxis_title="Index (100 = start)")
    st.plotly_chart(fig2, use_container_width=True)

    # 3) RSI charts (separate) for screened (or top 5 by Sharpe)
    st.markdown("#### RSI(14) – separate charts")
    candidates = screened.index.tolist() if not screened.empty else metrics.sort_values("Sharpe", ascending=False).head(5).index.tolist()
    rsi_tabs = st.tabs(candidates)
    for tab, name in zip(rsi_tabs, candidates):
        with tab:
            p = prices_df[name]
            rsi_series = p.diff().rename("Δ")
            # compute rolling RSI series (for plotting)
            delta = p.diff()
            gains = delta.clip(lower=0).rolling(14).mean()
            losses = -delta.clip(upper=0).rolling(14).mean()
            rs = gains / losses.replace(0, np.nan)
            rsi_plot = 100 - 100 / (1 + rs)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rsi_plot.index, y=rsi_plot, mode="lines", name="RSI(14)"))
            fig.add_hline(y=70, line_dash="dash")
            fig.add_hline(y=30, line_dash="dash")
            fig.update_layout(title=f"{name} — RSI(14)")
            st.plotly_chart(fig, use_container_width=True)

    # --- Interpretation / Recommendation ---
    st.markdown("### 🧠 Interpretation & Recommendation")
    st.write(plain_recommendation(screened, objective, benchmark))

    # Download results
    st.download_button(
        "Download metrics as CSV",
        data=metrics.to_csv().encode("utf-8"),
        file_name="risk_metrics.csv",
        mime="text/csv"
    )
