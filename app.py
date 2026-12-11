- ncies.
Your original universe.csv will remain unchanged.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import yfinance as yf

st.set_page_config(
    page_title="Buy or Sell your Stocks?",
    layout="wide"
)

st.title("Buy or Sell your Stocks?")


# ---------- 1. Load data ----------

@st.cache_data
def load_data():
    for candidate in ["universe (5).csv", "universe.csv"]:
        try:
            data = pd.read_csv(candidate)
            if "Ticker" in data.columns:
                data = data.rename(columns={"Ticker": "ticker"})
            data["ticker"] = data["ticker"].astype(str).str.strip()
            return data
        except Exception:
            continue
    return pd.DataFrame()


df = load_data()

if df.empty:
    st.error("Could not load universe (5).csv or universe.csv. Check that the file is in the repository.")
    st.stop()


# ---------- 2. FX & Measures ----------

def safe_div(a, b):
    b = b.where(b > 0)
    return a / b


@st.cache_data(ttl=86400)
def get_fx_to_usd(currencies):
    rates = {"USD": 1.0}
    needed = [c for c in sorted(set(currencies)) if pd.notna(c) and c != "USD"]
    for cur in needed:
        try:
            direct = yf.Ticker(f"{cur}USD=X").history(period="5d")["Close"].dropna()
            if not direct.empty:
                rates[cur] = float(direct.iloc[-1])
                continue
            inverse = yf.Ticker(f"USD{cur}=X").history(period="5d")["Close"].dropna()
            if not inverse.empty and float(inverse.iloc[-1]) > 0:
                rates[cur] = 1.0 / float(inverse.iloc[-1])
        except Exception:
            continue
    return rates


@st.cache_data(ttl=86400)
def get_reporting_currencies(tickers):
    cur_map = {}
    for t in sorted(set(tickers)):
        try:
            info = yf.Ticker(t).fast_info
            cur_map[t] = getattr(info, "currency", None) or "USD"
        except Exception:
            cur_map[t] = "USD"
    return cur_map


def add_measures(data, normalize_fx=False, max_yield=1.0):
    d = data.copy()

    ta = d["total_assets"]
    debt = d["total_debt"].fillna(0) if "total_debt" in d.columns else 0
    cash = d["cash"].fillna(0) if "cash" in d.columns else 0

    d["tev"] = d["market_cap"] + debt - cash
    d["GPA"] = safe_div(d["gross_profit"], ta)
    d["BM"] = safe_div(d["equity"], d["market_cap"])
    d["STA"] = safe_div(d["net_income"], ta) - safe_div(d["operating_cash_flow"], ta)

    noa = debt + d["equity"] - cash
    d["SNOA"] = safe_div(noa, d["total_assets_prev"])

    d["Altman_Z"] = (
        1.2 * safe_div(d["current_assets"] - d["current_liabilities"], ta)
        + 1.4 * safe_div(d["retained_earnings"], ta)
        + 3.3 * safe_div(d["ebit"], ta)
        + 0.6 * safe_div(d["market_cap"], d["total_liabilities"])
        + 1.0 * safe_div(d["revenue"], ta)
    )

    d["gp_tev"] = safe_div(d["gross_profit"], d["tev"])
    d["asset_growth"] = safe_div(
        d["total_assets"] - d["total_assets_prev"],
        d["total_assets_prev"]
    )

    valid_mc = d["market_cap"].where(d["market_cap"] > 0)
    ebit_adj = d["ebit"].astype(float).copy()

    if normalize_fx:
        cur_map = get_reporting_currencies(d["ticker"].dropna().tolist())
        d["reporting_currency"] = d["ticker"].map(cur_map).fillna("USD")
        fx_rates = get_fx_to_usd(d["reporting_currency"].tolist())
        d["fx_to_usd"] = d["reporting_currency"].map(fx_rates)
        has_fx = d["fx_to_usd"].notna()
        ebit_adj.loc[has_fx] = ebit_adj.loc[has_fx] * d.loc[has_fx, "fx_to_usd"]
    else:
        d["reporting_currency"] = "USD"
        d["fx_to_usd"] = 1.0

    d["ebit_adj"] = ebit_adj
    raw_ey = d["ebit_adj"] / valid_mc

    d["ey_outlier"] = raw_ey.abs() > max_yield
    d["ebit_mc_yield"] = raw_ey.where(~d["ey_outlier"])
    d["ebit_mc_yield_pct"] = d["ebit_mc_yield"] * 100

    for col in ["GPA", "BM", "STA", "SNOA", "gp_tev", "asset_growth", "ebit_mc_yield"]:
        d[col + "_pct"] = d[col].rank(pct=True) * 100

    return d


# ---------- 3. Sidebar filters ----------

st.sidebar.header("Filters")

base_sectors = sorted(df["sector"].dropna().unique()) if "sector" in df.columns else []
chosen = st.sidebar.multiselect("Sectors to include", base_sectors, default=base_sectors)

min_cap = st.sidebar.number_input("Minimum market cap ($ millions)", 0, 100000, 300, step=100)

st.sidebar.subheader("Valuation & Yield Controls")
min_ey_pct = st.sidebar.slider("Minimum Earnings Yield (%)", 0.0, 50.0, 0.0, step=0.5)
max_ey_pct = st.sidebar.slider("Max plausible Earnings Yield cap (%)", 25, 300, 100, step=25)
ey_top_n = st.sidebar.slider("Stocks shown in Earnings Yield chart", 5, 30, 15, step=5)
normalize_fx = st.sidebar.checkbox("Normalize non-USD EBIT via yfinance", value=False)

st.sidebar.subheader("SELL screen")
acc_cut = st.sidebar.slider("Accrual percentile at or above", 50, 99, 80)
z_cut = st.sidebar.slider("Altman Z below", 0.0, 4.0, 1.81, 0.01)
flags_needed = st.sidebar.slider("Red flags required (of 3)", 1, 3, 2)

st.sidebar.subheader("BUY screen")
w_gpa = st.sidebar.slider("Weight on profitability (vs value)", 0.0, 1.0, 0.5, 0.05)
n_buy = st.sidebar.slider("Number of BUY names", 5, 50, 20)

st.sidebar.subheader("Backtest (2020 onward)")
start_date = st.sidebar.date_input("Backtest start date", value=pd.to_datetime("2020-01-01"))
benchmark_ticker = st.sidebar.text_input("Benchmark ticker", value="SPY").strip().upper()

df = add_measures(df, normalize_fx=normalize_fx, max_yield=max_ey_pct / 100.0)

sector_mask = df["sector"].isin(chosen) if chosen else pd.Series(True, index=df.index)
screen = df[
    sector_mask
    & (df["market_cap"] >= min_cap * 1e6)
    & (df["ebit_mc_yield_pct"].fillna(-np.inf) >= min_ey_pct)
].copy()


# ---------- 4. SELL screen ----------

screen["flag_STA"] = screen["STA_pct"] >= acc_cut
screen["flag_SNOA"] = screen["SNOA_pct"] >= acc_cut
screen["flag_Z"] = screen["Altman_Z"] < z_cut
screen["red_flags"] = screen[["flag_STA", "flag_SNOA", "flag_Z"]].sum(axis=1)
sell = screen[screen["red_flags"] >= flags_needed].sort_values(["red_flags", "STA_pct"], ascending=False)


# ---------- 5. BUY screen ----------

buy_pool = screen[screen["red_flags"] == 0].dropna(subset=["GPA_pct", "BM_pct"]).copy()
buy_pool["buy_score"] = w_gpa * buy_pool["GPA_pct"] + (1 - w_gpa) * buy_pool["BM_pct"]
buy = buy_pool.sort_values("buy_score", ascending=False).head(n_buy)


# ---------- 6. Headline numbers ----------

c1, c2, c3 = st.columns(3)
c1.metric("Companies screened", len(screen))
c2.metric("SELL candidates", len(sell))
c3.metric("BUY candidates", len(buy))


# ---------- 7. Tables ----------

left, right = st.columns(2)
with left:
    st.subheader("SELL candidates")
    st.caption("Flagged for high accruals, high net operating assets, and/or distress")
    st.dataframe(
        sell[["ticker", "name", "sector", "red_flags", "STA", "SNOA", "Altman_Z"]].round(3),
        hide_index=True
    )
with right:
    st.subheader("BUY candidates")
    st.caption("Top combined rank on gross profitability and book-to-market, no red flags")
    st.dataframe(
        buy[["ticker", "name", "sector", "buy_score", "GPA", "BM", "ebit_mc_yield_pct"]].round(3),
        hide_index=True
    )


# ---------- 8. Chart: Where the candidates sit ----------

st.subheader("Where the candidates sit")
st.caption(
    "Accruals (STA) vs. financial distress (Altman Z). "
    "Lower Altman Z indicates higher distress risk; higher STA indicates lower cash backing of earnings."
)

plot = screen.dropna(subset=["STA", "Altman_Z"]).copy()
if not plot.empty:
    x_lo, x_hi = plot["STA"].quantile([0.01, 0.99])
    plot["STA_plot"] = plot["STA"].clip(x_lo, x_hi)
    plot["group"] = np.where(
        plot["ticker"].isin(sell["ticker"]), "SELL",
        np.where(plot["ticker"].isin(buy["ticker"]), "BUY", "Other")
    )
    order_map = {"Other": 0, "BUY": 1, "SELL": 2}
    plot["_z_order"] = plot["group"].map(order_map)
    plot = plot.sort_values("_z_order")

    fig = px.scatter(
        plot,
        x="STA_plot",
        y="Altman_Z",
        color="group",
        category_orders={"group": ["BUY", "SELL", "Other"]},
        hover_name="ticker",
        hover_data={"name": True, "sector": True, "STA": ":.3f", "Altman_Z": ":.2f", "STA_plot": False, "_z_order": False},
        color_discrete_map={"SELL": "#C4501F", "BUY": "#1F5F8B", "Other": "#D5DBE0"},
        labels={"STA_plot": "Accruals - STA (clipped at 1st/99th pct for display)", "Altman_Z": "Altman Z-Score", "group": "Signal"}
    )
    fig.update_traces(selector=dict(name="Other"), marker=dict(size=6, opacity=0.45))
    fig.update_traces(selector=dict(name="BUY"), marker=dict(size=9, opacity=0.9, line=dict(width=1, color="white")))
    fig.update_traces(selector=dict(name="SELL"), marker=dict(size=9, opacity=0.9, line=dict(width=1, color="white")))
    fig.add_hline(
        y=z_cut,
        line_dash="dash",
        line_color="#555555",
        annotation_text=f"Distress cutoff (Z = {z_cut:.2f})",
        annotation_position="top left"
    )
    fig.update_layout(
        template="plotly_white",
        height=450,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=50, b=40, l=40, r=20)
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------- 8.5 Chart: Earnings Yield (EBIT / Market Cap) ----------

st.subheader("Earnings Yield (EBIT / Market Cap)")
st.caption("Higher positive earnings yield signals lower market valuation relative to operating earnings (EBIT).")

ey_df = screen.dropna(subset=["ebit_mc_yield_pct", "market_cap"]).query("ebit_mc_yield_pct > 0").copy()
median_ey = df["ebit_mc_yield_pct"].dropna().median()
n_show = min(ey_top_n, len(ey_df))
ey_top = ey_df.sort_values("ebit_mc_yield_pct", ascending=False).head(n_show).sort_values("ebit_mc_yield_pct", ascending=True)

if not ey_top.empty:
    fig_ey = px.bar(
        ey_top,
        x="ebit_mc_yield_pct",
        y="ticker",
        orientation="h",
        text=ey_top["ebit_mc_yield_pct"].map(lambda v: f"{v:.1f}%"),
        hover_data={"name": True, "sector": True, "reporting_currency": True, "ebit_mc_yield_pct": ":.1f"},
        labels={"ebit_mc_yield_pct": "Earnings Yield (EBIT / Market Cap %)", "ticker": ""}
    )
    fig_ey.update_traces(marker_color="#1F5F8B", textposition="outside", cliponaxis=False)
    if pd.notna(median_ey):
        fig_ey.add_vline(
            x=median_ey,
            line_dash="dot",
            line_color="#444444",
            annotation_text=f"Median: {median_ey:.1f}%",
            annotation_position="top right"
        )
    x_max = max(ey_top["ebit_mc_yield_pct"].max() * 1.18, (median_ey or 0) * 1.25)
    fig_ey.update_layout(
        template="plotly_white",
        showlegend=False,
        height=max(360, n_show * 26 + 90),
        xaxis=dict(range=[0, x_max], showgrid=True, gridcolor="#EFEFEF"),
        yaxis=dict(showgrid=False),
        margin=dict(t=35, b=40, l=20, r=50)
    )
    st.plotly_chart(fig_ey, use_container_width=True)
else:
    st.info("No screened stocks have positive earnings yield under the current filters.")


# ---------- 8.6 Asset Growth Rate Visualization ----------

st.subheader("Total Asset Trend (Year-over-Year Growth)")
asset_plot = screen.dropna(subset=["asset_growth"]).copy()
if not asset_plot.empty:
    asset_plot["asset_growth_percent"] = asset_plot["asset_growth"] * 100
    asset_plot = asset_plot.sort_values(by="asset_growth_percent", ascending=False)
    top_growth = pd.concat([asset_plot.head(15), asset_plot.tail(15)])

    fig_assets = px.bar(
        top_growth,
        x="ticker",
        y="asset_growth_percent",
        color="asset_growth_percent",
        color_continuous_scale="RdYlGn",
        hover_name="name",
        labels={"asset_growth_percent": "Asset Growth Rate (%)", "ticker": "Ticker"},
        title="Year-over-Year Asset Expansion/Contraction (Top 15 and Bottom 15)"
    )
    st.plotly_chart(fig_assets, use_container_width=True)


# ---------- 8.7 Historical Backtest (2020 Onward) ----------

st.subheader("Historical Price Backtest (2020 Onward)")
st.caption(
    "Backtests equal-weighted baskets from yfinance adjusted close prices starting in 2020. "
    "Because the universe file holds a single snapshot rather than annual 2020-2026 fundamentals, "
    "current screen selections are evaluated over historical prices."
)

@st.cache_data(ttl=3600)
def fetch_prices(tickers, start_str):
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(tickers=tickers, start=start_str, auto_adjust=True, progress=False, threads=True)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"]
        else:
            closes = raw[["Close"]].rename(columns={"Close": tickers[0]})
        return closes.dropna(how="all")
    except Exception:
        return pd.DataFrame()

def compute_metrics(series):
    s = series.dropna()
    if len(s) < 2:
        return {"Total Return": np.nan, "CAGR": np.nan, "Max Drawdown": np.nan}
    total_ret = s.iloc[-1] / s.iloc[0] - 1
    days = (s.index[-1] - s.index[0]).days
    years = max(days / 365.25, 1 / 365.25)
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1
    peak = s.cummax()
    dd = (s - peak) / peak
    max_dd = dd.min()
    return {
        "Total Return": f"{total_ret * 100:.1f}%",
        "CAGR": f"{cagr * 100:.1f}%",
        "Max Drawdown": f"{max_dd * 100:.1f}%"
    }

buy_tickers = buy["ticker"].tolist()
sell_tickers = sell["ticker"].head(n_buy).tolist()
all_bt_tickers = sorted(set(buy_tickers + sell_tickers + ([benchmark_ticker] if benchmark_ticker else [])))

if buy_tickers:
    prices = fetch_prices(all_bt_tickers, str(start_date))
    if not prices.empty:
        daily_rets = prices.pct_change().dropna(how="all")
        bt_curves = pd.DataFrame(index=daily_rets.index)
        valid_buy = [t for t in buy_tickers if t in daily_rets.columns]
        if valid_buy:
            bt_curves["BUY Basket"] = (1 + daily_rets[valid_buy].mean(axis=1)).cumprod()
        valid_sell = [t for t in sell_tickers if t in daily_rets.columns]
        if valid_sell:
            bt_curves["SELL Basket"] = (1 + daily_rets[valid_sell].mean(axis=1)).cumprod()
        if benchmark_ticker and benchmark_ticker in daily_rets.columns:
            bt_curves[benchmark_ticker] = (1 + daily_rets[benchmark_ticker]).cumprod()
        bt_curves = bt_curves.dropna(how="all")
        if not bt_curves.empty:
            date_col = bt_curves.index.name or "Date"
            bt_plot = bt_curves.reset_index().melt(id_vars=date_col, var_name="Series", value_name="Growth of $1.00")
            fig_bt = px.line(
                bt_plot,
                x=date_col,
                y="Growth of $1.00",
                color="Series",
                title=f"Equal-Weighted Basket Performance from {start_date}"
            )
            st.plotly_chart(fig_bt, use_container_width=True)
            summary_rows = []
            for col in bt_curves.columns:
                m = compute_metrics(bt_curves[col])
                summary_rows.append({"Portfolio / Benchmark": col, **m})
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True)
    else:
        st.warning("Could not load historical price data from yfinance for the selected tickers.")
else:
    st.info("No BUY candidates available for backtesting under current filters.")


# ---------- 9. Company drill-down ----------

st.subheader("Company drill-down")
if not screen.empty:
    pick = st.selectbox("Choose a company", screen["ticker"].sort_values())
    row = screen[screen["ticker"] == pick].iloc[0]
    st.write("**" + str(row["name"]) + "** | " + str(row["sector"]) + " | " + str(row["industry"]))
    st.dataframe(
        pd.DataFrame({
            "Measure": ["GPA", "B/M", "EBIT / Market Cap", "STA", "Scaled NOA", "Altman Z", "GP/TEV Yield", "Asset Growth Rate", "Red flags"],
            "Value": [row["GPA"], row["BM"], row["ebit_mc_yield"], row["STA"], row["SNOA"], row["Altman_Z"], row["gp_tev"], row["asset_growth"], row["red_flags"]],
            "Percentile": [row["GPA_pct"], row["BM_pct"], row["ebit_mc_yield_pct"], row["STA_pct"], row["SNOA_pct"], None, row["gp_tev_pct"], row["asset_growth_pct"], None]
        }).round(2),
        hide_index=True
    )
else:
    st.warning("No companies match your current filters.")


# ---------- 10. Conclusions, Top-4 Allocation Pie Chart & Methodology ----------

st.subheader("Investment conclusions")

top_sell_row = sell.iloc[0] if not sell.empty else None
top_buy_row = buy.iloc[0] if not buy.empty else None

if top_sell_row is not None:
    ni_val = top_sell_row["net_income"] if pd.notna(top_sell_row["net_income"]) else 0.0
    ocf_val = top_sell_row["operating_cash_flow"] if pd.notna(top_sell_row["operating_cash_flow"]) else 0.0
    st.markdown(
        "**Top SELL (" + str(top_sell_row["ticker"]) + " - " + str(top_sell_row["name"]) + "):** "
        "Triggered " + str(int(top_sell_row["red_flags"])) + " red flags "
        "(STA pct: " + f"{top_sell_row['STA_pct']:.1f}%" + ", "
        "SNOA pct: " + f"{top_sell_row['SNOA_pct']:.1f}%" + ", "
        "Altman Z: " + f"{top_sell_row['Altman_Z']:.2f}" + "). "
        "Net income vs. operating cash flow (" + f"{ni_val:,.0f}" + " vs. " + f"{ocf_val:,.0f}" + ") "
        "highlights cash conversion / balance-sheet strain. What would make us wrong: rapid deleveraging, "
        "stronger cash flow conversion, or margin recovery."
    )
else:
    st.markdown("**Top SELL:** No companies meet the current SELL red-flag threshold.")

if top_buy_row is not None:
    st.markdown(
        "**Top BUY (" + str(top_buy_row["ticker"]) + " - " + str(top_buy_row["name"]) + "):** "
        "Ranks #1 on the combined screen (score: " + f"{top_buy_row['buy_score']:.1f}" + ") "
        "with zero red flags, pairing strong gross profitability (GPA: " + f"{top_buy_row['GPA']:.2f}" + ") "
        "and book-to-market value (B/M: " + f"{top_buy_row['BM']:.2f}" + "). "
        "What would make us wrong: competitive erosion, regulatory pressure, or deteriorating returns on capital."
    )
else:
    st.markdown("**Top BUY:** No companies meet the current BUY criteria.")

st.subheader("Top 4 BUY Allocation (100% Budget)")
top4_buy = buy.head(4).copy()
if not top4_buy.empty:
    score_sum = top4_buy["buy_score"].sum()
    if score_sum > 0:
        top4_buy["allocation_pct"] = (top4_buy["buy_score"] / score_sum) * 100.0
    else:
        top4_buy["allocation_pct"] = 100.0 / len(top4_buy)

    pie_col, tbl_col = st.columns([1.3, 1])
    with pie_col:
        fig_pie = px.pie(
            top4_buy,
            names="ticker",
            values="allocation_pct",
            hover_data={"name": True, "sector": True, "buy_score": ":.1f", "allocation_pct": ":.1f"},
            title="100% Budget Split Across Top 4 BUY Stocks (Score-Weighted)"
        )
        fig_pie.update_traces(textposition="inside", textinfo="label+percent")
        fig_pie.update_layout(template="plotly_white", height=400)
        st.plotly_chart(fig_pie, use_container_width=True)

    with tbl_col:
        st.dataframe(
            top4_buy[["ticker", "name", "buy_score", "allocation_pct"]].round({"buy_score": 1, "allocation_pct": 1}),
            hide_index=True,
            use_container_width=True
        )
else:
    st.info("Fewer than 1 BUY candidate available to build a Top 4 allocation chart.")

with st.expander("Methodology and formulas"):
    st.markdown("- **Data:** universe (5).csv (or universe.csv), paired with historical prices and FX rates from yfinance.")
    st.markdown("- **EBIT / Market Cap** = Operating Earnings (EBIT, optionally FX-adjusted) / Market Capitalization, with extreme outliers filtered above the user-selected cap.")
    st.markdown("- **GPA** = Gross Profit / Total Assets.")
    st.markdown("- **B/M** = Book Equity / Market Cap.")
    st.markdown("- **STA** = (Net Income - Operating Cash Flow) / Total Assets.")
    st.markdown("- **Scaled NOA** = (Total Debt + Equity - Cash) / Prior-Year Total Assets.")
    st.markdown("- **Altman Z** = 1.2*WC/TA + 1.4*RE/TA + 3.3*EBIT/TA + 0.6*MVE/TL + 1.0*Sales/TA.")
    st.markdown("- **GP/TEV** = Gross Profit / (Market Cap + Total Debt - Cash).")
    st.markdown("- **Asset Growth Rate** = (Current Assets - Prior-Year Assets) / Prior-Year Assets.")
    st.markdown("- Missing inputs stay missing; a firm with a missing measure cannot trigger that flag.")
