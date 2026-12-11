import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Buy or Sell your Stocks?", layout="wide", initial_sidebar_state="expanded")

BLUE, ORANGE, GREY, GREEN, RED = "#1F5F8B", "#C4501F", "#C9D1D8", "#2E8B57", "#C0392B"
REQUIRED = [
    "ticker", "name", "sector", "market_cap", "total_assets", "total_assets_prev", "gross_profit",
    "equity", "net_income", "operating_cash_flow", "current_assets", "current_liabilities",
    "retained_earnings", "ebit", "total_liabilities", "revenue",
]


def style(fig, height=420, legend_top=True):
    """One consistent look for every chart."""
    fig.update_layout(
        template="plotly_white", height=height, font=dict(size=13),
        margin=dict(t=50, b=40, l=40, r=30), hoverlabel=dict(font_size=13),
        title=dict(font=dict(size=16), x=0),
    )
    if legend_top:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None))
    fig.update_xaxes(showgrid=True, gridcolor="#EEF1F4", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EEF1F4", zeroline=False)
    return fig


# ---------------------------------------------------------------- Data
@st.cache_data
def load_data(file_bytes=None):
    sources = [io.BytesIO(file_bytes)] if file_bytes else ["universe (5).csv", "universe.csv"]
    for src in sources:
        try:
            data = pd.read_csv(src)
            data = data.rename(columns={"Ticker": "ticker"})
            data["ticker"] = data["ticker"].astype(str).str.strip()
            return data
        except Exception:
            continue
    return pd.DataFrame()


def safe_div(a, b):
    return a / b.where(b > 0)


@st.cache_data(ttl=86400)
def get_fx_to_usd(currencies):
    rates = {"USD": 1.0}
    for cur in sorted({c for c in currencies if pd.notna(c) and c != "USD"}):
        try:
            direct = yf.Ticker(f"{cur}USD=X").history(period="5d")["Close"].dropna()
            if not direct.empty:
                rates[cur] = float(direct.iloc[-1])
                continue
            inv = yf.Ticker(f"USD{cur}=X").history(period="5d")["Close"].dropna()
            if not inv.empty and float(inv.iloc[-1]) > 0:
                rates[cur] = 1.0 / float(inv.iloc[-1])
        except Exception:
            continue
    return rates


@st.cache_data(ttl=86400)
def get_reporting_currencies(tickers):
    out = {}
    for t in sorted(set(tickers)):
        try:
            out[t] = getattr(yf.Ticker(t).fast_info, "currency", None) or "USD"
        except Exception:
            out[t] = "USD"
    return out


def add_measures(data, normalize_fx, max_yield):
    d = data.copy()
    ta = d["total_assets"]
    debt = d["total_debt"].fillna(0) if "total_debt" in d.columns else 0
    cash = d["cash"].fillna(0) if "cash" in d.columns else 0

    d["tev"] = d["market_cap"] + debt - cash
    d["GPA"] = safe_div(d["gross_profit"], ta)
    d["BM"] = safe_div(d["equity"], d["market_cap"])
    d["STA"] = safe_div(d["net_income"], ta) - safe_div(d["operating_cash_flow"], ta)
    d["SNOA"] = safe_div(debt + d["equity"] - cash, d["total_assets_prev"])
    d["Altman_Z"] = (
        1.2 * safe_div(d["current_assets"] - d["current_liabilities"], ta)
        + 1.4 * safe_div(d["retained_earnings"], ta)
        + 3.3 * safe_div(d["ebit"], ta)
        + 0.6 * safe_div(d["market_cap"], d["total_liabilities"])
        + 1.0 * safe_div(d["revenue"], ta)
    )
    d["gp_tev"] = safe_div(d["gross_profit"], d["tev"])
    d["asset_growth"] = safe_div(d["total_assets"] - d["total_assets_prev"], d["total_assets_prev"])

    ebit_adj = d["ebit"].astype(float).copy()
    if normalize_fx:
        cur_map = get_reporting_currencies(d["ticker"].dropna().tolist())
        d["reporting_currency"] = d["ticker"].map(cur_map).fillna("USD")
        fx = get_fx_to_usd(d["reporting_currency"].tolist())
        d["fx_to_usd"] = d["reporting_currency"].map(fx)
        ok = d["fx_to_usd"].notna()
        ebit_adj.loc[ok] = ebit_adj.loc[ok] * d.loc[ok, "fx_to_usd"]
    else:
        d["reporting_currency"] = "USD"
        d["fx_to_usd"] = 1.0

    d["ebit_adj"] = ebit_adj
    raw_ey = d["ebit_adj"] / d["market_cap"].where(d["market_cap"] > 0)
    d["ey_outlier"] = raw_ey.abs() > max_yield
    d["ebit_mc_yield"] = raw_ey.where(~d["ey_outlier"])
    d["ebit_mc_yield_pct"] = d["ebit_mc_yield"] * 100
    return d


def add_ranks(d):
    d = d.copy()
    for col in ["GPA", "BM", "STA", "SNOA", "gp_tev", "asset_growth", "ebit_mc_yield"]:
        d[col + "_pct"] = d[col].rank(pct=True) * 100
    return d


# ---------------------------------------------------------------- Sidebar
def reset_filters():
    for k in [k for k in st.session_state if k.startswith("f_")]:
        del st.session_state[k]


st.title("Buy or Sell your Stocks?")

with st.sidebar:
    st.header("Controls")
    st.button("Reset all filters", on_click=reset_filters, use_container_width=True)
    upload = st.file_uploader("Optional: upload your own universe CSV", type="csv", key="f_upload")

df_raw = load_data(upload.getvalue() if upload else None)
if df_raw.empty:
    st.error("Could not load universe (5).csv or universe.csv. Add the file to the repo or upload one in the sidebar.")
    st.stop()
missing = [c for c in REQUIRED if c not in df_raw.columns]
if missing:
    st.error(f"The data file is missing required columns: {', '.join(missing)}")
    st.stop()

sectors = sorted(df_raw["sector"].dropna().unique())

with st.sidebar:
    with st.expander("1 · Universe", expanded=True):
        chosen = st.multiselect("Sectors", sectors, default=sectors, key="f_sectors")
        c1, c2 = st.columns(2)
        min_cap = c1.number_input("Min cap ($M)", 0, 1_000_000, 300, step=100, key="f_mincap")
        max_cap = c2.number_input("Max cap ($M, 0 = none)", 0, 10_000_000, 0, step=1000, key="f_maxcap")
        search = st.text_input("Search ticker or name", key="f_search").strip()
        rank_scope = st.radio(
            "Compute percentiles across", ["Full universe", "Filtered companies"], key="f_scope",
            help="Full universe keeps ranks stable as you filter. Filtered ranks companies only against what is left.",
        )

    with st.expander("2 · Valuation & yield", expanded=False):
        min_ey = st.slider("Minimum earnings yield (%)", 0.0, 50.0, 0.0, 0.5, key="f_miney",
                           help="At 0 nothing is filtered, including companies with missing EBIT.")
        ey_cap = st.slider("Outlier cap on earnings yield (%)", 25, 300, 100, 25, key="f_eycap")
        normalize_fx = st.checkbox("Convert non-USD EBIT to USD (yfinance)", value=False, key="f_fx")

    with st.expander("3 · SELL screen", expanded=True):
        acc_cut = st.slider("Accrual / NOA percentile at or above", 50, 99, 80, key="f_acc")
        z_cut = st.slider("Altman Z below", 0.0, 4.0, 1.81, 0.01, key="f_z",
                          help="Below 1.81 is the classic distress zone; above 2.99 is safe.")
        flags_needed = st.slider("Red flags required (of 3)", 1, 3, 2, key="f_flags")

    with st.expander("4 · BUY screen", expanded=True):
        w_gpa = st.slider("Weight on profitability (vs. value)", 0.0, 1.0, 0.5, 0.05, key="f_wgpa")
        n_buy = st.slider("Number of BUY names", 5, 50, 20, key="f_nbuy")
        max_flags_buy = st.selectbox("Allow up to N red flags in BUY pool", [0, 1], key="f_maxflags")

    with st.expander("5 · Backtest", expanded=False):
        start_date = st.date_input("Start date", value=pd.to_datetime("2020-01-01"),
                                   min_value=pd.to_datetime("2010-01-01"), key="f_start")
        benchmark = st.text_input("Benchmark ticker", value="SPY", key="f_bench").strip().upper()
        log_scale = st.checkbox("Log scale", value=False, key="f_log")

    with st.expander("6 · Chart display", expanded=False):
        ey_top_n = st.slider("Stocks in earnings-yield chart", 5, 30, 15, 5, key="f_eyn")
        asset_n = st.slider("Stocks per side in asset-growth chart", 5, 25, 10, 5, key="f_assetn")
        show_other = st.checkbox("Show unflagged companies in scatter", value=True, key="f_other")

# ---------------------------------------------------------------- Screening
df = add_measures(df_raw, normalize_fx, ey_cap / 100.0)
if rank_scope == "Full universe":
    df = add_ranks(df)

mask = df["sector"].isin(chosen) if chosen else pd.Series(True, index=df.index)
mask &= df["market_cap"] >= min_cap * 1e6
if max_cap > 0:
    mask &= df["market_cap"] <= max_cap * 1e6
if min_ey > 0:
    mask &= df["ebit_mc_yield_pct"].fillna(-np.inf) >= min_ey
if search:
    mask &= df["ticker"].str.contains(search, case=False, na=False) | df["name"].astype(str).str.contains(search, case=False, na=False)
screen = df[mask].copy()
if rank_scope != "Full universe":
    screen = add_ranks(screen)

screen["flag_STA"] = screen["STA_pct"] >= acc_cut
screen["flag_SNOA"] = screen["SNOA_pct"] >= acc_cut
screen["flag_Z"] = screen["Altman_Z"] < z_cut
screen["red_flags"] = screen[["flag_STA", "flag_SNOA", "flag_Z"]].sum(axis=1)
sell = screen[screen["red_flags"] >= flags_needed].sort_values(["red_flags", "STA_pct"], ascending=False)

buy_pool = screen[screen["red_flags"] <= max_flags_buy].dropna(subset=["GPA_pct", "BM_pct"]).copy()
buy_pool["buy_score"] = w_gpa * buy_pool["GPA_pct"] + (1 - w_gpa) * buy_pool["BM_pct"]
buy = buy_pool.sort_values("buy_score", ascending=False).head(n_buy)

# ---------------------------------------------------------------- Headline
m1, m2, m3, m4 = st.columns(4)
m1.metric("In universe", f"{len(df_raw):,}")
m2.metric("Screened", f"{len(screen):,}")
m3.metric("SELL candidates", f"{len(sell):,}")
m4.metric("BUY candidates", f"{len(buy):,}")

if screen.empty:
    st.warning("No companies match your current filters. Loosen the Universe or Valuation filters in the sidebar.")
    st.stop()

tab_lists, tab_charts, tab_bt, tab_drill, tab_concl = st.tabs(
    ["Candidates", "Charts", "Backtest", "Company drill-down", "Conclusions"]
)

# ---------------------------------------------------------------- Tab: Candidates
with tab_lists:
    cfg = {
        "red_flags": st.column_config.NumberColumn("Flags", format="%d"),
        "STA": st.column_config.NumberColumn("STA", format="%.3f"),
        "SNOA": st.column_config.NumberColumn("SNOA", format="%.2f"),
        "Altman_Z": st.column_config.NumberColumn("Altman Z", format="%.2f"),
        "buy_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
        "GPA": st.column_config.NumberColumn("GPA", format="%.3f"),
        "BM": st.column_config.NumberColumn("B/M", format="%.2f"),
        "ebit_mc_yield_pct": st.column_config.NumberColumn("EBIT yield %", format="%.1f"),
    }
    left, right = st.columns(2)
    with left:
        st.subheader("SELL candidates")
        st.caption("High accruals, high net operating assets, and/or distress")
        sell_cols = ["ticker", "name", "sector", "red_flags", "STA", "SNOA", "Altman_Z"]
        st.dataframe(sell[sell_cols], hide_index=True, column_config=cfg, height=420, use_container_width=True)
        st.download_button("Download SELL list (CSV)", sell[sell_cols].to_csv(index=False).encode(),
                           "sell_candidates.csv", "text/csv")
    with right:
        st.subheader("BUY candidates")
        st.caption("Top combined rank on gross profitability and book-to-market")
        buy_cols = ["ticker", "name", "sector", "buy_score", "GPA", "BM", "ebit_mc_yield_pct"]
        st.dataframe(buy[buy_cols], hide_index=True, column_config=cfg, height=420, use_container_width=True)
        st.download_button("Download BUY list (CSV)", buy[buy_cols].to_csv(index=False).encode(),
                           "buy_candidates.csv", "text/csv")

# ---------------------------------------------------------------- Tab: Charts
with tab_charts:
    # --- Scatter
    st.subheader("Where the candidates sit")
    st.caption("Accruals (STA) vs. distress (Altman Z). Right = lower cash backing of earnings; below the dashed line = distress risk.")
    plot = screen.dropna(subset=["STA", "Altman_Z"]).copy()
    plot["group"] = np.where(plot["ticker"].isin(sell["ticker"]), "SELL",
                             np.where(plot["ticker"].isin(buy["ticker"]), "BUY", "Other"))
    if not show_other:
        plot = plot[plot["group"] != "Other"]
    if not plot.empty:
        xlo, xhi = plot["STA"].quantile([0.01, 0.99])
        ylo, yhi = plot["Altman_Z"].quantile([0.01, 0.99])
        plot["STA_plot"] = plot["STA"].clip(xlo, xhi)
        plot["Z_plot"] = plot["Altman_Z"].clip(ylo, yhi)
        plot["_o"] = plot["group"].map({"Other": 0, "BUY": 1, "SELL": 2})
        plot = plot.sort_values("_o")
        fig = px.scatter(
            plot, x="STA_plot", y="Z_plot", color="group", hover_name="ticker",
            category_orders={"group": ["BUY", "SELL", "Other"]},
            color_discrete_map={"BUY": BLUE, "SELL": ORANGE, "Other": GREY},
            hover_data={"name": True, "sector": True, "STA": ":.3f", "Altman_Z": ":.2f",
                        "STA_plot": False, "Z_plot": False, "group": False, "_o": False},
            labels={"STA_plot": "Accruals (STA)", "Z_plot": "Altman Z"},
        )
        fig.update_traces(selector=dict(name="Other"), marker=dict(size=6, opacity=0.4))
        for g in ("BUY", "SELL"):
            fig.update_traces(selector=dict(name=g), marker=dict(size=10, opacity=0.9, line=dict(width=1, color="white")))
        fig.add_hline(y=z_cut, line_dash="dash", line_color="#555",
                      annotation_text=f"Distress cutoff Z = {z_cut:.2f}", annotation_position="bottom right")
        st.plotly_chart(style(fig, 460), use_container_width=True)
        st.caption("Axes are clipped at the 1st/99th percentile for readability; hover shows true values.")

    col_a, col_b = st.columns(2)

    # --- Earnings yield
    with col_a:
        st.subheader("Earnings yield (EBIT / market cap)")
        ey_df = screen.dropna(subset=["ebit_mc_yield_pct"]).query("ebit_mc_yield_pct > 0")
        median_ey = df["ebit_mc_yield_pct"].dropna().median()
        if not ey_df.empty:
            top = ey_df.nlargest(min(ey_top_n, len(ey_df)), "ebit_mc_yield_pct").sort_values("ebit_mc_yield_pct")
            fig_ey = px.bar(
                top, x="ebit_mc_yield_pct", y="ticker", orientation="h",
                text=top["ebit_mc_yield_pct"].map(lambda v: f"{v:.1f}%"),
                hover_data={"name": True, "sector": True, "ebit_mc_yield_pct": ":.1f"},
                labels={"ebit_mc_yield_pct": "Earnings yield (%)", "ticker": ""},
            )
            fig_ey.update_traces(marker_color=BLUE, textposition="outside", cliponaxis=False)
            if pd.notna(median_ey):
                fig_ey.add_vline(x=median_ey, line_dash="dot", line_color="#444",
                                 annotation_text=f"Universe median {median_ey:.1f}%", annotation_position="bottom right")
            fig_ey.update_xaxes(range=[0, max(top["ebit_mc_yield_pct"].max() * 1.2, (median_ey or 0) * 1.3)])
            fig_ey.update_yaxes(showgrid=False)
            st.plotly_chart(style(fig_ey, max(380, len(top) * 28 + 100), legend_top=False), use_container_width=True)
        else:
            st.info("No screened stocks have a positive earnings yield under the current filters.")

    # --- Asset growth
    with col_b:
        st.subheader("Asset growth (YoY)")
        ag = screen.dropna(subset=["asset_growth"]).copy()
        if not ag.empty:
            ag["pct"] = ag["asset_growth"] * 100
            ag = ag.sort_values("pct", ascending=False)
            sel = pd.concat([ag.head(asset_n), ag.tail(asset_n)]).drop_duplicates("ticker").sort_values("pct")
            sel["Direction"] = np.where(sel["pct"] >= 0, "Expansion", "Contraction")
            fig_ag = px.bar(
                sel, x="pct", y="ticker", orientation="h", color="Direction",
                color_discrete_map={"Expansion": GREEN, "Contraction": RED},
                hover_name="name", hover_data={"pct": ":.1f", "Direction": False, "ticker": False},
                labels={"pct": "Asset growth (%)", "ticker": ""},
            )
            fig_ag.update_yaxes(showgrid=False)
            st.plotly_chart(style(fig_ag, max(380, len(sel) * 24 + 100)), use_container_width=True)
        else:
            st.info("No asset growth data under the current filters.")

# ---------------------------------------------------------------- Tab: Backtest
@st.cache_data(ttl=3600)
def fetch_prices(tickers, start_str):
    if not tickers:
        return pd.DataFrame()
    try:
        raw = yf.download(list(tickers), start=start_str, auto_adjust=True, progress=False, threads=True)
        if raw is None or raw.empty:
            return pd.DataFrame()
        closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})
        return closes.dropna(how="all")
    except Exception:
        return pd.DataFrame()


def metrics(curve):
    s = curve.dropna()
    if len(s) < 2:
        return dict.fromkeys(["Total return", "CAGR", "Volatility", "Max drawdown"], np.nan)
    years = max((s.index[-1] - s.index[0]).days / 365.25, 1 / 365.25)
    r = s.pct_change().dropna()
    return {
        "Total return": (s.iloc[-1] / s.iloc[0] - 1) * 100,
        "CAGR": ((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1) * 100,
        "Volatility": r.std() * np.sqrt(252) * 100,
        "Max drawdown": ((s - s.cummax()) / s.cummax()).min() * 100,
    }


with tab_bt:
    st.subheader("Historical price backtest")
    st.caption("Equal-weighted baskets of today's BUY and SELL picks, run over historical adjusted prices. "
               "This is not a point-in-time test: the picks use the current fundamentals snapshot.")
    buy_t = buy["ticker"].tolist()
    sell_t = sell["ticker"].head(n_buy).tolist()
    all_t = tuple(sorted(set(buy_t + sell_t + ([benchmark] if benchmark else []))))
    if not buy_t:
        st.info("No BUY candidates available for backtesting under current filters.")
    else:
        prices = fetch_prices(all_t, str(start_date))
        if prices.empty:
            st.warning("Could not load historical price data from yfinance for the selected tickers.")
        else:
            rets = prices.pct_change(fill_method=None).iloc[1:]
            curves = pd.DataFrame(index=rets.index)
            vb = [t for t in buy_t if t in rets.columns]
            vs = [t for t in sell_t if t in rets.columns]
            if vb:
                curves["BUY basket"] = (1 + rets[vb].mean(axis=1).fillna(0)).cumprod()
            if vs:
                curves["SELL basket"] = (1 + rets[vs].mean(axis=1).fillna(0)).cumprod()
            if benchmark and benchmark in rets.columns:
                curves[benchmark] = (1 + rets[benchmark].fillna(0)).cumprod()
            curves = curves.dropna(how="all")
            if curves.empty:
                st.warning("No usable price series returned.")
            else:
                st.caption(f"{len(vb)} of {len(buy_t)} BUY tickers and {len(vs)} of {len(sell_t)} SELL tickers returned prices.")
                long = curves.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Growth of $1")
                fig_bt = px.line(long, x="Date", y="Growth of $1", color="Series",
                                 color_discrete_map={"BUY basket": BLUE, "SELL basket": ORANGE, benchmark: "#777777"})
                fig_bt.update_yaxes(type="log" if log_scale else "linear")
                st.plotly_chart(style(fig_bt, 440), use_container_width=True)

                dd = (curves / curves.cummax() - 1) * 100
                dd_long = dd.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Drawdown (%)")
                fig_dd = px.line(dd_long, x="Date", y="Drawdown (%)", color="Series",
                                 color_discrete_map={"BUY basket": BLUE, "SELL basket": ORANGE, benchmark: "#777777"})
                st.plotly_chart(style(fig_dd, 280), use_container_width=True)

                tbl = pd.DataFrame({c: metrics(curves[c]) for c in curves.columns}).T.reset_index(names="Portfolio")
                st.dataframe(
                    tbl, hide_index=True, use_container_width=True,
                    column_config={c: st.column_config.NumberColumn(c, format="%.1f%%")
                                   for c in ["Total return", "CAGR", "Volatility", "Max drawdown"]},
                )

# ---------------------------------------------------------------- Tab: Drill-down
with tab_drill:
    st.subheader("Company drill-down")
    pick = st.selectbox("Choose a company", screen["ticker"].sort_values(), key="f_pick")
    row = screen[screen["ticker"] == pick].iloc[0]
    st.markdown(f"**{row['name']}** | {row['sector']}" + (f" | {row['industry']}" if "industry" in row.index else ""))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Red flags", int(row["red_flags"]))
    k2.metric("Altman Z", f"{row['Altman_Z']:.2f}" if pd.notna(row["Altman_Z"]) else "n/a")
    k3.metric("GPA", f"{row['GPA']:.3f}" if pd.notna(row["GPA"]) else "n/a")
    k4.metric("EBIT / market cap", f"{row['ebit_mc_yield_pct']:.1f}%" if pd.notna(row["ebit_mc_yield_pct"]) else "n/a")
    st.dataframe(
        pd.DataFrame({
            "Measure": ["GPA", "B/M", "EBIT / Market Cap", "STA", "Scaled NOA", "Altman Z", "GP/TEV", "Asset growth"],
            "Value": [row["GPA"], row["BM"], row["ebit_mc_yield"], row["STA"], row["SNOA"], row["Altman_Z"], row["gp_tev"], row["asset_growth"]],
            "Percentile": [row["GPA_pct"], row["BM_pct"], row["ebit_mc_yield_pct"], row["STA_pct"], row["SNOA_pct"], None, row["gp_tev_pct"], row["asset_growth_pct"]],
        }),
        hide_index=True, use_container_width=True,
        column_config={
            "Value": st.column_config.NumberColumn(format="%.3f"),
            "Percentile": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
        },
    )

# ---------------------------------------------------------------- Tab: Conclusions
with tab_concl:
    st.subheader("Investment conclusions")
    if not sell.empty:
        t = sell.iloc[0]
        ni = t["net_income"] if pd.notna(t["net_income"]) else 0.0
        ocf = t["operating_cash_flow"] if pd.notna(t["operating_cash_flow"]) else 0.0
        st.markdown(
            f"**Top SELL ({t['ticker']} - {t['name']}):** triggered {int(t['red_flags'])} red flags "
            f"(STA pct {t['STA_pct']:.1f}%, SNOA pct {t['SNOA_pct']:.1f}%, Altman Z {t['Altman_Z']:.2f}). "
            f"Net income vs. operating cash flow ({ni:,.0f} vs. {ocf:,.0f}) points to weak cash conversion or balance-sheet strain. "
            "What would make us wrong: rapid deleveraging, stronger cash conversion, or margin recovery."
        )
    else:
        st.markdown("**Top SELL:** No companies meet the current SELL red-flag threshold.")
    if not buy.empty:
        t = buy.iloc[0]
        st.markdown(
            f"**Top BUY ({t['ticker']} - {t['name']}):** ranks #1 on the combined screen (score {t['buy_score']:.1f}) "
            f"with {int(t['red_flags'])} red flags, pairing gross profitability (GPA {t['GPA']:.2f}) with book-to-market value (B/M {t['BM']:.2f}). "
            "What would make us wrong: competitive erosion, regulatory pressure, or deteriorating returns on capital."
        )
    else:
        st.markdown("**Top BUY:** No companies meet the current BUY criteria.")

    st.subheader("Top 4 BUY allocation")
    top4 = buy.head(4).copy()
    if not top4.empty:
        s = top4["buy_score"].sum()
        top4["allocation_pct"] = top4["buy_score"] / s * 100 if s > 0 else 100 / len(top4)
        pie_col, tbl_col = st.columns([1.3, 1])
        with pie_col:
            fig_pie = px.pie(top4, names="ticker", values="allocation_pct", hole=0.5,
                             color_discrete_sequence=[BLUE, "#4F8FB8", "#8DB9D6", "#C5DCEB"],
                             hover_data={"name": True, "buy_score": ":.1f", "allocation_pct": ":.1f"})
            fig_pie.update_traces(textposition="inside", textinfo="label+percent")
            st.plotly_chart(style(fig_pie, 380, legend_top=False), use_container_width=True)
        with tbl_col:
            st.dataframe(
                top4[["ticker", "name", "buy_score", "allocation_pct"]], hide_index=True, use_container_width=True,
                column_config={
                    "buy_score": st.column_config.NumberColumn("Score", format="%.1f"),
                    "allocation_pct": st.column_config.NumberColumn("Allocation %", format="%.1f"),
                },
            )
    else:
        st.info("No BUY candidates available to build an allocation.")

    with st.expander("Methodology and formulas"):
        st.markdown(
            "- **Data:** universe CSV plus historical prices and FX rates from yfinance.\n"
            "- **EBIT / Market Cap** = EBIT (optionally FX-adjusted) / market cap; values above the outlier cap are dropped.\n"
            "- **GPA** = Gross Profit / Total Assets.\n"
            "- **B/M** = Book Equity / Market Cap.\n"
            "- **STA** = (Net Income - Operating Cash Flow) / Total Assets.\n"
            "- **Scaled NOA** = (Total Debt + Equity - Cash) / Prior-Year Total Assets.\n"
            "- **Altman Z** = 1.2*WC/TA + 1.4*RE/TA + 3.3*EBIT/TA + 0.6*MVE/TL + 1.0*Sales/TA.\n"
            "- **GP/TEV** = Gross Profit / (Market Cap + Total Debt - Cash).\n"
            "- **Asset growth** = (Total Assets - Prior-Year Assets) / Prior-Year Assets.\n"
            "- Missing inputs stay missing; a firm with a missing measure cannot trigger that flag."
        )
