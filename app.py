
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import yfinance as yf


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="StockScreen Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("StockScreen Analytics")
st.caption(
    "Fundamental screening, valuation analysis, financial risk "
    "and historical price performance."
)


# ==========================================================
# 2. DATA LOADING AND VALIDATION
# ==========================================================

@st.cache_data
def load_data():

    for candidate in ["universe.csv", "universe (5).csv"]:

        try:
            data = pd.read_csv(candidate)

            # Standardize column names
            data.columns = (
                data.columns.astype(str)
                .str.strip()
                .str.lower()
            )

            # Required ticker column
            if "ticker" not in data.columns:
                continue

            data["ticker"] = (
                data["ticker"]
                .astype(str)
                .str.strip()
                .str.upper()
            )

            data = data[
                data["ticker"].notna()
                & (data["ticker"] != "")
                & (data["ticker"] != "NAN")
            ].copy()

            return data

        except Exception:
            continue

    return pd.DataFrame()


df = load_data()

if df.empty:
    st.error(
        "Could not load universe.csv or universe (5).csv. "
        "Make sure the CSV file is in the same repository as app.py."
    )
    st.stop()


# Required financial columns
required_columns = [
    "market_cap",
    "total_assets",
    "gross_profit",
    "equity",
    "net_income",
    "operating_cash_flow",
    "total_assets_prev",
    "current_assets",
    "current_liabilities",
    "retained_earnings",
    "ebit",
    "total_liabilities",
    "revenue"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        "Your universe.csv is missing required financial columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


# Optional columns
optional_columns = [
    "total_debt",
    "cash",
    "name",
    "sector",
    "industry"
]

for col in optional_columns:
    if col not in df.columns:

        if col in ["name", "sector", "industry"]:
            df[col] = "Unknown"
        else:
            df[col] = 0.0


# Convert financial columns to numeric
numeric_columns = list(set(required_columns + [
    "total_debt",
    "cash"
]))

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def safe_div(a, b):
    """
    Divide while excluding zero or negative denominators.
    """

    denominator = b.where(b > 0)

    return a / denominator


@st.cache_data(ttl=86400)
def get_fx_to_usd(currencies):

    rates = {"USD": 1.0}

    needed = [
        c for c in sorted(set(currencies))
        if pd.notna(c) and c != "USD"
    ]

    for cur in needed:

        try:

            direct = yf.Ticker(
                f"{cur}USD=X"
            ).history(period="5d")["Close"].dropna()

            if not direct.empty:

                rates[cur] = float(direct.iloc[-1])
                continue

            inverse = yf.Ticker(
                f"USD{cur}=X"
            ).history(period="5d")["Close"].dropna()

            if (
                not inverse.empty
                and float(inverse.iloc[-1]) > 0
            ):

                rates[cur] = 1.0 / float(inverse.iloc[-1])

        except Exception:
            continue

    return rates


@st.cache_data(ttl=86400)
def get_reporting_currencies(tickers):

    cur_map = {}

    for ticker in sorted(set(tickers)):

        try:

            info = yf.Ticker(ticker).fast_info

            currency = info.get("currency", "USD")

            cur_map[ticker] = currency or "USD"

        except Exception:

            cur_map[ticker] = "USD"

    return cur_map


# ==========================================================
# 4. FINANCIAL MEASURES
# ==========================================================

def add_measures(data, normalize_fx=False, max_yield=1.0):

    d = data.copy()

    ta = d["total_assets"]

    debt = d["total_debt"].fillna(0)
    cash = d["cash"].fillna(0)

    # Enterprise value
    d["tev"] = (
        d["market_cap"]
        + debt
        - cash
    )

    # Gross profitability
    d["GPA"] = safe_div(
        d["gross_profit"],
        ta
    )

    # Book-to-market
    d["BM"] = safe_div(
        d["equity"],
        d["market_cap"]
    )

    # Sloan accruals
    d["STA"] = (
        safe_div(d["net_income"], ta)
        - safe_div(d["operating_cash_flow"], ta)
    )

    # Scaled net operating assets
    noa = (
        debt
        + d["equity"]
        - cash
    )

    d["SNOA"] = safe_div(
        noa,
        d["total_assets_prev"]
    )

    # Altman Z-score
    d["Altman_Z"] = (
        1.2 * safe_div(
            d["current_assets"] - d["current_liabilities"],
            ta
        )
        + 1.4 * safe_div(
            d["retained_earnings"],
            ta
        )
        + 3.3 * safe_div(
            d["ebit"],
            ta
        )
        + 0.6 * safe_div(
            d["market_cap"],
            d["total_liabilities"]
        )
        + 1.0 * safe_div(
            d["revenue"],
            ta
        )
    )

    # Gross profit / enterprise value
    d["gp_tev"] = safe_div(
        d["gross_profit"],
        d["tev"]
    )

    # Asset growth
    d["asset_growth"] = safe_div(
        d["total_assets"] - d["total_assets_prev"],
        d["total_assets_prev"]
    )

    # ------------------------------------------------------
    # Conventional earnings yield
    # Net Income / Market Capitalization
    # ------------------------------------------------------

    valid_mc = d["market_cap"].where(
        d["market_cap"] > 0
    )

    d["earnings_yield"] = safe_div(
        d["net_income"],
        valid_mc
    )

    d["earnings_yield_pct"] = (
        d["earnings_yield"] * 100
    )

    # ------------------------------------------------------
    # Operating earnings yield
    # EBIT / Market Capitalization
    # ------------------------------------------------------

    ebit_adj = d["ebit"].astype(float).copy()

    if normalize_fx:

        cur_map = get_reporting_currencies(
            d["ticker"].dropna().tolist()
        )

        d["reporting_currency"] = (
            d["ticker"]
            .map(cur_map)
            .fillna("USD")
        )

        fx_rates = get_fx_to_usd(
            d["reporting_currency"].tolist()
        )

        d["fx_to_usd"] = (
            d["reporting_currency"]
            .map(fx_rates)
        )

        has_fx = d["fx_to_usd"].notna()

        ebit_adj.loc[has_fx] = (
            ebit_adj.loc[has_fx]
            * d.loc[has_fx, "fx_to_usd"]
        )

    else:

        d["reporting_currency"] = "USD"
        d["fx_to_usd"] = 1.0

    d["ebit_adj"] = ebit_adj

    d["ebit_mc_yield"] = safe_div(
        d["ebit_adj"],
        valid_mc
    )

    # Remove extreme EBIT yield outliers
    d["ey_outlier"] = (
        d["ebit_mc_yield"].abs() > max_yield
    )

    d.loc[
        d["ey_outlier"],
        "ebit_mc_yield"
    ] = np.nan

    d["ebit_mc_yield_pct"] = (
        d["ebit_mc_yield"] * 100
    )

    # Percentile rankings
    rank_columns = [
        "GPA",
        "BM",
        "STA",
        "SNOA",
        "gp_tev",
        "asset_growth",
        "earnings_yield"
    ]

    for col in rank_columns:

        d[col + "_pct"] = (
            d[col].rank(pct=True) * 100
        )

    return d


# ==========================================================
# 5. SIDEBAR CONTROLS
# ==========================================================

st.sidebar.title("Screening Controls")

st.sidebar.caption(
    "Adjust the filters to update the dashboard."
)


# ----------------------------------------------------------
# COMPANY UNIVERSE
# ----------------------------------------------------------

with st.sidebar.expander(
    "1. Company Universe",
    expanded=True
):

    base_sectors = sorted(
        df["sector"].dropna().unique().tolist()
    )

    chosen = st.multiselect(
        "Industries",
        options=base_sectors,
        default=base_sectors,
        help="Choose which industries to include."
    )

    min_cap = st.number_input(
        "Minimum Market Cap ($ millions)",
        min_value=0,
        max_value=1000000,
        value=300,
        step=100
    )


# ----------------------------------------------------------
# VALUATION
# ----------------------------------------------------------

with st.sidebar.expander(
    "2. Valuation Filters",
    expanded=True
):

    min_ey_pct = st.slider(
        "Minimum Earnings Yield (%)",
        min_value=-50.0,
        max_value=50.0,
        value=0.0,
        step=0.5,
        help="Net Income divided by Market Capitalization."
    )

    ey_top_n = st.slider(
        "Companies shown in Earnings Yield chart",
        min_value=5,
        max_value=30,
        value=15,
        step=5
    )

    max_ey_pct = st.slider(
        "Maximum EBIT Yield for display (%)",
        min_value=25,
        max_value=300,
        value=100,
        step=25,
        help="Excludes extreme EBIT / Market Cap observations."
    )

    normalize_fx = st.checkbox(
        "Convert EBIT to USD for operating yield",
        value=False
    )


# ----------------------------------------------------------
# SELL SCREEN
# ----------------------------------------------------------

with st.sidebar.expander(
    "3. Financial Risk / SELL Screen",
    expanded=False
):

    acc_cut = st.slider(
        "Accrual Percentile Threshold",
        min_value=50,
        max_value=99,
        value=80,
        help="Flags companies with relatively high accruals."
    )

    z_cut = st.slider(
        "Altman Z-Score Threshold",
        min_value=0.0,
        max_value=4.0,
        value=1.81,
        step=0.01
    )

    flags_needed = st.slider(
        "Red Flags Required",
        min_value=1,
        max_value=3,
        value=2
    )


# ----------------------------------------------------------
# BUY SCREEN
# ----------------------------------------------------------

with st.sidebar.expander(
    "4. BUY Screen / Portfolio",
    expanded=False
):

    w_gpa = st.slider(
        "Profitability Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="The remaining weight is assigned to book-to-market."
    )

    n_buy = st.slider(
        "Number of BUY Companies",
        min_value=5,
        max_value=50,
        value=20
    )


# ----------------------------------------------------------
# BACKTEST
# ----------------------------------------------------------

with st.sidebar.expander(
    "5. Historical Backtest",
    expanded=False
):

    start_date = st.date_input(
        "Backtest Start Date",
        value=pd.to_datetime("2020-01-01"),
        min_value=pd.to_datetime("2000-01-01"),
        max_value=pd.Timestamp.today().date()
    )

    benchmark_ticker = st.text_input(
        "Benchmark Ticker",
        value="SPY"
    ).strip().upper()

    show_sell_backtest = st.checkbox(
        "Include SELL basket",
        value=True
    )

    show_benchmark = st.checkbox(
        "Include benchmark",
        value=True
    )


# ==========================================================
# 6. APPLY FILTERS
# ==========================================================

df = add_measures(
    df,
    normalize_fx=normalize_fx,
    max_yield=max_ey_pct / 100.0
)

sector_mask = (
    df["sector"].isin(chosen)
    if chosen
    else pd.Series(False, index=df.index)
)

screen = df[
    sector_mask
    & (df["market_cap"] >= min_cap * 1e6)
    & (
        df["earnings_yield_pct"] >= min_ey_pct
    )
].copy()


# ==========================================================
# 7. SELL SCREEN
# ==========================================================

screen["flag_STA"] = (
    screen["STA_pct"] >= acc_cut
)

screen["flag_SNOA"] = (
    screen["SNOA_pct"] >= acc_cut
)

screen["flag_Z"] = (
    screen["Altman_Z"] < z_cut
)

screen["red_flags"] = (
    screen[
        ["flag_STA", "flag_SNOA", "flag_Z"]
    ]
    .sum(axis=1)
)

sell = (
    screen[
        screen["red_flags"] >= flags_needed
    ]
    .sort_values(
        ["red_flags", "STA_pct"],
        ascending=False
    )
)


# ==========================================================
# 8. BUY SCREEN
# ==========================================================

buy_pool = (
    screen[
        screen["red_flags"] == 0
    ]
    .dropna(
        subset=["GPA_pct", "BM_pct"]
    )
    .copy()
)

buy_pool["buy_score"] = (
    w_gpa * buy_pool["GPA_pct"]
    + (1 - w_gpa) * buy_pool["BM_pct"]
)

buy = (
    buy_pool
    .sort_values(
        "buy_score",
        ascending=False
    )
    .head(n_buy)
)


# ==========================================================
# 9. DASHBOARD TABS
# ==========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Valuation & Fundamentals",
    "Backtesting",
    "Company Analysis"
])


# ==========================================================
# TAB 1: OVERVIEW
# ==========================================================

with tab1:

    st.subheader("Screening Overview")

    median_yield = (
        screen["earnings_yield_pct"].median()
        if not screen.empty
        else np.nan
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Companies Screened",
        f"{len(screen):,}"
    )

    c2.metric(
        "BUY Candidates",
        f"{len(buy):,}"
    )

    c3.metric(
        "SELL Candidates",
        f"{len(sell):,}"
    )

    c4.metric(
        "Median Earnings Yield",
        (
            f"{median_yield:.2f}%"
            if pd.notna(median_yield)
            else "N/A"
        )
    )

    st.divider()

    # BUY and SELL tables
    left, right = st.columns(2)

    with left:

        st.subheader("SELL Candidates")

        st.caption(
            "Companies flagged for accrual concerns "
            "or potential financial distress."
        )

        if not sell.empty:

            st.dataframe(
                sell[
                    [
                        "ticker",
                        "name",
                        "sector",
                        "red_flags",
                        "STA",
                        "SNOA",
                        "Altman_Z"
                    ]
                ].round(3),
                hide_index=True,
                use_container_width=True
            )

        else:

            st.info(
                "No companies currently meet the SELL criteria."
            )

    with right:

        st.subheader("BUY Candidates")

        st.caption(
            "Top-ranked companies with strong gross "
            "profitability and book-to-market scores."
        )

        if not buy.empty:

            st.dataframe(
                buy[
                    [
                        "ticker",
                        "name",
                        "sector",
                        "buy_score",
                        "GPA",
                        "BM",
                        "earnings_yield_pct"
                    ]
                ].round(3),
                hide_index=True,
                use_container_width=True
            )

        else:

            st.info(
                "No companies currently meet the BUY criteria."
            )

    st.divider()

    # Investment conclusions
    st.subheader("Screening Conclusions")

    top_sell_row = (
        sell.iloc[0]
        if not sell.empty
        else None
    )

    top_buy_row = (
        buy.iloc[0]
        if not buy.empty
        else None
    )

    if top_sell_row is not None:

        st.markdown(
            f"**Top SELL: {top_sell_row['ticker']} "
            f"({top_sell_row['name']})**"
        )

        st.write(
            f"This company triggered "
            f"{int(top_sell_row['red_flags'])} red flags. "
            f"Its STA percentile is "
            f"{top_sell_row['STA_pct']:.1f}%, "
            f"SNOA percentile is "
            f"{top_sell_row['SNOA_pct']:.1f}%, "
            f"and Altman Z-score is "
            f"{top_sell_row['Altman_Z']:.2f}."
        )

    else:

        st.write(
            "No companies currently meet the SELL criteria."
        )

    if top_buy_row is not None:

        st.markdown(
            f"**Top BUY: {top_buy_row['ticker']} "
            f"({top_buy_row['name']})**"
        )

        st.write(
            f"This company ranks first on the combined "
            f"BUY screen, with a score of "
            f"{top_buy_row['buy_score']:.1f}. "
            f"GPA is {top_buy_row['GPA']:.2f}, "
            f"book-to-market is {top_buy_row['BM']:.2f}, "
            f"and earnings yield is "
            f"{top_buy_row['earnings_yield_pct']:.2f}%."
        )

    else:

        st.write(
            "No companies currently meet the BUY criteria."
        )

    # Top 4 allocation
    st.divider()

    st.subheader("Top 4 BUY Allocation")

    top4_buy = buy.head(4).copy()

    if not top4_buy.empty:

        score_sum = top4_buy["buy_score"].sum()

        if score_sum > 0:

            top4_buy["allocation_pct"] = (
                top4_buy["buy_score"] / score_sum
            ) * 100

        else:

            top4_buy["allocation_pct"] = (
                100 / len(top4_buy)
            )

        pie_col, table_col = st.columns([1.2, 1])

        with pie_col:

            fig_pie = px.pie(
                top4_buy,
                names="ticker",
                values="allocation_pct",
                hover_data=[
                    "name",
                    "sector",
                    "buy_score"
                ],
                title="Score-Weighted Allocation"
            )

            fig_pie.update_traces(
                textposition="inside",
                textinfo="label+percent"
            )

            fig_pie.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(
                fig_pie,
                use_container_width=True
            )

        with table_col:

            st.dataframe(
                top4_buy[
                    [
                        "ticker",
                        "name",
                        "buy_score",
                        "allocation_pct"
                    ]
                ].round(2),
                hide_index=True,
                use_container_width=True
            )

    else:

        st.info(
            "No BUY candidates are available for an allocation chart."
        )


# ==========================================================
# TAB 2: VALUATION AND FUNDAMENTALS
# ==========================================================

with tab2:

    st.subheader("Valuation & Financial Fundamentals")

    # ------------------------------------------------------
    # EARNINGS YIELD
    # ------------------------------------------------------

    st.markdown("### Earnings Yield")

    st.caption(
        "Earnings Yield = Net Income / Market Capitalization. "
        "Higher positive values indicate lower market valuation "
        "relative to reported net income."
    )

    ey_df = screen.dropna(
        subset=["earnings_yield_pct"]
    ).copy()

    ey_df = ey_df[
        ey_df["earnings_yield_pct"] > 0
    ]

    if not ey_df.empty:

        median_ey = ey_df["earnings_yield_pct"].median()

        ey_top = (
            ey_df
            .sort_values(
                "earnings_yield_pct",
                ascending=False
            )
            .head(ey_top_n)
            .sort_values(
                "earnings_yield_pct",
                ascending=True
            )
        )

        fig_ey = px.bar(
            ey_top,
            x="earnings_yield_pct",
            y="ticker",
            orientation="h",
            color="earnings_yield_pct",
            color_continuous_scale="Blues",
            hover_name="name",
            hover_data={
                "sector": True,
                "net_income": ":,.0f",
                "market_cap": ":,.0f",
                "earnings_yield_pct": ":.2f"
            },
            labels={
                "earnings_yield_pct": "Earnings Yield (%)",
                "ticker": "Company"
            }
        )

        fig_ey.add_vline(
            x=median_ey,
            line_dash="dash",
            line_color="#444444",
            annotation_text=f"Median: {median_ey:.2f}%"
        )

        fig_ey.update_layout(
            template="plotly_white",
            height=max(400, len(ey_top) * 30),
            coloraxis_showscale=False,
            showlegend=False,
            xaxis_title="Earnings Yield (%)",
            yaxis_title="",
            margin=dict(
                l=20,
                r=30,
                t=45,
                b=40
            )
        )

        st.plotly_chart(
            fig_ey,
            use_container_width=True
        )

    else:

        st.info(
            "No companies have positive earnings yield "
            "under the current filters."
        )

    st.divider()

    # ------------------------------------------------------
    # ACCRUALS VS ALTMAN Z
    # ------------------------------------------------------

    st.markdown("### Accruals vs. Financial Distress")

    st.caption(
        "Higher STA indicates weaker cash backing of earnings. "
        "Lower Altman Z indicates greater financial distress risk."
    )

    plot = screen.dropna(
        subset=["STA", "Altman_Z"]
    ).copy()

    if not plot.empty:

        x_lo, x_hi = plot["STA"].quantile(
            [0.01, 0.99]
        )

        plot["STA_plot"] = plot["STA"].clip(
            x_lo,
            x_hi
        )

        plot["group"] = np.where(
            plot["ticker"].isin(sell["ticker"]),
            "SELL",
            np.where(
                plot["ticker"].isin(buy["ticker"]),
                "BUY",
                "Other"
            )
        )

        order_map = {
            "Other": 0,
            "BUY": 1,
            "SELL": 2
        }

        plot["_z_order"] = (
            plot["group"].map(order_map)
        )

        plot = plot.sort_values("_z_order")

        fig_scatter = px.scatter(
            plot,
            x="STA_plot",
            y="Altman_Z",
            color="group",
            category_orders={
                "group": ["BUY", "SELL", "Other"]
            },
            hover_name="ticker",
            hover_data={
                "name": True,
                "sector": True,
                "STA": ":.3f",
                "Altman_Z": ":.2f",
                "STA_plot": False,
                "_z_order": False
            },
            color_discrete_map={
                "SELL": "#C4501F",
                "BUY": "#1F5F8B",
                "Other": "#D5DBE0"
            },
            labels={
                "STA_plot": "Accruals (STA)",
                "Altman_Z": "Altman Z-Score",
                "group": "Screen Result"
            }
        )

        fig_scatter.add_hline(
            y=z_cut,
            line_dash="dash",
            line_color="#555555",
            annotation_text=f"Z-Score Threshold: {z_cut:.2f}"
        )

        fig_scatter.update_layout(
            template="plotly_white",
            height=520,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            margin=dict(
                t=60,
                b=40,
                l=40,
                r=20
            )
        )

        st.plotly_chart(
            fig_scatter,
            use_container_width=True
        )

    else:

        st.info(
            "Not enough data to display the accruals and distress chart."
        )

    st.divider()

    # ------------------------------------------------------
    # ASSET GROWTH
    # ------------------------------------------------------

    st.markdown("### Asset Growth – Expansion vs. Contraction")

    st.caption(
        "Shows the companies with the highest and lowest "
        "year-over-year changes in total assets."
    )

    asset_plot = screen.dropna(
        subset=["asset_growth"]
    ).copy()

    if not asset_plot.empty:

        asset_plot["asset_growth_pct"] = (
            asset_plot["asset_growth"] * 100
        )

        top_growth = asset_plot.nlargest(
            10,
            "asset_growth_pct"
        )

        bottom_growth = asset_plot.nsmallest(
            10,
            "asset_growth_pct"
        )

        growth_chart = pd.concat(
            [
                top_growth,
                bottom_growth
            ]
        ).drop_duplicates(
            subset=["ticker"]
        )

        growth_chart = growth_chart.sort_values(
            "asset_growth_pct"
        )

        growth_chart["Growth Category"] = np.where(
            growth_chart["asset_growth_pct"] >= 0,
            "Asset Expansion",
            "Asset Contraction"
        )

        fig_growth = px.bar(
            growth_chart,
            x="asset_growth_pct",
            y="ticker",
            orientation="h",
            color="Growth Category",
            color_discrete_map={
                "Asset Expansion": "#27865C",
                "Asset Contraction": "#C4501F"
            },
            hover_name="name",
            hover_data={
                "sector": True,
                "asset_growth_pct": ":.2f"
            },
            labels={
                "asset_growth_pct": "Asset Growth (%)",
                "ticker": ""
            }
        )

        fig_growth.add_vline(
            x=0,
            line_color="#444444",
            line_width=1
        )

        fig_growth.update_layout(
            template="plotly_white",
            height=550,
            xaxis_title="Year-over-Year Asset Growth (%)",
            yaxis_title="",
            legend_title="",
            margin=dict(
                l=20,
                r=20,
                t=35,
                b=40
            )
        )

        st.plotly_chart(
            fig_growth,
            use_container_width=True
        )

    else:

        st.info(
            "Asset growth data is unavailable for the selected companies."
        )


# ==========================================================
# TAB 3: HISTORICAL PRICE BACKTEST
# ==========================================================

with tab3:

    st.subheader("Historical Price Performance")

    st.warning(
        "This section evaluates the historical prices of companies "
        "selected by today's fundamental screen. It does not recreate "
        "historical BUY/SELL selections and therefore is not a "
        "point-in-time fundamentals backtest."
    )

    st.caption(
        "Portfolios are equal-weighted using available daily returns. "
        "The selected start date controls the price-history period."
    )

    @st.cache_data(ttl=3600)
    def fetch_prices(tickers, start_str):

        if not tickers:
            return pd.DataFrame()

        try:

            raw = yf.download(
                tickers=list(tickers),
                start=start_str,
                auto_adjust=True,
                progress=False,
                threads=True
            )

            if raw is None or raw.empty:
                return pd.DataFrame()

            if isinstance(raw.columns, pd.MultiIndex):

                if "Close" not in raw.columns.get_level_values(0):
                    return pd.DataFrame()

                closes = raw["Close"]

            else:

                if "Close" not in raw.columns:
                    return pd.DataFrame()

                closes = raw[["Close"]].copy()

                if len(tickers) == 1:
                    closes.columns = [tickers[0]]

            return closes.dropna(how="all")

        except Exception:
            return pd.DataFrame()

    def compute_metrics(series):

        s = series.dropna()

        if len(s) < 2:

            return {
                "Total Return": "N/A",
                "CAGR": "N/A",
                "Max Drawdown": "N/A"
            }

        total_ret = (
            s.iloc[-1] / s.iloc[0]
        ) - 1

        days = (
            s.index[-1] - s.index[0]
        ).days

        years = max(
            days / 365.25,
            1 / 365.25
        )

        if s.iloc[0] <= 0 or s.iloc[-1] < 0:

            cagr = np.nan

        else:

            cagr = (
                s.iloc[-1] / s.iloc[0]
            ) ** (1 / years) - 1

        peak = s.cummax()

        drawdown = (
            s - peak
        ) / peak

        max_dd = drawdown.min()

        return {
            "Total Return": f"{total_ret * 100:.1f}%",
            "CAGR": (
                f"{cagr * 100:.1f}%"
                if pd.notna(cagr)
                else "N/A"
            ),
            "Max Drawdown": f"{max_dd * 100:.1f}%"
        }

    buy_tickers = buy["ticker"].tolist()

    sell_tickers = (
        sell["ticker"].head(n_buy).tolist()
        if show_sell_backtest
        else []
    )

    benchmark_list = (
        [benchmark_ticker]
        if show_benchmark and benchmark_ticker
        else []
    )

    all_bt_tickers = sorted(
        set(
            buy_tickers
            + sell_tickers
            + benchmark_list
        )
    )

    if buy_tickers and all_bt_tickers:

        prices = fetch_prices(
            tuple(all_bt_tickers),
            str(start_date)
        )

        if not prices.empty:

            daily_rets = prices.pct_change(
                fill_method=None
            ).dropna(how="all")

            bt_curves = pd.DataFrame(
                index=daily_rets.index
            )

            # BUY basket
            valid_buy = [
                t for t in buy_tickers
                if t in daily_rets.columns
            ]

            if valid_buy:

                bt_curves["BUY Basket"] = (
                    1 + daily_rets[valid_buy].mean(axis=1)
                ).cumprod()

            # SELL basket
            valid_sell = [
                t for t in sell_tickers
                if t in daily_rets.columns
            ]

            if valid_sell:

                bt_curves["SELL Basket"] = (
                    1 + daily_rets[valid_sell].mean(axis=1)
                ).cumprod()

            # Benchmark
            if (
                show_benchmark
                and benchmark_ticker in daily_rets.columns
            ):

                bt_curves[benchmark_ticker] = (
                    1 + daily_rets[benchmark_ticker]
                ).cumprod()

            bt_curves = bt_curves.dropna(
                how="all"
            )

            if not bt_curves.empty:

                bt_curves.index.name = "Date"

                bt_plot = (
                    bt_curves
                    .reset_index()
                    .melt(
                        id_vars="Date",
                        var_name="Portfolio",
                        value_name="Growth of $1"
                    )
                )

                fig_bt = px.line(
                    bt_plot,
                    x="Date",
                    y="Growth of $1",
                    color="Portfolio",
                    title=(
                        f"Portfolio Performance Since {start_date}"
                    )
                )

                fig_bt.update_layout(
                    template="plotly_white",
                    height=500,
                    xaxis_title="Date",
                    yaxis_title="Growth of $1.00",
                    hovermode="x unified",
                    legend_title=""
                )

                st.plotly_chart(
                    fig_bt,
                    use_container_width=True
                )

                # Performance statistics
                st.markdown("### Performance Summary")

                summary_rows = []

                for col in bt_curves.columns:

                    metrics = compute_metrics(
                        bt_curves[col]
                    )

                    summary_rows.append({
                        "Portfolio / Benchmark": col,
                        **metrics
                    })

                st.dataframe(
                    pd.DataFrame(summary_rows),
                    hide_index=True,
                    use_container_width=True
                )

                st.caption(
                    "CAGR is annualized growth. Maximum drawdown "
                    "measures the largest decline from a previous peak."
                )

            else:

                st.warning(
                    "No usable return series could be calculated."
                )

        else:

            st.warning(
                "Could not retrieve historical prices from yfinance. "
                "Check the ticker symbols or try again later."
            )

    else:

        st.info(
            "No BUY companies are available for the selected backtest."
        )


# ==========================================================
# TAB 4: COMPANY ANALYSIS
# ==========================================================

with tab4:

    st.subheader("Individual Company Analysis")

    if not screen.empty:

        pick = st.selectbox(
            "Select a company",
            options=sorted(
                screen["ticker"].unique()
            )
        )

        row = screen[
            screen["ticker"] == pick
        ].iloc[0]

        st.markdown(
            f"### {row['name']}"
        )

        st.caption(
            f"{row['ticker']} | {row['sector']} | {row['industry']}"
        )

        # Company headline metrics
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Market Cap",
            (
                f"${row['market_cap'] / 1e9:,.2f}B"
                if pd.notna(row["market_cap"])
                else "N/A"
            )
        )

        c2.metric(
            "Earnings Yield",
            (
                f"{row['earnings_yield_pct']:.2f}%"
                if pd.notna(row["earnings_yield_pct"])
                else "N/A"
            )
        )

        c3.metric(
            "Gross Profitability",
            (
                f"{row['GPA']:.3f}"
                if pd.notna(row["GPA"])
                else "N/A"
            )
        )

        c4.metric(
            "Altman Z-Score",
            (
                f"{row['Altman_Z']:.2f}"
                if pd.notna(row["Altman_Z"])
                else "N/A"
            )
        )

        st.divider()

        company_metrics = pd.DataFrame({

            "Measure": [
                "Gross Profitability (GPA)",
                "Book-to-Market (B/M)",
                "Earnings Yield",
                "EBIT / Market Cap",
                "Sloan Accruals (STA)",
                "Scaled Net Operating Assets (SNOA)",
                "Altman Z-Score",
                "Gross Profit / Enterprise Value",
                "Asset Growth",
                "Red Flags"
            ],

            "Value": [
                row["GPA"],
                row["BM"],
                row["earnings_yield_pct"],
                row["ebit_mc_yield_pct"],
                row["STA"],
                row["SNOA"],
                row["Altman_Z"],
                row["gp_tev"],
                row["asset_growth"],
                row["red_flags"]
            ],

            "Percentile": [
                row["GPA_pct"],
                row["BM_pct"],
                row["earnings_yield_pct_pct"],
                np.nan,
                row["STA_pct"],
                row["SNOA_pct"],
                np.nan,
                row["gp_tev_pct"],
                row["asset_growth_pct"],
                np.nan
            ]

        })

        st.markdown("### Financial Ratios and Rankings")

        st.dataframe(
            company_metrics.round(3),
            hide_index=True,
            use_container_width=True
        )

        st.markdown("### Financial Statement Information")

        financial_data = pd.DataFrame({

            "Financial Measure": [
                "Revenue",
                "Gross Profit",
                "Net Income",
                "EBIT",
                "Operating Cash Flow",
                "Total Assets",
                "Previous Total Assets",
                "Total Debt",
                "Cash",
                "Book Equity",
                "Market Capitalization"
            ],

            "Value": [
                row["revenue"],
                row["gross_profit"],
                row["net_income"],
                row["ebit"],
                row["operating_cash_flow"],
                row["total_assets"],
                row["total_assets_prev"],
                row["total_debt"],
                row["cash"],
                row["equity"],
                row["market_cap"]
            ]

        })

        st.dataframe(
            financial_data,
            hide_index=True,
            use_container_width=True
        )

    else:

        st.warning(
            "No companies match the current filters."
        )


# ==========================================================
# 10. METHODOLOGY
# ==========================================================

st.divider()

with st.expander("Methodology, Formulas and Limitations"):

    st.markdown("""
    ### Data

    - Company fundamentals are loaded from `universe.csv`.
    - Historical adjusted prices are retrieved through Yahoo Finance.
    - Financial statement values must use consistent units and currencies.
    
    ### Valuation Measures

    - **Earnings Yield** = Net Income / Market Capitalization.
    - **EBIT Yield** = EBIT / Market Capitalization.
    - **Book-to-Market** = Book Equity / Market Capitalization.
    - **GP/TEV** = Gross Profit / Enterprise Value.
    - **Enterprise Value** = Market Capitalization + Debt - Cash.

    ### Financial Quality Measures

    - **GPA** = Gross Profit / Total Assets.
    - **STA** = (Net Income - Operating Cash Flow) / Total Assets.
    - **SNOA** = (Debt + Equity - Cash) / Prior-Year Total Assets.
    - **Asset Growth** = (Current Assets - Prior-Year Assets) / Prior-Year Assets.

    ### Financial Risk

    - **Altman Z-Score** =
      1.2 × Working Capital / Total Assets
      + 1.4 × Retained Earnings / Total Assets
      + 3.3 × EBIT / Total Assets
      + 0.6 × Market Value of Equity / Total Liabilities
      + 1.0 × Revenue / Total Assets.

    ### BUY Methodology

    BUY candidates must have zero SELL flags.

    Their score is calculated as:

    **BUY Score** =
    Profitability Weight × GPA Percentile
    + (1 - Profitability Weight) × B/M Percentile.

    ### SELL Methodology

    A company can receive three flags:

    1. STA percentile at or above the selected threshold.
    2. SNOA percentile at or above the selected threshold.
    3. Altman Z-Score below the selected threshold.

    The required number of flags determines which companies appear
    in the SELL screen.

  
    """)
