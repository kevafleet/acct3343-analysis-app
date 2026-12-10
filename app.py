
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
    data = pd.read_csv("universe.csv")

    if "Ticker" in data.columns:
        data = data.rename(columns={"Ticker": "ticker"})

    return data


df = load_data()


# ---------- 2. Measures ----------

def safe_div(a, b):
    b = b.where(b > 0)
    return a / b


def add_measures(data):
    d = data.copy()

    ta = d["total_assets"]

    debt = d["total_debt"].fillna(0)
    cash = d["cash"].fillna(0)

    d["tev"] = d["market_cap"] + debt - cash

    d["GPA"] = safe_div(d["gross_profit"], ta)
    d["BM"] = safe_div(d["equity"], d["market_cap"])

    d["STA"] = (
        safe_div(d["net_income"], ta)
        - safe_div(d["operating_cash_flow"], ta)
    )

    noa = debt + d["equity"] - cash

    d["SNOA"] = safe_div(
        noa,
        d["total_assets_prev"]
    )

    d["Altman_Z"] = (
        1.2 * safe_div(
            d["current_assets"] - d["current_liabilities"], ta
        )
        + 1.4 * safe_div(d["retained_earnings"], ta)
        + 3.3 * safe_div(d["ebit"], ta)
        + 0.6 * safe_div(
            d["market_cap"], d["total_liabilities"]
        )
        + 1.0 * safe_div(d["revenue"], ta)
    )

    d["gp_tev"] = safe_div(
        d["gross_profit"], d["tev"]
    )

    d["asset_growth"] = safe_div(
        d["total_assets"] - d["total_assets_prev"],
        d["total_assets_prev"]
    )

    for col in [
        "GPA",
        "BM",
        "STA",
        "SNOA",
        "gp_tev",
        "asset_growth"
    ]:
        d[col + "_pct"] = d[col].rank(pct=True) * 100

    return d


df = add_measures(df)


# ---------- 3. Sidebar filters ----------

st.sidebar.header("Filters")

sectors = sorted(df["sector"].dropna().unique())

chosen = st.sidebar.multiselect(
    "Sectors to include",
    sectors,
    default=sectors
)

min_cap = st.sidebar.number_input(
    "Minimum market cap ($ millions)",
    0,
    100000,
    300,
    step=100
)

st.sidebar.subheader("Gross Profit Yield Filter")

gp_yield_pct_min = st.sidebar.slider(
    "Minimum GP/TEV Percentile Rank",
    0, 100, 10
)

st.sidebar.subheader("SELL screen")

acc_cut = st.sidebar.slider(
    "Accrual percentile at or above",
    50, 99, 80
)

z_cut = st.sidebar.slider(
    "Altman Z below",
    0.0, 4.0, 1.81, 0.01
)

flags_needed = st.sidebar.slider(
    "Red flags required (of 3)",
    1, 3, 2
)

st.sidebar.subheader("BUY screen")

w_gpa = st.sidebar.slider(
    "Weight on profitability (vs value)",
    0.0, 1.0, 0.5, 0.05
)

n_buy = st.sidebar.slider(
    "Number of BUY names",
    5, 50, 20
)


screen = df[
    df["sector"].isin(chosen)
    & (df["market_cap"] >= min_cap * 1e6)
    & (df["gp_tev_pct"] >= gp_yield_pct_min)
].copy()


# ---------- 4. SELL screen ----------

screen["flag_STA"] = screen["STA_pct"] >= acc_cut
screen["flag_SNOA"] = screen["SNOA_pct"] >= acc_cut
screen["flag_Z"] = screen["Altman_Z"] < z_cut

screen["red_flags"] = screen[
    ["flag_STA", "flag_SNOA", "flag_Z"]
].sum(axis=1)

sell = (
    screen[screen["red_flags"] >= flags_needed]
    .sort_values(
        ["red_flags", "STA_pct"],
        ascending=False
    )
)


# ---------- 5. BUY screen ----------

buy_pool = (
    screen[screen["red_flags"] == 0]
    .dropna(subset=["GPA_pct", "BM_pct"])
    .copy()
)

buy_pool["buy_score"] = (
    w_gpa * buy_pool["GPA_pct"]
    + (1 - w_gpa) * buy_pool["BM_pct"]
)

buy = (
    buy_pool.sort_values(
        "buy_score",
        ascending=False
    ).head(n_buy)
)


# ---------- 6. Headline numbers ----------

c1, c2, c3 = st.columns(3)

c1.metric("Companies screened", len(screen))
c2.metric("SELL candidates", len(sell))
c3.metric("BUY candidates", len(buy))


# ---------- 7. Tables ----------

left, right = st.columns(2)

with left:
    st.subheader("SELL candidates")

    st.caption(
        "Flagged for high accruals, high net operating assets, and/or distress"
    )

    st.dataframe(
        sell[
            [
                "ticker", "name", "sector",
                "red_flags", "STA", "SNOA", "Altman_Z"
            ]
        ].round(3),
        hide_index=True
    )


with right:
    st.subheader("BUY candidates")

    st.caption(
        "Top combined rank on gross profitability and book-to-market, no red flags"
    )

    st.dataframe(
        buy[
            [
                "ticker", "name", "sector",
                "buy_score", "GPA", "BM"
            ]
        ].round(3),
        hide_index=True
    )


# ---------- 8. Chart ----------

st.subheader("Where the candidates sit")

plot = screen.dropna(
    subset=["STA", "Altman_Z"]
).copy()

plot["group"] = np.where(
    plot["ticker"].isin(sell["ticker"]),
    "SELL",
    np.where(
        plot["ticker"].isin(buy["ticker"]),
        "BUY",
        "Other"
    )
)

fig = px.scatter(
    plot,
    x="STA",
    y="Altman_Z",
    color="group",
    hover_name="ticker",
    color_discrete_map={
        "SELL": "#C4501F",
        "BUY": "#1F5F8B",
        "Other": "#C8C8C8"
    }
)

fig.add_hline(
    y=z_cut,
    line_dash="dash"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ---------- 8.5 Gross Profit Yield vs. Market Cap Chart ----------

st.subheader(
    "Gross Profit Yield (GP/TEV) vs. Market Capitalization"
)

gp_plot = screen.dropna(
    subset=["gp_tev", "market_cap"]
).copy()

gp_plot["gp_tev_percent"] = gp_plot["gp_tev"] * 100

fig_gp = px.scatter(
    gp_plot,
    x="market_cap",
    y="gp_tev_percent",
    color="sector",
    size=np.abs(gp_plot["gross_profit"]).fillna(1),
    hover_name="ticker",
    labels={
        "market_cap": "Market Capitalization ($)",
        "gp_tev_percent": "Gross Profit Yield (GP/TEV %)"
    },
    log_x=True,
    title="Gross Profit Yield Across Capitalizations (Log-scale x)"
)

st.plotly_chart(
    fig_gp,
    use_container_width=True
)


# ---------- 8.6 Asset Growth Rate Visualization ----------

st.subheader(
    "Total Asset Trend (Year-over-Year Growth)"
)

asset_plot = screen.dropna(
    subset=["asset_growth"]
).copy()

asset_plot["asset_growth_percent"] = (
    asset_plot["asset_growth"] * 100
)

asset_plot = asset_plot.sort_values(
    by="asset_growth_percent",
    ascending=False
)

top_growth = pd.concat([
    asset_plot.head(15),
    asset_plot.tail(15)
])

fig_assets = px.bar(
    top_growth,
    x="ticker",
    y="asset_growth_percent",
    color="asset_growth_percent",
    color_continuous_scale="RdYlGn",
    hover_name="name",
    labels={
        "asset_growth_percent": "Asset Growth Rate (%)",
        "ticker": "Ticker"
    },
    title="Year-over-Year Asset Expansion/Contraction (Top 15 and Bottom 15)"
)

st.plotly_chart(
    fig_assets,
    use_container_width=True
)


# ---------- 9. Company drill-down ----------

st.subheader("Company drill-down")

if not screen.empty:

    pick = st.selectbox(
        "Choose a company",
        screen["ticker"].sort_values()
    )

    row = screen[
        screen["ticker"] == pick
    ].iloc[0]

    st.write(
        f'**{row["name"]}** | {row["sector"]} | {row["industry"]}'
    )

    st.dataframe(
        pd.DataFrame({
            "Measure": [
                "GPA",
                "B/M",
                "STA",
                "Scaled NOA",
                "Altman Z",
                "GP/TEV Yield",
                "Asset Growth Rate",
                "Red flags"
            ],

            "Value": [
                row["GPA"],
                row["BM"],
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
                row["STA_pct"],
                row["SNOA_pct"],
                None,
                row["gp_tev_pct"],
                row["asset_growth_pct"],
                None
            ]
        }).round(2),
        hide_index=True
    )

else:
    st.warning("No companies match your current filters.")


# ---------- 10. Conclusions and methodology ----------

st.subheader("Investment conclusions")

st.markdown("""
**Top SELL:** *Write your case here - why the flags matter for this company,
what the cash flow statement shows, and what would make you wrong.*

**Top BUY:** *Write your case here.*
""")

with st.expander("Methodology and formulas"):

    st.markdown("""
    - **Data:** universe.csv, built in Colab with yfinance.
    - **GPA** = Gross Profit / Total Assets.
    - **B/M** = Book Equity / Market Cap.
    - **STA** = (Net Income - Operating Cash Flow) / Total Assets.
    - **Scaled NOA** = (Total Debt + Equity - Cash) / Prior-Year Total Assets.
    - **Altman Z** = 1.2*WC/TA + 1.4*RE/TA + 3.3*EBIT/TA + 0.6*MVE/TL + 1.0*Sales/TA.
    - **GP/TEV** = Gross Profit / (Market Cap + Total Debt - Cash).
    - **Asset Growth Rate** = (Current Assets - Prior-Year Assets) / Prior-Year Assets.
    - Missing inputs stay missing; a firm with a missing measure cannot trigger that flag.
    """)
