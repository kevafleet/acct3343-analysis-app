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
def load_data(path="universe (5).csv"):
    try:
        data = pd.read_csv(path)
    except FileNotFoundError:
        data = pd.read_csv("universe.csv")

    if "Ticker" in data.columns:
        data = data.rename(columns={"Ticker": "ticker"})

    data["ticker"] = data["ticker"].astype(str).str.strip()
    return data


df = load_data()


# ---------- 2. FX & Measures ----------

def safe_div(a, b):
    b = b.where(b > 0)
    return a / b


@st.cache_data
def get_fx_to_usd(currencies):
    """Return multiplier to convert 1 unit of `currency` into USD."""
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


@st.cache_data
def get_reporting_currencies(tickers):
    """Fetch each ticker's financial reporting currency from yfinance."""
    cur_map = {}
    for t in sorted(set(tickers)):
        try:
            info = yf.Ticker(t).info
            cur_map[t] = info.get("financialCurrency") or info.get("currency") or "USD"
        except Exception:
            cur_map[t] = "USD"
    return cur_map


def add_measures(data, normalize_fx=True, max_yield=1.0):
    d = data.copy()

    ta = d["total_assets"]
    debt = d["total_debt"].fillna
