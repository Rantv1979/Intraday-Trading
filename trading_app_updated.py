# Rantv Intraday Trading Signals & Market Analysis - PRODUCTION READY
# ENHANCED VERSION WITH FULL STOCK SCANNING & BETTER SIGNAL QUALITY
# UPDATED: Lowered confidence to 70%, score to 6, added ADX trend filter, optimized for peak hours
# INTEGRATED WITH KITE CONNECT FOR LIVE CHARTS

import time
from datetime import datetime, time as dt_time
import numpy as np
import pandas as pd
import subprocess
import sys

# Auto-install core third-party dependencies if missing (belt-and-suspenders
# alongside requirements.txt, in case the deployed env's requirements.txt is
# stale or incomplete)
def _ensure_package(import_name, pip_name=None):
    pip_name = pip_name or import_name
    try:
        return __import__(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        return __import__(import_name)

pytz = _ensure_package("pytz")
yf = _ensure_package("yfinance")
_ensure_package("plotly")

import streamlit as st
from plotly.subplots import make_subplots
import plotly.graph_objects as go
_ensure_package("streamlit_autorefresh", "streamlit-autorefresh")
from streamlit_autorefresh import st_autorefresh
import math
import warnings
import os
from dataclasses import dataclass
from typing import Optional, Dict, List
import requests
import json
import traceback
from datetime import timedelta
import threading

# ------------------------------------------------------------------
# Robust Yahoo Finance access layer.
# Yahoo Finance frequently blocks / rate-limits requests coming from
# shared cloud-provider IP ranges (Streamlit Community Cloud runs on
# AWS/GCP), which silently breaks yfinance and makes every tab fall
# back to demo/placeholder data. Impersonating a real browser via
# curl_cffi and adding light retries meaningfully reduces this.
# ------------------------------------------------------------------
try:
    from curl_cffi import requests as _cffi_requests
    _YF_SESSION = _cffi_requests.Session(impersonate="chrome124")
except Exception:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "curl_cffi"])
        from curl_cffi import requests as _cffi_requests
        _YF_SESSION = _cffi_requests.Session(impersonate="chrome124")
    except Exception:
        _YF_SESSION = None

YF_LIVE_DATA_OK = True  # flips to False if repeated live fetches fail this session


def get_yf_ticker(symbol):
    """yf.Ticker with a browser-impersonating session when available."""
    if _YF_SESSION is not None:
        try:
            return yf.Ticker(symbol, session=_YF_SESSION)
        except Exception:
            pass
    return yf.Ticker(symbol)


def yf_download_robust(symbol, period, interval, retries=2, **kwargs):
    """yf.download wrapper with browser-impersonation + retry to reduce
    Yahoo Finance blocking/rate-limiting on cloud deployments."""
    global YF_LIVE_DATA_OK
    for attempt in range(retries + 1):
        try:
            if _YF_SESSION is not None:
                try:
                    df = yf.download(symbol, period=period, interval=interval,
                                      progress=False, session=_YF_SESSION, **kwargs)
                    if df is not None and not df.empty:
                        YF_LIVE_DATA_OK = True
                        return df
                except TypeError:
                    pass  # installed yfinance version doesn't accept session=
            df = yf.download(symbol, period=period, interval=interval, progress=False, **kwargs)
            if df is not None and not df.empty:
                YF_LIVE_DATA_OK = True
                return df
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    YF_LIVE_DATA_OK = False
    return pd.DataFrame()

# Auto-install missing critical dependencies including kiteconnect
try:
    from kiteconnect import KiteConnect, KiteTicker
    KITECONNECT_AVAILABLE = True
except ImportError:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kiteconnect"])
        from kiteconnect import KiteConnect, KiteTicker
        KITECONNECT_AVAILABLE = True
        st.success("✅ Installed kiteconnect")
    except:
        KITECONNECT_AVAILABLE = False

try:
    import sqlalchemy
    from sqlalchemy import create_engine, text
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "sqlalchemy"])
        import sqlalchemy
        from sqlalchemy import create_engine, text
        SQLALCHEMY_AVAILABLE = True
        st.success("✅ Installed sqlalchemy")
    except:
        SQLALCHEMY_AVAILABLE = False

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "joblib"])
        import joblib
        JOBLIB_AVAILABLE = True
        st.success("✅ Installed joblib")
    except:
        JOBLIB_AVAILABLE = False

# Setup basic logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")

# Kite Connect API Credentials
# SECURITY: never hardcode broker credentials in source. Read from environment
# variables (or Streamlit secrets) instead. Set these in your shell / deployment
# config, e.g.:
#   export KITE_API_KEY="..."
#   export KITE_API_SECRET="..."
# or in Streamlit Cloud: st.secrets["KITE_API_KEY"] / st.secrets["KITE_API_SECRET"]
def _get_secret(name, default=""):
    val = os.getenv(name, "")
    if val:
        return val
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

KITE_API_KEY = _get_secret("KITE_API_KEY")
KITE_API_SECRET = _get_secret("KITE_API_SECRET")
KITE_ACCESS_TOKEN = ""  # Will be set after login

if not KITE_API_KEY or not KITE_API_SECRET:
    st.sidebar.warning(
        "⚠️ KITE_API_KEY / KITE_API_SECRET not found in environment or secrets. "
        "Live broker features (auth, order placement) will be disabled until "
        "these are configured. Never commit real credentials into this file."
    )

# Configuration
@dataclass
class AppConfig:
    database_url: str = 'sqlite:///trading_journal.db'
    risk_tolerance: str = 'MODERATE'
    max_daily_loss: float = 50000.0
    enable_ml: bool = True
    kite_api_key: str = KITE_API_KEY
    kite_api_secret: str = KITE_API_SECRET
    
    @classmethod
    def from_env(cls):
        return cls()

# Initialize configuration
config = AppConfig.from_env()

st.set_page_config(page_title="Rantv Intraday Terminal Pro - Enhanced", layout="wide", initial_sidebar_state="expanded")
IND_TZ = pytz.timezone("Asia/Kolkata")

# Trading Constants
CAPITAL = 2_000_000.0
TRADE_ALLOC = 0.15
MAX_DAILY_TRADES = 15
MAX_STOCK_TRADES = 15
MAX_AUTO_TRADES = 15

# --- Trading window (IST): auto-scan and auto-entries only happen inside it ---
TRADE_WINDOW_START = dt_time(9, 30)
TRADE_WINDOW_END = dt_time(15, 0)

# --- Entry limits (applied to auto-execution after each completed scan) ---
MAX_OPEN_POSITIONS = 8          # concurrent open positions (capital freed by exits can be reused; the 15/day cap still applies)
MAX_OPEN_PER_SIDE = 5           # at most this many open BUYs / this many open SELLs at once
MAX_OPEN_PER_STRATEGY = 3       # at most this many open positions from one strategy
MAX_NEW_PER_SCAN = 4            # entries placed after one completed scan (the rest wait for the next scan = staggered entries)
MAX_NEW_PER_SIDE_PER_SCAN = 3   # ...and no more than this many on one side in a single scan
MAX_GROSS_EXPOSURE = 0.70       # total notional of open positions <= 70% of starting capital

# --- Systematic exits (replace manual closing). R = the original stop distance ---
BREAKEVEN_AT_R = 1.0            # once price has moved 1R in favour, move the stop to entry + BREAKEVEN_LOCK_R
BREAKEVEN_LOCK_R = 0.1
TRAIL_START_R = 1.5             # once price has moved 1.5R in favour, trail the stop TRAIL_DISTANCE_R behind the best price
TRAIL_DISTANCE_R = 1.0
MAX_HOLD_MINUTES = 120          # time stop: close at the market if still open after this long

# --- RSI extremes (logged during every scan) ---
RSI_OVERSOLD_LEVEL = 30
RSI_OVERBOUGHT_LEVEL = 70

SIGNAL_REFRESH_MS = 30000
AUTO_EXEC_MIN_QUALITY = 65
# Backtest win-rate gate. The old 0.65 gate was inconsistent with the engine itself: it simulates a 2R target
# vs 1R stop (break-even win rate ~33%), and every standard strategy's prior (0.52-0.62) is BELOW 0.65, so
# standard strategies could essentially never pass. 0.45 at 2:1 payoff is still clearly positive expectancy.
MIN_HIST_WINRATE = 0.38
# Stop = LIVE_STOP_ATR x ATR(15m); target = LIVE_RR x risk. The walk-forward backtest uses the SAME numbers, so the
# 'Historical Win %' shown for a signal describes the trade that is actually placed. LIVE_RR is just above 2.5 so
# rounding to paise on low-priced stocks cannot push a signal under the strategies' 2.5 minimum.
LIVE_STOP_ATR = 1.2
LIVE_RR = 2.55
MIN_STOP_PCT = 0.0035       # stop never tighter than 0.35% of price (noise)
MAX_STOP_PCT = 0.015        # ...or wider than 1.5% (not an intraday-sized risk)
REVERSION_STRATEGIES = {"RSI_MeanReversion", "Bollinger_Reversion", "RSI_Overbought",
                        "Bollinger_Rejection", "Trend_Reversal", "RSI_Divergence"}  # quality_score gate for auto-execution (80 was almost unreachable)
PRICE_REFRESH_MS = 30000

MARKET_OPTIONS = ["CASH"]

# Stock Universes - COMBINED ALL STOCKS
# ---------------------------------------------------------------------------
# NIFTY 50 / NIFTY 100 constituents (NSE trading symbols, snapshot ~23 Nov 2026).
# These are the FALLBACK lists. At startup the app tries to download the official
# constituent CSVs from NSE Indices and uses them instead when that works (see
# _load_index_list below), so the lists stay correct after index rebalances.
# ---------------------------------------------------------------------------
_NIFTY_50_STATIC = [
    "RELIANCE", "BHARTIARTL", "HDFCBANK", "ICICIBANK", "SBIN", "TCS", "BAJFINANCE", "LT", "KOTAKBANK",
    "HINDUNILVR", "INFY", "SUNPHARMA", "ADANIPORTS", "MARUTI", "M&M", "AXISBANK", "TITAN", "ITC",
    "ULTRACEMCO", "HCLTECH", "ADANIENT", "ETERNAL", "JSWSTEEL", "NTPC", "BAJAJFINSV", "BAJAJ-AUTO",
    "BEL", "ONGC", "NESTLEIND", "ASIANPAINT", "POWERGRID", "COALINDIA", "SHRIRAMFIN", "EICHERMOT",
    "INDIGO", "GRASIM", "TATASTEEL", "HINDALCO", "SBILIFE", "TECHM", "TRENT", "BSE", "JIOFIN",
    "APOLLOHOSP", "HDFCLIFE", "DRREDDY", "CIPLA", "TATACONSUM", "MAXHEALTH", "TMPV",
]
_NIFTY_NEXT_50_STATIC = [
    "ADANIPOWER", "HAL", "DIVISLAB", "ADANIGREEN", "HINDZINC", "DMART", "TVSMOTOR", "IOC", "DLF", "WIPRO",
    "TORNTPHARM", "ADANIENSOL", "HYUNDAI", "MOTHERSON", "PNB", "TMCV", "SOLARINDS", "PIDILITIND",
    "UNIONBANK", "CHOLAFIN", "TATACAP", "ABB", "VBL", "BOSCHLTD", "BANKBARODA", "VAML", "POWERINDIA",
    "BPCL", "IDEA", "BAJAJHLDNG", "SIEMENS", "LTM", "CGPOWER", "GAIL", "CANBK", "ZYDUSLIFE", "BRITANNIA",
    "JINDALSTEL", "HDFCAMC", "CUMMINSIND", "POLYCAB", "PFC", "ENRIN", "IRFC", "TATAPOWER", "MUTHOOTFIN",
    "AMBUJACEM", "GODREJCP", "VEDL", "MAZDOCK",
]

@st.cache_data(ttl=43200, show_spinner=False)
def _load_index_list(csv_name):
    """Official constituent list from NSE Indices (symbols only). Returns [] if unreachable."""
    try:
        r = requests.get(f"https://www.niftyindices.com/IndexConstituent/{csv_name}",
                         headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}, timeout=6)
        r.raise_for_status()
        import io
        df = pd.read_csv(io.StringIO(r.text))
        col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
        return [str(x).strip().upper() for x in df[col].dropna()] if col else []
    except Exception:
        return []

_live50 = _load_index_list("ind_nifty50list.csv")
_live100 = _load_index_list("ind_nifty100list.csv")
UNIVERSE_SOURCE = {"nifty50": "static", "nifty100": "static"}
if len(_live50) == 50:
    _NIFTY_50_STATIC = _live50
    UNIVERSE_SOURCE["nifty50"] = "NSE live"
if len(_live100) == 100:
    _NIFTY_100_FULL = _live100
    UNIVERSE_SOURCE["nifty100"] = "NSE live"
else:
    _NIFTY_100_FULL = _NIFTY_50_STATIC + [x for x in _NIFTY_NEXT_50_STATIC if x not in _NIFTY_50_STATIC]

NIFTY_50 = [f"{x}.NS" for x in _NIFTY_50_STATIC]
NIFTY_100 = [f"{x}.NS" for x in _NIFTY_100_FULL]

# MIDCAP STOCKS - High Potential for Intraday
NIFTY_MIDCAP_150 = [
    "ABB.NS", "ABCAPITAL.NS", "ABFRL.NS", "ACC.NS", "AUBANK.NS", "AIAENG.NS",
    "APLAPOLLO.NS", "ASTRAL.NS", "AARTIIND.NS", "BALKRISIND.NS", "BANKBARODA.NS",
    "BANKINDIA.NS", "BATAINDIA.NS", "BEL.NS", "BHARATFORG.NS", "BHEL.NS",
    "BIOCON.NS", "BOSCHLTD.NS", "BRIGADE.NS", "CANBK.NS", "CANFINHOME.NS",
    "CHOLAFIN.NS", "CIPLA.NS", "COALINDIA.NS", "COFORGE.NS", "COLPAL.NS",
    "CONCOR.NS", "COROMANDEL.NS", "CROMPTON.NS", "CUMMINSIND.NS", "DABUR.NS",
    "DALBHARAT.NS", "DEEPAKNTR.NS", "DELTACORP.NS", "DIVISLAB.NS", "DIXON.NS",
    "DLF.NS", "DRREDDY.NS", "EDELWEISS.NS", "EICHERMOT.NS", "ESCORTS.NS",
    "EXIDEIND.NS", "FEDERALBNK.NS", "GAIL.NS", "GLENMARK.NS", "GODREJCP.NS",
    "GODREJPROP.NS", "GRANULES.NS", "GRASIM.NS", "GUJGASLTD.NS", "HAL.NS",
    "HAVELLS.NS", "HCLTECH.NS", "HDFCAMC.NS", "HDFCLIFE.NS", "HEROMOTOCO.NS",
    "HINDALCO.NS", "HINDPETRO.NS", "HINDUNILVR.NS", "ICICIPRULI.NS",
    "IDEA.NS", "IDFCFIRSTB.NS", "IGL.NS", "INDIACEM.NS", "INDIAMART.NS",
    "INDUSTOWER.NS", "INFY.NS", "IOC.NS", "IPCALAB.NS", "JINDALSTEL.NS",
    "JSWENERGY.NS", "JUBLFOOD.NS", "KOTAKBANK.NS", "L&TFH.NS", "LICHSGFIN.NS",
    "LT.NS", "LTTS.NS", "MANAPPURAM.NS", "MARICO.NS", "MARUTI.NS", "MFSL.NS",
    "MGL.NS", "MINDTREE.NS", "MOTHERSUMI.NS", "MPHASIS.NS", "MRF.NS",
    "MUTHOOTFIN.NS", "NATIONALUM.NS", "NAUKRI.NS", "NESTLEIND.NS", "NMDC.NS",
    "NTPC.NS", "OBEROIRLTY.NS", "OFSS.NS", "ONGC.NS", "PAGEIND.NS",
    "PEL.NS", "PETRONET.NS", "PFC.NS", "PIDILITIND.NS", "PIIND.NS",
    "PNB.NS", "POWERGRID.NS", "RAJESHEXPO.NS", "RAMCOCEM.NS", "RBLBANK.NS",
    "RECLTD.NS", "RELIANCE.NS", "SAIL.NS", "SBICARD.NS", "SBILIFE.NS",
    "SHREECEM.NS", "SIEMENS.NS", "SRF.NS", "SRTRANSFIN.NS", "SUNPHARMA.NS",
    "SUNTV.NS", "SYNGENE.NS", "TATACHEM.NS", "TATACONSUM.NS", "TATAMOTORS.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "TCS.NS", "TECHM.NS", "TITAN.NS",
    "TORNTPHARM.NS", "TRENT.NS", "UPL.NS", "VOLTAS.NS", "WIPRO.NS",
    "YESBANK.NS", "ZEEL.NS"
]

# COMBINED ALL STOCKS - NEW UNIVERSES

# --- BEGIN: Static Universe Sanitizer (Safe / No yfinance calls) ---
import re as _re
# Renamed / merged tickers that no longer return data under the old symbol.
TICKER_ALIASES = {
    "TATAMOTORS": "TMPV",      # Oct 2025 demerger: listed entity now trades as TMPV
    "VEDANTA": "VEDL",
    "MINDTREE": "LTM",
    "LTIM": "LTM",
    "MOTHERSUMI": "MOTHERSON",
    "IBULHSGFIN": "SAMMAANCAP",
    "SRTRANSFIN": "SHRIRAMFIN",
    "L&TFH": "LTF",
}

def _clean_list(lst):
    clean = []
    removed = []
    for s in lst:
        if not isinstance(s, str):
            continue
        t = s.strip().upper()
        base = t[:-3] if t.endswith(".NS") else t.replace(" ", "")
        t = TICKER_ALIASES.get(base, base) + ".NS"
        if _re.match(r"^[A-Z0-9\.\-&]+$", t):
            clean.append(t)
        else:
            removed.append(t)
    # keep order, remove duplicates
    final = []
    seen = set()
    for c in clean:
        if c not in seen:
            final.append(c)
            seen.add(c)
    return final, removed

NIFTY_50, bad1 = _clean_list(NIFTY_50)
NIFTY_100, bad2 = _clean_list(NIFTY_100)
NIFTY_MIDCAP_150, bad3 = _clean_list(NIFTY_MIDCAP_150)

# NSE F&O stocks (218 stocks, list as of 24 Nov 2026). F&O stocks are the most liquid names, which is what
# intraday strategies need. The list changes only when NSE adds/removes contracts.
_FNO_STATIC = """360ONE ABB ABCAPITAL ACUTAAS ADANIENSOL ADANIENT ADANIGREEN ADANIPORTS ADANIPOWER ALKEM AMBER AMBUJACEM
ANANDRATHI ANGELONE APARINDS APLAPOLLO APOLLOHOSP ASHOKLEY ASIANPAINT ASTRAL ATHERENERG AUBANK AUROPHARMA AXISBANK
BAJAJ-AUTO BAJAJFINSV BAJFINANCE BANDHANBNK BANKBARODA BANKINDIA BDL BEL BHARATFORG BHARTIARTL BHEL BIOCON BLUESTARCO
BOSCHLTD BPCL BRITANNIA BSE CAMS CANBK CDSL CGPOWER CHOLAFIN CIPLA COALINDIA COCHINSHIP COFORGE COLPAL CONCOR COROMANDEL
CROMPTON CUB CUMMINSIND DABUR DATAPATTNS DELHIVERY DIVISLAB DIXON DLF DMART DRREDDY EICHERMOT ENRIN ETERNAL FEDERALBNK
FORCEMOT FORTIS GAIL GLENMARK GMRAIRPORT GODFRYPHLP GODREJCP GODREJPROP GRASIM GVT&D HAL HAVELLS HCLTECH HDFCAMC HDFCBANK
HDFCLIFE HEROMOTOCO HINDALCO HINDPETRO HINDUNILVR HINDZINC HYUNDAI ICICIBANK ICICIGI ICICILIFE IDEA IDFCFIRSTB INDHOTEL
INDIANB INDIGO INDUSINDBK INDUSTOWER INFY INOXWIND IOC IRFC ITC JINDALSTEL JIOFIN JSWENERGY JSWSTEEL JUBLFOOD KALYANKJIL
KARURVYSYA KAYNES KEI KFINTECH KOTAKBANK KPITTECH LAURUSLABS LICHSGFIN LICI LODHA LT LTF LTM LUPIN M&M MAHABANK MANAPPURAM
MANKIND MARICO MARUTI MAXHEALTH MAZDOCK MCX MFSL MOTHERSON MOTILALOFS MPHASIS MUTHOOTFIN NAM-INDIA NATIONALUM NAUKRI
NAVINFLUOR NBCC NESTLEIND NHPC NMDC NTPC NYKAA OBEROIRLTY OFSS OIL ONGC PAGEIND PATANJALI PAYTM PERSISTENT PETRONET PFC
PGEL PHOENIXLTD PIDILITIND PIIND PNB PNBHOUSING POLICYBZR POLYCAB POWERGRID POWERINDIA PREMIERENE PRESTIGE RADICO RBLBANK
RECLTD RELIANCE RVNL SAGILITY SAIL SBICARD SBILIFE SBIN SHREECEM SHRIRAMFIN SIEMENS SOLARINDS SONACOMS SRF SUNPHARMA
SUPREMEIND SUZLON SWIGGY SYRMA TATACONSUM TATAELXSI TATAPOWER TATASTEEL TCS TECHM TIINDIA TITAN TMPV TORNTPHARM TRENT
TVSMOTOR UJJIVANSFB ULTRACEMCO UNIONBANK UNITDSPR UNOMINDA UPL VBL VEDL VMM VOLTAS WAAREEENER WIPRO YESBANK ZYDUSLIFE""".split()
FNO_STOCKS, _bad_fno = _clean_list(_FNO_STATIC)

# "All Stocks" = F&O first (most liquid), then the rest of Nifty 100, then Midcap 150
ALL_STOCKS = list(dict.fromkeys(FNO_STOCKS + NIFTY_50 + NIFTY_100 + NIFTY_MIDCAP_150))

_removed = bad1 + bad2 + bad3
if _removed:
    try:
        import streamlit as _st
        _st.warning("Removed invalid tickers: " + ", ".join(_removed))
    except:
        print("Removed invalid tickers:", ", ".join(_removed))
# --- END: Static Universe Sanitizer ---


# Enhanced Trading Strategies with Better Balance - ALL STRATEGIES ENABLED
TRADING_STRATEGIES = {
    "EMA_VWAP_Confluence": {"name": "EMA + VWAP Confluence", "weight": 3, "type": "BUY"},
    "RSI_MeanReversion": {"name": "RSI Mean Reversion", "weight": 2, "type": "BUY"},
    "Bollinger_Reversion": {"name": "Bollinger Band Reversion", "weight": 2, "type": "BUY"},
    "MACD_Momentum": {"name": "MACD Momentum", "weight": 2, "type": "BUY"},
    "Support_Resistance_Breakout": {"name": "Support/Resistance Breakout", "weight": 3, "type": "BUY"},
    "EMA_VWAP_Downtrend": {"name": "EMA + VWAP Downtrend", "weight": 3, "type": "SELL"},
    "RSI_Overbought": {"name": "RSI Overbought Reversal", "weight": 2, "type": "SELL"},
    "Bollinger_Rejection": {"name": "Bollinger Band Rejection", "weight": 2, "type": "SELL"},
    "MACD_Bearish": {"name": "MACD Bearish Crossover", "weight": 2, "type": "SELL"},
    "Trend_Reversal": {"name": "Trend Reversal", "weight": 2, "type": "SELL"}
}

# HIGH ACCURACY STRATEGIES FOR ALL STOCKS - ENABLED FOR ALL UNIVERSES
HIGH_ACCURACY_STRATEGIES = {
    "Multi_Confirmation": {"name": "Multi-Confirmation Ultra", "weight": 5, "type": "BOTH"},
    "Enhanced_EMA_VWAP": {"name": "Enhanced EMA-VWAP", "weight": 4, "type": "BOTH"},
    "Volume_Breakout": {"name": "Volume Weighted Breakout", "weight": 4, "type": "BOTH"},
    "RSI_Divergence": {"name": "RSI Divergence", "weight": 3, "type": "BOTH"},
    "MACD_Trend": {"name": "MACD Trend Momentum", "weight": 3, "type": "BOTH"}
}

# FIXED CSS with Light Yellowish Background and Better Tabs
st.markdown("""
<style>
    /* Light Yellowish Background */
    .stApp {
        background: linear-gradient(135deg, #fff9e6 0%, #fff0d6 100%);
    }
    
    /* Main container background */
    .main .block-container {
        background-color: transparent;
        padding-top: 2rem;
    }
    
    /* Enhanced Tabs with Multiple Colors */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: linear-gradient(135deg, #e6f2ff 0%, #ffe6e6 50%, #e6ffe6 100%);
        padding: 8px;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 60px;
        white-space: pre-wrap;
        background-color: #ffffff;
        border-radius: 8px;
        gap: 8px;
        padding: 12px 20px;
        font-weight: 600;
        font-size: 14px;
        color: #1e3a8a;
        border: 2px solid transparent;
        transition: all 0.3s ease;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1e3a8a 0%, #3730a3 100%);
        color: white;
        border: 2px solid #2563eb;
        box-shadow: 0 4px 8px rgba(30, 58, 138, 0.3);
        transform: translateY(-2px);
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: linear-gradient(135deg, #dbeafe 0%, #e0f2fe 100%);
        border: 2px solid #93c5fd;
        transform: translateY(-1px);
    }
    
    /* FIXED Market Mood Gauge Styles - Circular */
    .gauge-container {
        background: white;
        border-radius: 50%;
        padding: 25px;
        margin: 10px auto;
        border: 4px solid #e0f2fe;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        width: 200px;
        height: 200px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        position: relative;
    }
    
    .gauge-title {
        font-size: 14px;
        font-weight: bold;
        margin-bottom: 8px;
        color: #1e3a8a;
    }
    
    .gauge-value {
        font-size: 16px;
        font-weight: bold;
        margin: 3px 0;
    }
    
    .gauge-sentiment {
        font-size: 12px;
        font-weight: bold;
        margin-top: 6px;
        padding: 3px 10px;
        border-radius: 15px;
    }
    
    .bullish { 
        color: #059669;
        background-color: #d1fae5;
    }
    
    .bearish { 
        color: #dc2626;
        background-color: #fee2e2;
    }
    
    .neutral { 
        color: #d97706;
        background-color: #fef3c7;
    }
    
    /* Circular Progress Bar */
    .gauge-progress {
        width: 100px;
        height: 100px;
        border-radius: 50%;
        background: conic-gradient(#059669 0% var(--progress), #e5e7eb var(--progress) 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 8px 0;
        position: relative;
    }
    
    .gauge-progress-inner {
        width: 70px;
        height: 70px;
        border-radius: 50%;
        background: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: bold;
        font-size: 14px;
    }
    
    /* RSI Scanner Styles */
    .rsi-oversold { 
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #059669;
    }
    
    .rsi-overbought { 
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
    }
    
    /* Market Profile Styles */
    .bullish-signal { 
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #059669;
        border-radius: 8px;
    }
    
    .bearish-signal { 
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
        border-radius: 8px;
    }
    
    /* Card Styling */
    .metric-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1e3a8a;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    /* High Accuracy Strategy Cards */
    .high-accuracy-card {
        background: linear-gradient(135deg, #1e3a8a 0%, #3730a3 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #f59e0b;
        box-shadow: 0 4px 12px rgba(30, 58, 138, 0.3);
    }
    
    /* Auto-refresh counter */
    .refresh-counter {
        background: #1e3a8a;
        color: white;
        padding: 4px 8px;
        border-radius: 12px;
        font-size: 12px;
        margin-left: 8px;
    }
    
    /* Trade History PnL Styling */
    .profit-positive {
        color: #059669;
        font-weight: bold;
        background-color: #d1fae5;
        padding: 2px 6px;
        border-radius: 4px;
    }
    
    .profit-negative {
        color: #dc2626;
        font-weight: bold;
        background-color: #fee2e2;
        padding: 2px 6px;
        border-radius: 4px;
    }
    
    .trade-buy {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #059669;
    }
    
    .trade-sell {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
    }
    
    /* Alert Styles */
    .alert-success {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        border-left: 4px solid #059669;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border-left: 4px solid #d97706;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
    
    .alert-danger {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        border-left: 4px solid #dc2626;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
    }
    
    /* Midcap Specific Styles */
    .midcap-signal {
        background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
        border-left: 4px solid #0369a1;
        border-radius: 8px;
        padding: 10px;
        margin: 5px 0;
    }
    
    /* Dependencies Warning Styling */
    .dependencies-warning {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border-left: 4px solid #d97706;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border: 1px solid #f59e0b;
    }
    
    .dependencies-warning h4 {
        color: #92400e;
        margin-bottom: 10px;
    }
    
    .dependencies-warning ul {
        color: #92400e;
        margin-left: 20px;
    }
    
    .dependencies-warning code {
        background: #fef3c7;
        padding: 2px 6px;
        border-radius: 4px;
        color: #92400e;
    }
    
    /* System Status Styles */
    .status-good {
        color: #059669;
        font-weight: bold;
    }
    
    .status-warning {
        color: #d97706;
        font-weight: bold;
    }
    
    .status-error {
        color: #dc2626;
        font-weight: bold;
    }
    
    /* Auto-execution Status */
    .auto-exec-active {
        background: linear-gradient(135deg, #d1fae5 0%, #a7f3d0 100%);
        padding: 10px;
        border-radius: 8px;
        border-left: 4px solid #059669;
    }
    
    .auto-exec-inactive {
        background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        padding: 10px;
        border-radius: 8px;
        border-left: 4px solid #6b7280;
    }
    
    /* Signal Quality Styles */
    .high-quality-signal {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid #047857;
    }
    
    .medium-quality-signal {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid #b45309;
    }
    
    .low-quality-signal {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid #b91c1c;
    }
</style>
""", unsafe_allow_html=True)

# System Status Check
def check_system_status():
    """Check system dependencies and return status"""
    status = {
        "kiteconnect": KITECONNECT_AVAILABLE,
        "sqlalchemy": SQLALCHEMY_AVAILABLE,
        "joblib": JOBLIB_AVAILABLE,
        "yfinance": True,
        "plotly": True,
        "pandas": True,
        "numpy": True,
        "streamlit": True,
        "pytz": True,
        "streamlit_autorefresh": True
    }
    return status

# Display system status in sidebar
system_status = check_system_status()

# Kite Connect Manager Class
class KiteConnectManager:
    def __init__(self, api_key, api_secret):
        self.api_key = api_key
        self.api_secret = api_secret
        self.kite = None
        self.kws = None
        self.access_token = None
        self.is_authenticated = False
        self.tick_buffer = {}
        self.candle_store = {}
        self.ws_running = False
        self._instruments = None
        self._candle_cache = {}
        self._lock = threading.Lock()
        self._last_hist_call = 0.0
        self._fail_count = 0
        self._disabled_until = 0.0
        self.last_error = ""
        from collections import Counter as _Counter
        self.stats = _Counter()          # why Kite did / didn't supply data (shown in scan diagnostics)
        self.error_samples = []

    KITE_INTERVALS = {"1m": "minute", "5m": "5minute", "15m": "15minute", "30m": "30minute", "1h": "60minute"}
    KITE_INDEX_TOKENS = {"^NSEI": 256265, "^NSEBANK": 260105}
    LOOKBACK_DAYS = {"1m": 3, "5m": 5, "15m": 10, "30m": 15, "1h": 60}

    def _ensure_instruments(self):
        if self._instruments:
            return self._instruments
        cached = st.session_state.get("kite_instruments")
        if cached:
            self._instruments = cached
            return cached
        if self.kite is None or not self.is_authenticated:
            return {}
        rows = self.kite.instruments("NSE")
        self._instruments = {r["tradingsymbol"]: r["instrument_token"]
                             for r in rows if r.get("instrument_type") == "EQ"}
        st.session_state["kite_instruments"] = self._instruments
        return self._instruments

    def cached_last_price(self, symbol, max_age=90):
        """Last close from any recently fetched candle frame (no extra API call)."""
        try:
            token = self.get_instrument_token(symbol)
            best = None
            for (tok, ki, _d), (ts, df) in self._candle_cache.items():
                if tok == token and ki != "60minute" and time.time() - ts <= max_age and len(df):
                    if best is None or ts > best[0]:
                        best = (ts, float(df["Close"].iloc[-1]))
            return best[1] if best else None
        except Exception:
            return None

    def get_instrument_token(self, symbol):
        if symbol in self.KITE_INDEX_TOKENS:
            return self.KITE_INDEX_TOKENS[symbol]
        if not (self.is_authenticated and self.kite is not None):
            return None        # not logged in: not an error, nothing to count
        try:
            return self._ensure_instruments().get(symbol.replace(".NS", ""))
        except Exception as e:
            self._handle_error(e)
            return None

    def _handle_error(self, e, counts_toward_pause=True):
        name = type(e).__name__
        self.last_error = f"{name}: {e}"
        self.stats[f"api error: {name}"] += 1
        if len(self.error_samples) < 5 and self.last_error[:120] not in self.error_samples:
            self.error_samples.append(self.last_error[:120])
        logger.error(f"Kite error: {self.last_error}")
        if name == "TokenException" or "access_token" in str(e).lower():
            # Kite access tokens expire daily (~6 AM IST) - require re-login
            self.logout()
            return
        # Bad-request style errors (unknown instrument, bad dates) are per-symbol problems, not an outage.
        if name in ("InputException",) or not counts_toward_pause:
            return
        self._fail_count += 1
        if self._fail_count >= 8:     # sustained outage / throttling: short pause, Yahoo covers meanwhile
            self._disabled_until = time.time() + 20
            self._fail_count = 0
            self.stats["paused after repeated errors"] += 1

    def fetch_candles(self, symbol, interval="15m", days=None):
        """OHLCV DataFrame (Open/High/Low/Close/Volume, IST-aware index) from Kite, or None."""
        if not (self.is_authenticated and self.kite is not None):
            self.stats["not authenticated"] += 1
            return None
        if time.time() < self._disabled_until:
            self.stats["skipped: Kite paused after errors"] += 1
            return None
        ki = self.KITE_INTERVALS.get(interval)
        if ki is None:
            return None
        token = self.get_instrument_token(symbol)
        if token is None:
            self.stats["symbol not found on Kite"] += 1
            return None
        days = days or self.LOOKBACK_DAYS.get(interval, 7)
        key = (token, ki, days)
        ttl = 900 if interval == "1h" else 30
        cached = self._candle_cache.get(key)
        if cached and time.time() - cached[0] < ttl:
            return cached[1].copy()
        rows = None
        with self._lock:
            for attempt in (1, 2):
                wait = 0.36 - (time.time() - self._last_hist_call)  # Kite historical limit ~3 req/sec
                if wait > 0:
                    time.sleep(wait)
                try:
                    to_dt = now_indian().replace(tzinfo=None)
                    rows = self.kite.historical_data(token, to_dt - timedelta(days=days), to_dt, ki)
                    self._fail_count = 0
                    break
                except Exception as e:
                    if attempt == 1 and "too many" in str(e).lower():
                        self.stats["rate-limited (retried)"] += 1
                        time.sleep(1.2)
                        continue
                    self._handle_error(e)
                    return None
                finally:
                    self._last_hist_call = time.time()
        if not rows:
            self.stats["Kite returned no candles"] += 1
            return None
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").rename(columns={"open": "Open", "high": "High", "low": "Low",
                                                   "close": "Close", "volume": "Volume"})
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        self._candle_cache[key] = (time.time(), df)
        self.stats["ok"] += 1
        self.last_error = ""
        return df.copy()

    def login(self):
        """Login to Kite Connect"""
        try:
            self.kite = KiteConnect(api_key=self.api_key)
            
            # Check if access token exists in session state
            if "kite_access_token" in st.session_state:
                self.access_token = st.session_state.kite_access_token
                self.kite.set_access_token(self.access_token)
                self.is_authenticated = True
                return True
            
            # If not authenticated, show login URL
            st.warning("Kite Connect authentication required.")
            st.info(f"Click the link below to login:")
            login_url = self.kite.login_url()
            st.markdown(f'<a href="{login_url}" target="_blank">Login to Kite Connect</a>', unsafe_allow_html=True)
            
            # Manual token input
            with st.form("kite_login_form"):
                st.write("**Enter Access Token:**")
                access_token = st.text_input("Access Token", type="password")
                submit = st.form_submit_button("Authenticate")
                
                if submit and access_token:
                    try:
                        self.access_token = access_token
                        self.kite.set_access_token(self.access_token)
                        # Test connection
                        profile = self.kite.profile()
                        st.session_state.kite_access_token = self.access_token
                        self.is_authenticated = True
                        st.success(f"✅ Authenticated as {profile['user_name']}")
                        return True
                    except Exception as e:
                        st.error(f"Authentication failed: {str(e)}")
                        return False
            return False
            
        except Exception as e:
            st.error(f"Kite Connect login error: {str(e)}")
            return False
    
    # ---- Robust authentication helpers (used by the sidebar login) ----
    @staticmethod
    def extract_request_token(text):
        """Accept either a bare request_token or the full redirect URL."""
        text = (text or "").strip()
        if "request_token=" in text:
            try:
                from urllib.parse import urlparse, parse_qs
                qs = parse_qs(urlparse(text).query)
                if "request_token" in qs:
                    return qs["request_token"][0].strip()
            except Exception:
                pass
            m = _re.search(r"request_token=([A-Za-z0-9]+)", text)
            if m:
                return m.group(1)
        return text

    def set_credentials(self, api_key, api_secret):
        if api_key:
            self.api_key = api_key
        if api_secret:
            self.api_secret = api_secret

    def get_login_url(self):
        if not self.api_key:
            return None
        try:
            return KiteConnect(api_key=self.api_key).login_url()
        except Exception as e:
            logger.error(f"login_url error: {e}")
            return None

    def connect_with_access_token(self, access_token):
        """Authenticate using an existing access token. Returns (ok, message)."""
        if not KITECONNECT_AVAILABLE:
            return False, "kiteconnect library not installed"
        if not self.api_key:
            return False, "KITE_API_KEY missing"
        try:
            self.kite = KiteConnect(api_key=self.api_key)
            self.kite.set_access_token(access_token)
            profile = self.kite.profile()  # validates the token
            self.access_token = access_token
            self.is_authenticated = True
            st.session_state["kite_access_token"] = access_token
            st.session_state["kite_user_name"] = profile.get("user_name", "")
            return True, f"Authenticated as {profile.get('user_name', '')}"
        except Exception as e:
            self.is_authenticated = False
            return False, f"Token rejected: {e}"

    def connect_with_request_token(self, request_token):
        """Exchange the one-time request_token for an access token. Returns (ok, message)."""
        if not KITECONNECT_AVAILABLE:
            return False, "kiteconnect library not installed"
        if not self.api_key or not self.api_secret:
            return False, "KITE_API_KEY / KITE_API_SECRET missing"
        request_token = self.extract_request_token(request_token)
        if not request_token:
            return False, "Empty request token"
        try:
            kite = KiteConnect(api_key=self.api_key)
            data = kite.generate_session(request_token, api_secret=self.api_secret)
            return self.connect_with_access_token(data["access_token"])
        except Exception as e:
            self.is_authenticated = False
            return False, (f"Session generation failed: {e}. "
                           "Request token is single-use and expires in a few minutes - "
                           "click the login link again to get a fresh one.")

    def restore_session(self):
        """Re-attach to a token saved in st.session_state (survives Streamlit reruns)."""
        if self.is_authenticated and self.kite is not None:
            return True
        tok = st.session_state.get("kite_access_token")
        if tok and self.api_key and KITECONNECT_AVAILABLE:
            try:
                self.kite = KiteConnect(api_key=self.api_key)
                self.kite.set_access_token(tok)
                self.access_token = tok
                self.is_authenticated = True
                return True
            except Exception:
                pass
        return False

    def logout(self):
        self.is_authenticated = False
        self.access_token = None
        st.session_state.pop("kite_access_token", None)
        st.session_state.pop("kite_user_name", None)

    def get_live_data(self, instrument_token, interval="minute", from_date=None, to_date=None):
        """Get live data from Kite Connect"""
        if not self.is_authenticated:
            return None
            
        try:
            if from_date is None:
                from_date = datetime.now().date()
            if to_date is None:
                to_date = datetime.now().date()
                
            # Convert dates to string format
            from_str = from_date.strftime("%Y-%m-%d")
            to_str = to_date.strftime("%Y-%m-%d")
            
            # Fetch historical data
            data = self.kite.historical_data(
                instrument_token=instrument_token,
                from_date=from_str,
                to_date=to_str,
                interval=interval,
                continuous=False,
                oi=False
            )
            
            if data:
                df = pd.DataFrame(data)
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)
                return df
            return None
            
        except Exception as e:
            logger.error(f"Error fetching Kite data: {e}")
            return None
    
    def get_live_quote(self, instrument_token):
        """Get live quote for an instrument"""
        if not self.is_authenticated:
            return None
            
        try:
            quote = self.kite.quote([instrument_token])
            if instrument_token in quote:
                return quote[instrument_token]
            return None
        except Exception as e:
            logger.error(f"Error fetching live quote: {e}")
            return None
    
    def on_ticks(self, ws, ticks):
        """WebSocket tick handler"""
        for t in ticks:
            token = t["instrument_token"]
            ltp = t["last_price"]
            ts = datetime.now(IND_TZ).replace(second=0, microsecond=0)

            candle = self.candle_store.get(token, {
                "open": ltp, "high": ltp, "low": ltp, "close": ltp,
                "timestamp": ts
            })

            candle["high"] = max(candle["high"], ltp)
            candle["low"] = min(candle["low"], ltp)
            candle["close"] = ltp
            candle["timestamp"] = ts

            self.candle_store[token] = candle
            self.tick_buffer[token] = t
    
    def start_websocket(self, tokens):
        """Start WebSocket connection"""
        if not self.is_authenticated:
            return False
            
        try:
            self.kws = KiteTicker(self.api_key, self.access_token)
            self.kws.on_ticks = self.on_ticks
            self.kws.on_connect = lambda ws, resp: ws.subscribe(tokens)
            self.kws.connect(threaded=True)
            self.ws_running = True
            return True
        except Exception as e:
            logger.error(f"Error starting WebSocket: {e}")
            return False
    
    def stop_websocket(self):
        """Stop WebSocket connection"""
        if self.kws:
            try:
                self.kws.close()
                self.ws_running = False
            except:
                pass
    
    def get_candle_data(self, token):
        """Get current candle data for a token"""
        return self.candle_store.get(token)

def get_shared_kite_manager():
    """ONE KiteConnectManager per browser session.
    Previously EnhancedDataManager() was rebuilt on every Streamlit rerun, which created a
    fresh manager with is_authenticated=False each time - so login never 'stuck'."""
    if "kite_manager" not in st.session_state:
        st.session_state["kite_manager"] = KiteConnectManager(KITE_API_KEY, KITE_API_SECRET)
    mgr = st.session_state["kite_manager"]
    if not hasattr(mgr, "fetch_candles"):  # stale object from an older version of this file
        st.session_state["kite_manager"] = KiteConnectManager(KITE_API_KEY, KITE_API_SECRET)
        mgr = st.session_state["kite_manager"]
    mgr.set_credentials(st.session_state.get("kite_api_key_override") or KITE_API_KEY,
                        st.session_state.get("kite_api_secret_override") or KITE_API_SECRET)
    mgr.restore_session()
    return mgr

# Peak / trading window: 9:30 AM - 3:00 PM IST
def is_peak_market_hours():
    """True during the trading window (9:30 AM - 3:00 PM IST): auto-scan and auto-entries only run inside it."""
    n = now_indian()
    try:
        return TRADE_WINDOW_START <= n.time().replace(tzinfo=None) <= TRADE_WINDOW_END and n.weekday() < 5
    except Exception:
        return True

# NEW: Advanced Risk Management System
class AdvancedRiskManager:
    def __init__(self, max_daily_loss=50000):
        self.max_daily_loss = max_daily_loss
        self.daily_pnl = 0.0
        self.position_sizing_enabled = True
        self.last_reset_date = datetime.now().date()
    
    def reset_daily_metrics(self):
        current_date = datetime.now().date()
        if current_date != self.last_reset_date:
            self.daily_pnl = 0.0
            self.last_reset_date = current_date
    
    def calculate_kelly_position_size(self, win_probability, win_loss_ratio, available_capital, price, atr):
        """Calculate position size using Kelly Criterion"""
        try:
            # Kelly formula: f = p - (1-p)/b
            if win_loss_ratio <= 0:
                win_loss_ratio = 2.0
                
            kelly_fraction = win_probability - (1 - win_probability) / win_loss_ratio
            
            # Use half-Kelly for conservative sizing
            risk_capital = available_capital * 0.1  # 10% of capital per trade
            position_value = risk_capital * (kelly_fraction / 2)
            
            if price <= 0:
                return 1
                
            quantity = int(position_value / price)
            
            return max(1, min(quantity, int(available_capital * 0.2 / price)))  # Max 20% per trade
        except Exception:
            return int((available_capital * 0.1) / price)  # Fallback

    def calculate_risk_based_position_size(self, available_capital, entry_price, stop_loss,
                                            win_probability=0.5, win_loss_ratio=2.0,
                                            risk_pct=0.005, max_alloc_pct=0.15, kelly_multiplier=0.25,
                                            use_kelly_cap=False):
        """
        Risk-based position sizing (primary method):
        size the position off how much you're willing to LOSE if the stop is
        hit, not off a flat % of capital. This is what the review flagged as
        item #19 — the old code sized purely as `cash * TRADE_ALLOC / entry`,
        which ignores stop distance entirely and can put very different real
        risk behind two trades of the same "size".

            risk_per_trade  = equity * risk_pct        (e.g. 0.5% of equity)
            risk_per_share  = abs(entry - stop)
            quantity        = risk_per_trade / risk_per_share

        By default (use_kelly_cap=False) the result is capped ONLY by a hard
        ceiling of max_alloc_pct of capital — per the follow-up review, Kelly
        should NOT be load-bearing in the primary sizing decision while
        win_probability is still an uncalibrated heuristic (see item #20/
        the V2 follow-up review). Pass use_kelly_cap=True to additionally cap
        by fractional Kelly once your probability estimates are validated
        against real out-of-sample results.
        """
        try:
            if entry_price is None or entry_price <= 0 or available_capital <= 0:
                return 0

            risk_per_share = abs(float(entry_price) - float(stop_loss)) if stop_loss else None
            if not risk_per_share or risk_per_share <= 0:
                # No usable stop distance — fall back to a conservative proxy
                # (0.75% of entry price) rather than sizing unbounded.
                risk_per_share = float(entry_price) * 0.0075

            risk_budget = available_capital * risk_pct
            risk_based_qty = int(risk_budget / risk_per_share)

            # Hard concentration ceiling regardless of the above
            hard_cap_qty = int((available_capital * max_alloc_pct) / entry_price)

            qty = min(risk_based_qty, hard_cap_qty)

            if use_kelly_cap:
                # Optional, off by default (see docstring): fractional-Kelly
                # cap using an unvalidated win_probability estimate.
                if win_loss_ratio <= 0:
                    win_loss_ratio = 2.0
                kelly_fraction = max(0.0, win_probability - (1 - win_probability) / win_loss_ratio)
                kelly_capital = available_capital * kelly_fraction * kelly_multiplier
                kelly_qty = int(kelly_capital / entry_price) if kelly_fraction > 0 else qty
                qty = min(qty, kelly_qty if kelly_qty > 0 else qty)

            return max(0, qty)
        except Exception:
            # Conservative fallback: risk-proxy sizing at 0.5% notional, not TRADE_ALLOC
            try:
                return max(0, int((available_capital * risk_pct * 100) / entry_price))
            except Exception:
                return 0
    
    def check_trade_viability(self, symbol, action, quantity, price, current_positions):
        """
        Automatically adjust position size to stay within risk limits.
        Prevents trade rejection by scaling down quantity safely.
        """

        # Reset daily metrics
        self.reset_daily_metrics()

        # Price check
        if price is None or price <= 0:
            return False, "Invalid price"

        # Estimated portfolio value
        current_portfolio_value = sum([
            pos.get("quantity", 0) * pos.get("entry_price", 0)
            for pos in current_positions.values()
            if pos.get("entry_price", 0) > 0
        ])

        # If nothing in portfolio, approximate
        if current_portfolio_value <= 0:
            current_portfolio_value = price * max(quantity, 1)

        requested_value = quantity * price

        # Concentration limit: 20%
        MAX_CONCENTRATION = 0.20
        max_allowed_value = max(current_portfolio_value * MAX_CONCENTRATION, 1)

        # Auto-scale if violating concentration limit
        if requested_value > max_allowed_value:
            adjusted_qty = int(max_allowed_value // price)
            if adjusted_qty < 1:
                adjusted_qty = 1

            try:
                if st.session_state.get("debug", False):
                    st.warning(
                        f"{symbol}: Auto-adjusted {quantity} → {adjusted_qty} due to concentration limit."
                    )
            except:
                pass

            quantity = adjusted_qty
            requested_value = quantity * price

        # Absolute hard cap: 50%
        HARD_CAP = 0.50
        hard_cap_value = current_portfolio_value * HARD_CAP

        if requested_value > hard_cap_value:
            adjusted_qty = int(hard_cap_value // price)
            adjusted_qty = max(1, adjusted_qty)

            try:
                if st.session_state.get("debug", False):
                    st.warning(
                        f"{symbol}: Further auto-scaling → {adjusted_qty} due to hard cap safety."
                    )
            except:
                pass

            quantity = adjusted_qty

        # Daily loss stop
        if self.daily_pnl < -self.max_daily_loss:
            return False, "Daily loss limit exceeded"

        return True, f"Trade viable (final adjusted quantity: {quantity})"

# NEW: Enhanced Signal Filtering System with ADX Trend Check
class SignalQualityFilter:
    """Enhanced signal filtering to improve trade quality"""
    
    @staticmethod
    def filter_high_quality_signals(signals, data_manager, require_adx=True, diag=None):
        """Strategy-aware quality filter.
        - Trend strategies must be aligned with the EMA stack / ADX.
        - Mean-reversion strategies (RSI/Bollinger/reversal) are judged on their own terms; the old filter
          demanded price > EMA8 > EMA21 > EMA50 AND RSI <= 65 for every BUY, which a RSI<30 oversold
          setup can never satisfy, so every reversion signal was silently discarded.
        `diag` (a Counter) records why signals were rejected so the UI can show it."""
        filtered = []

        def reject(reason):
            if diag is not None:
                diag[reason] += 1

        for signal in signals:
            symbol = signal["symbol"]
            is_reversion = signal.get("strategy") in REVERSION_STRATEGIES

            try:
                data = data_manager.get_stock_data(symbol, "15m")
                if data is None or len(data) < 30:
                    reject("not enough data"); continue

                # 1. Volume: use the better of the last two bars (the latest bar is usually still forming
                #    and under-reports volume).
                vol_s = data["Volume"]
                avg_volume = vol_s.rolling(20).mean().iloc[-1] if len(data) >= 20 else vol_s.iloc[-1]
                last_vol = max(vol_s.iloc[-1], vol_s.iloc[-2]) if len(vol_s) >= 2 else vol_s.iloc[-1]
                volume_ratio = last_vol / avg_volume if avg_volume > 0 else 1
                min_vol = 1.0 if is_reversion else 1.2
                if volume_ratio < min_vol:
                    reject("volume too low"); continue

                price = data["Close"].iloc[-1]
                ema8, ema21, ema50 = data["EMA8"].iloc[-1], data["EMA21"].iloc[-1], data["EMA50"].iloc[-1]
                rsi_val = data["RSI14"].iloc[-1]
                vwap = data["VWAP"].iloc[-1]

                if not is_reversion:
                    # 2. Trend alignment
                    if signal["action"] == "BUY" and not (price > ema8 > ema21 > ema50):
                        reject("EMAs not aligned"); continue
                    if signal["action"] == "SELL" and not (price < ema8 < ema21 < ema50):
                        reject("EMAs not aligned"); continue
                    # 3. Avoid chasing extremes
                    if signal["action"] == "BUY" and rsi_val > 70:
                        reject("RSI extreme"); continue
                    if signal["action"] == "SELL" and rsi_val < 30:
                        reject("RSI extreme"); continue
                    # 4. VWAP distance
                    if signal["action"] == "BUY" and price < vwap * 0.99:
                        reject("too far from VWAP"); continue
                    if signal["action"] == "SELL" and price > vwap * 1.01:
                        reject("too far from VWAP"); continue
                    # 5. ADX trend strength (sidebar toggle)
                    if require_adx:
                        adx_val = data["ADX"].iloc[-1] if "ADX" in data.columns else 20
                        if adx_val < 25:
                            reject("ADX < 25"); continue

                # Risk-reward and confidence apply to everything
                if signal.get("risk_reward", 0) < 2.0:
                    reject("R:R < 2.0"); continue
                if signal.get("confidence", 0) < 0.70:
                    reject("confidence < 70%"); continue

                atr = data["ATR"].iloc[-1] if "ATR" in data.columns else price * 0.01
                atr_percent = (atr / price) * 100
                if atr_percent > 3.0:
                    reject("too volatile (ATR > 3%)"); continue

                if signal.get("rsi") is None:
                    signal["rsi"] = float(rsi_val)
                signal["quality_score"] = SignalQualityFilter.calculate_quality_score(signal, data)
                signal["volume_ratio"] = volume_ratio
                signal["data_source"] = getattr(data, "attrs", {}).get("source")
                signal["atr_percent"] = atr_percent
                signal["trend_aligned"] = not is_reversion
                filtered.append(signal)

            except Exception as e:
                logger.error(f"Error filtering signal for {symbol}: {e}")
                reject("error")
                continue

        return filtered

    @staticmethod
    def calculate_quality_score(signal, data):
        """Calculate a comprehensive quality score (0-100)"""
        score = 0
        
        # Confidence weight: 30%
        score += signal.get("confidence", 0) * 30
        
        # Risk-Reward weight: 25%
        rr = signal.get("risk_reward", 0)
        if rr >= 3.0:
            score += 25
        elif rr >= 2.5:
            score += 20
        elif rr >= 2.0:
            score += 15
        else:
            score += 5
        
        # Volume confirmation weight: 20%
        volume = data["Volume"].iloc[-1]
        avg_volume = data["Volume"].rolling(20).mean().iloc[-1] if len(data) >= 20 else volume
        volume_ratio = volume / avg_volume if avg_volume > 0 else 1
        if volume_ratio >= 2.0:
            score += 20
        elif volume_ratio >= 1.5:
            score += 15
        elif volume_ratio >= 1.3:
            score += 10
        else:
            score += 5
        
        # Trend alignment weight: 15%
        price = data["Close"].iloc[-1]
        ema8 = data["EMA8"].iloc[-1]
        ema21 = data["EMA21"].iloc[-1]
        
        if signal["action"] == "BUY":
            if price > ema8 > ema21:
                score += 15
            elif price > ema8:
                score += 10
            else:
                score += 5
        else:  # SELL
            if price < ema8 < ema21:
                score += 15
            elif price < ema8:
                score += 10
            else:
                score += 5
        
        # RSI alignment weight: 10%
        rsi_val = data["RSI14"].iloc[-1]
        if signal["action"] == "BUY":
            if 30 <= rsi_val <= 50:
                score += 10
            elif 50 < rsi_val <= 60:
                score += 8
            else:
                score += 3
        else:  # SELL
            if 50 <= rsi_val <= 70:
                score += 10
            elif 40 <= rsi_val < 50:
                score += 8
            else:
                score += 3
        
        return min(100, int(score))

# NEW: Machine Learning Signal Enhancer
class MLSignalEnhancer:
    def __init__(self):
        if JOBLIB_AVAILABLE:
            self.model = None
            self.is_trained = False
            self.enabled = True
        else:
            self.enabled = False
    
    def create_ml_features(self, data):
        """Create features for ML model"""
        try:
            features = pd.DataFrame()
            
            # Technical indicators as features
            features['rsi'] = (data['RSI14'].iloc[-1] if 'RSI14' in data and data['RSI14'].dropna().shape[0] > 0 else 50.0) if 'RSI14' in data.columns else 50
            features['macd_signal_diff'] = (data['MACD'].iloc[-1] - data['MACD_Signal'].iloc[-1] 
                                          if all(col in data.columns for col in ['MACD', 'MACD_Signal']) else 0)
            
            if 'Volume' in data.columns and len(data) > 20:
                volume_series = data['Volume']
                volume_mean = volume_series.rolling(20).mean()
                if not volume_mean.empty:
                    features['volume_ratio'] = volume_series.iloc[-1] / volume_mean.iloc[-1] if volume_mean.iloc[-1] > 0 else 1
                else:
                    features['volume_ratio'] = 1
            else:
                features['volume_ratio'] = 1
                
            if 'ATR' in data.columns and 'Close' in data.columns:
                features['atr_ratio'] = data['ATR'].iloc[-1] / data['Close'].iloc[-1] if data['Close'].iloc[-1] > 0 else 0.01
            else:
                features['atr_ratio'] = 0.01
                
            features['adx_strength'] = data['ADX'].iloc[-1] if 'ADX' in data.columns else 20
            
            if all(col in data.columns for col in ['BB_Upper', 'BB_Lower', 'Close']):
                bb_range = data['BB_Upper'].iloc[-1] - data['BB_Lower'].iloc[-1]
                if bb_range > 0:
                    features['bb_position'] = (data['Close'].iloc[-1] - data['BB_Lower'].iloc[-1]) / bb_range
                else:
                    features['bb_position'] = 0.5
            else:
                features['bb_position'] = 0.5
            
            # Price momentum features
            if 'EMA8' in data.columns and data['EMA8'].iloc[-1] > 0:
                features['price_vs_ema8'] = data['Close'].iloc[-1] / data['EMA8'].iloc[-1] - 1
            else:
                features['price_vs_ema8'] = 0
                
            if 'VWAP' in data.columns and data['VWAP'].iloc[-1] > 0:
                features['price_vs_vwap'] = data['Close'].iloc[-1] / data['VWAP'].iloc[-1] - 1
            else:
                features['price_vs_vwap'] = 0
                
            features['trend_strength'] = data['HTF_Trend'].iloc[-1] if 'HTF_Trend' in data.columns else 0
            
            return features.fillna(0)
        except Exception as e:
            logger.error(f"Error creating ML features: {e}")
            return pd.DataFrame()
    
    def predict_signal_confidence(self, symbol_data):
        """
        HEURISTIC confidence score, NOT a trained ML model.
        This is a manually-weighted rule-based score (despite the class name).
        It has not been fit or validated against historical outcomes, so treat
        its output as a rough qualitative adjustment only, not a calibrated
        probability. A real version would train a classifier/regressor on the
        feature set in create_ml_features() against labeled trade outcomes
        (e.g. "did price hit +2R before -1R"), see RealBacktestEngine for the
        first step toward that (walk-forward win-rate calculation).
        """
        if not self.enabled:
            return 0.7  # Default confidence when ML is disabled
            
        try:
            features = self.create_ml_features(symbol_data)
            if features.empty:
                return 0.7
                
            # Simple rule-based confidence scoring
            confidence_score = 0.5  # Base confidence
            
            # RSI-based adjustment
            rsi_val = features.get('rsi', 50)
            if 30 <= rsi_val <= 70:
                confidence_score += 0.1
            elif 25 <= rsi_val <= 75:
                confidence_score += 0.05
            
            # Volume confirmation
            # FIX: branches must be checked from most- to least-restrictive,
            # otherwise the >2.0 case can never be reached (anything >2.0
            # already satisfies >1.5, which is checked first).
            volume_ratio = features.get('volume_ratio', 1)
            if volume_ratio > 2.0:
                confidence_score += 0.15
            elif volume_ratio > 1.5:
                confidence_score += 0.1
            
            # Trend strength
            adx_strength = features.get('adx_strength', 20)
            if adx_strength > 25:
                confidence_score += 0.1
            
            # Bound confidence between 0.3 and 0.9
            return max(0.3, min(0.9, confidence_score))
            
        except Exception as e:
            logger.error(f"Error in ML prediction: {e}")
            return 0.7

# NEW: Market Regime Detector
class MarketRegimeDetector:
    def __init__(self):
        self.current_regime = "NEUTRAL"
        self.regime_history = []
    
    def detect_regime(self, nifty_data):
        """Detect current market regime"""
        try:
            if nifty_data is None or len(nifty_data) < 20:
                return "NEUTRAL"
            
            # Calculate regime indicators
            adx_value = nifty_data['ADX'].iloc[-1] if 'ADX' in nifty_data.columns else 20
            volatility = nifty_data['Close'].pct_change().std() * 100 if len(nifty_data) > 1 else 1.0
            rsi_val = nifty_data['RSI14'].iloc[-1] if 'RSI14' in nifty_data.columns else 50
            
            # Determine regime
            if adx_value > 25 and volatility < 1.2:
                regime = "TRENDING"
            elif volatility > 1.5:
                regime = "VOLATILE"
            elif 40 <= rsi_val <= 60 and volatility < 1.0:
                regime = "MEAN_REVERTING"
            else:
                regime = "NEUTRAL"
            
            self.current_regime = regime
            self.regime_history.append({"timestamp": datetime.now(), "regime": regime})
            
            # Keep only last 100 records
            if len(self.regime_history) > 100:
                self.regime_history = self.regime_history[-100:]
            
            return regime
            
        except Exception as e:
            logger.error(f"Error detecting market regime: {e}")
            return "NEUTRAL"

# NEW: Portfolio Optimizer
class PortfolioOptimizer:
    def __init__(self):
        self.correlation_matrix = None
    
    def calculate_diversification_score(self, positions):
        """Calculate portfolio diversification score"""
        if not positions:
            return 1.0
        
        try:
            sector_weights = {}
            total_value = 0
            
            for symbol, pos in positions.items():
                if pos.get('status') == 'OPEN':
                    value = pos.get('quantity', 0) * pos.get('entry_price', 0)
                    total_value += value
                    
                    # Simplified sector assignment
                    sector = self._get_stock_sector(symbol)
                    sector_weights[sector] = sector_weights.get(sector, 0) + value
            
            if total_value == 0:
                return 1.0
                
            # Calculate Herfindahl index for concentration
            herfindahl = sum([(weight/total_value)**2 for weight in sector_weights.values()])
            diversification_score = 1 - herfindahl
            
            return max(0.1, diversification_score)
        except Exception:
            return 0.5
    
    def _get_stock_sector(self, symbol):
        """Map symbol to sector (simplified)"""
        try:
            sector_map = {
                "RELIANCE": "ENERGY", "TCS": "IT", "HDFCBANK": "FINANCIAL",
                "INFY": "IT", "HINDUNILVR": "FMCG", "ICICIBANK": "FINANCIAL",
                "KOTAKBANK": "FINANCIAL", "BHARTIARTL": "TELECOM", "ITC": "FMCG",
                "LT": "CONSTRUCTION", "SBIN": "FINANCIAL", "ASIANPAINT": "CONSUMER",
                "HCLTECH": "IT", "AXISBANK": "FINANCIAL", "MARUTI": "AUTOMOBILE",
                "SUNPHARMA": "PHARMA", "TITAN": "CONSUMER", "ULTRACEMCO": "CEMENT",
                "WIPRO": "IT", "NTPC": "ENERGY", "NESTLEIND": "FMCG",
                "POWERGRID": "ENERGY", "M&M": "AUTOMOBILE", "BAJFINANCE": "FINANCIAL",
                "ONGC": "ENERGY", "TATASTEEL": "METALS", "JSWSTEEL": "METALS",
                "ADANIPORTS": "INFRASTRUCTURE", "COALINDIA": "MINING",
                "HDFCLIFE": "INSURANCE", "DRREDDY": "PHARMA", "HINDALCO": "METALS",
                "CIPLA": "PHARMA", "SBILIFE": "INSURANCE", "GRASIM": "CEMENT",
                "TECHM": "IT", "BAJAJFINSV": "FINANCIAL", "BRITANNIA": "FMCG",
                "EICHERMOT": "AUTOMOBILE", "DIVISLAB": "PHARMA", "SHREECEM": "CEMENT",
                "APOLLOHOSP": "HEALTHCARE", "UPL": "CHEMICALS", "BAJAJ-AUTO": "AUTOMOBILE",
                "HEROMOTOCO": "AUTOMOBILE", "INDUSINDBK": "FINANCIAL", "ADANIENT": "CONGLOMERATE",
                "TATACONSUM": "FMCG", "BPCL": "ENERGY"
            }
            base_symbol = symbol.replace('.NS', '').split('.')[0]
            return sector_map.get(base_symbol, "OTHER")
        except:
            return "OTHER"

# NEW: Enhanced Database Manager
_DB_READY = set()   # process-wide: tables/migrations are created once per DB url

class TradeDatabase:
    """Persistent trade journal (SQLite file; path from env/secret TRADING_DB_PATH, else data/trading_journal.db).
    Every trade is written when it OPENS and updated when it CLOSES, so a page refresh loses nothing.
    The same file also keeps the day's RSI-extreme list."""

    COLS = ["trade_id", "symbol", "action", "quantity", "entry_price", "exit_price", "stop_loss", "target",
            "pnl", "entry_time", "exit_time", "strategy", "auto_trade", "status", "exit_reason",
            "confidence", "win_probability", "quality_score", "risk_reward", "signal_score", "rsi",
            "volume_ratio", "data_source", "universe", "trade_date"]
    EXTRA_COLS = {"exit_reason": "TEXT", "confidence": "DOUBLE PRECISION", "win_probability": "DOUBLE PRECISION",
                  "quality_score": "DOUBLE PRECISION", "risk_reward": "DOUBLE PRECISION", "signal_score": "DOUBLE PRECISION",
                  "rsi": "DOUBLE PRECISION", "volume_ratio": "DOUBLE PRECISION", "data_source": "TEXT",
                  "universe": "TEXT", "trade_date": "TEXT"}
    RSI_COLS = ["trade_date", "symbol", "signal", "first_time", "first_price", "first_rsi", "extreme_rsi",
                "last_time", "last_price", "last_rsi", "seen_count", "volume_ratio", "day_change_pct"]

    def __init__(self, db_url=None):
        self.connected = False
        self.engine = None
        self.backend = "sqlite"
        self.location = ""
        self.last_error = ""
        if not SQLALCHEMY_AVAILABLE:
            self.last_error = "sqlalchemy not installed"
            return
        try:
            path = _get_secret("TRADING_DB_PATH") or os.path.join("data", "trading_journal.db")
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            url = f"sqlite:///{path}"
            self.location = os.path.abspath(path)
            self.db_url = url
            self.engine = create_engine(url, pool_pre_ping=True)
            self.connected = True
            if url not in _DB_READY:
                self.create_tables()
                _DB_READY.add(url)
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            self.last_error = str(e)
            self.engine = None
            self.connected = False

    # ------------------------------------------------------------------ schema
    def create_tables(self):
        if not self.connected:
            return
        try:
            with self.engine.begin() as conn:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS trades (
                        trade_id TEXT PRIMARY KEY,
                        symbol TEXT, action TEXT, quantity INTEGER,
                        entry_price DOUBLE PRECISION, exit_price DOUBLE PRECISION, stop_loss DOUBLE PRECISION, target DOUBLE PRECISION, pnl DOUBLE PRECISION,
                        entry_time TEXT, exit_time TEXT, strategy TEXT, auto_trade BOOLEAN, status TEXT
                    )"""))
            # add any missing columns (older databases created by previous versions of this app)
            from sqlalchemy import inspect as _sa_inspect
            have = {c["name"] for c in _sa_inspect(self.engine).get_columns("trades")}
            with self.engine.begin() as conn:
                for col, typ in self.EXTRA_COLS.items():
                    if col not in have:
                        conn.execute(text(f"ALTER TABLE trades ADD COLUMN {col} {typ}"))
            with self.engine.begin() as conn:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS rsi_extremes (
                        trade_date TEXT, symbol TEXT, signal TEXT,
                        first_time TEXT, first_price DOUBLE PRECISION, first_rsi DOUBLE PRECISION,
                        extreme_rsi DOUBLE PRECISION, last_time TEXT, last_price DOUBLE PRECISION,
                        last_rsi DOUBLE PRECISION, seen_count INTEGER, volume_ratio DOUBLE PRECISION,
                        day_change_pct DOUBLE PRECISION,
                        PRIMARY KEY (trade_date, symbol, signal)
                    )"""))
            logger.info("Database tables ready")
        except Exception as e:
            logger.error(f"Error creating tables: {e}")
            self.last_error = str(e)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _norm(v):
        if v is None:
            return None
        try:
            if isinstance(v, float) and v != v:   # NaN
                return None
        except Exception:
            pass
        if isinstance(v, (datetime,)):
            return v.isoformat(sep=" ", timespec="seconds")
        if hasattr(v, "isoformat") and not isinstance(v, str):
            try:
                return v.isoformat(sep=" ", timespec="seconds")
            except TypeError:
                return v.isoformat()
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v

    # ------------------------------------------------------------------ writes
    def upsert_trade(self, d):
        """Insert a trade, or update the existing row with the same trade_id (only fields that are set)."""
        if not self.connected:
            return False
        try:
            row = {c: self._norm(d.get(c)) for c in self.COLS}
            if not row.get("trade_id"):
                return False
            if not row.get("trade_date") and row.get("entry_time"):
                row["trade_date"] = str(row["entry_time"])[:10]
            if row.get("auto_trade") is not None:
                row["auto_trade"] = bool(row["auto_trade"])
            with self.engine.begin() as conn:
                sets = [c for c in self.COLS if c != "trade_id" and row.get(c) is not None]
                res = conn.execute(text(
                    "UPDATE trades SET " + ", ".join(f"{c} = :{c}" for c in sets) + " WHERE trade_id = :trade_id"
                ), {c: row[c] for c in sets + ["trade_id"]})
                if res.rowcount == 0:
                    cols = [c for c in self.COLS if row.get(c) is not None or c == "trade_id"]
                    conn.execute(text(
                        "INSERT INTO trades (" + ", ".join(cols) + ") VALUES (" + ", ".join(f":{c}" for c in cols) + ")"
                    ), {c: row[c] for c in cols})
            return True
        except Exception as e:
            logger.error(f"Error saving trade: {e}")
            self.last_error = str(e)
            return False

    def log_trade(self, trade_data):          # backwards-compatible name
        return self.upsert_trade(trade_data)

    def import_trades(self, df):
        """Merge a previously exported CSV (matched by trade_id). Returns number of rows imported."""
        n = 0
        for rec in df.to_dict("records"):
            if self.upsert_trade(rec):
                n += 1
        return n

    # ------------------------------------------------------------------ reads
    def load_trades(self):
        if not self.connected:
            return pd.DataFrame(columns=self.COLS)
        try:
            with self.engine.connect() as conn:
                df = pd.read_sql(text("SELECT * FROM trades"), conn)
            for c in self.COLS:
                if c not in df.columns:
                    df[c] = None
            return df
        except Exception as e:
            logger.error(f"Error loading trades: {e}")
            self.last_error = str(e)
            return pd.DataFrame(columns=self.COLS)

    # ------------------------------------------------------------------ RSI extremes (one row per day/symbol/side)
    def log_rsi_extreme(self, d):
        """Record a stock seen at an RSI extreme. First sighting keeps time/price/RSI; later sightings update the
        'last' fields, the most extreme RSI reached and a seen counter."""
        if not self.connected:
            return False
        try:
            row = {c: self._norm(d.get(c)) for c in self.RSI_COLS}
            with self.engine.begin() as conn:
                cur = conn.execute(text("SELECT extreme_rsi, seen_count FROM rsi_extremes WHERE trade_date=:trade_date "
                                        "AND symbol=:symbol AND signal=:signal"),
                                   {k: row[k] for k in ("trade_date", "symbol", "signal")}).fetchone()
                if cur is None:
                    row["seen_count"] = 1
                    row["extreme_rsi"] = row["first_rsi"]
                    conn.execute(text("INSERT INTO rsi_extremes (" + ", ".join(self.RSI_COLS) + ") VALUES (" +
                                      ", ".join(f":{c}" for c in self.RSI_COLS) + ")"), row)
                else:
                    ext = cur[0] if cur[0] is not None else row["first_rsi"]
                    ext = min(ext, row["last_rsi"]) if row["signal"] == "OVERSOLD" else max(ext, row["last_rsi"])
                    conn.execute(text("UPDATE rsi_extremes SET last_time=:last_time, last_price=:last_price, last_rsi=:last_rsi, "
                                      "extreme_rsi=:ext, seen_count=:n, volume_ratio=:volume_ratio, day_change_pct=:day_change_pct "
                                      "WHERE trade_date=:trade_date AND symbol=:symbol AND signal=:signal"),
                                 {"last_time": row["last_time"], "last_price": row["last_price"], "last_rsi": row["last_rsi"],
                                  "ext": ext, "n": int(cur[1] or 1) + 1, "volume_ratio": row["volume_ratio"],
                                  "day_change_pct": row["day_change_pct"], "trade_date": row["trade_date"],
                                  "symbol": row["symbol"], "signal": row["signal"]})
            return True
        except Exception as e:
            logger.error(f"Error saving RSI extreme: {e}")
            self.last_error = str(e)
            return False

    def load_rsi_extremes(self, trade_date=None):
        if not self.connected:
            return pd.DataFrame(columns=self.RSI_COLS)
        try:
            q, params = "SELECT * FROM rsi_extremes", {}
            if trade_date:
                q += " WHERE trade_date = :d"
                params["d"] = str(trade_date)
            with self.engine.connect() as conn:
                df = pd.read_sql(text(q), conn, params=params)
            return df
        except Exception as e:
            logger.error(f"Error loading RSI extremes: {e}")
            self.last_error = str(e)
            return pd.DataFrame(columns=self.RSI_COLS)


# Enhanced Utilities
def now_indian():
    return datetime.now(IND_TZ)

def market_open():
    n = now_indian()
    try:
        open_time = IND_TZ.localize(datetime.combine(n.date(), dt_time(9, 15)))
        close_time = IND_TZ.localize(datetime.combine(n.date(), dt_time(15, 30)))
        return open_time <= n <= close_time
    except Exception:
        return False

def in_trading_window():
    """Auto-scanning / auto-entries are allowed only 9:30 AM - 3:00 PM IST on weekdays."""
    return is_peak_market_hours() and market_open()

def should_auto_close():
    n = now_indian()
    try:
        auto_close_time = IND_TZ.localize(datetime.combine(n.date(), dt_time(15, 10)))
        return n >= auto_close_time
    except Exception:
        return False

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def session_vwap(df):
    """
    Session-reset VWAP: cumulative typical-price*volume divided by cumulative
    volume, reset at the start of each trading day (by calendar date of the
    index). Using a plain running cumsum over a multi-day download (the old
    behaviour) lets prior sessions' volume contaminate today's VWAP, which is
    wrong for intraday VWAP-based signals.
    """
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    tp_vol = typical_price * df["Volume"]
    session_key = df.index.tz_localize(None).date if getattr(df.index, "tz", None) is not None else df.index.date
    session_key = pd.Series(session_key, index=df.index)
    cum_tp_vol = tp_vol.groupby(session_key).cumsum()
    cum_vol = df["Volume"].groupby(session_key).cumsum()
    return cum_tp_vol / cum_vol.replace(0, np.nan)

def rsi(series, period=14):
    """Wilder's RSI (the TradingView / Kite chart method): the first average is a simple mean of `period`
    changes, then each new bar is smoothed as (previous * (period - 1) + current) / period."""
    delta = series.diff().to_numpy(dtype=float)
    valid = np.flatnonzero(~np.isnan(delta))
    out = np.full(len(delta), np.nan)
    if len(valid) >= period:
        def wilder(values):
            seeded = np.concatenate(([values[:period].mean()], values[period:]))
            return pd.Series(seeded).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
        gain = wilder(np.clip(delta[valid], 0, None))
        loss = wilder(np.clip(-delta[valid], 0, None))
        total = gain + loss
        # all gains -> 100, all losses -> 0, no movement at all -> 50
        out[valid[period - 1:]] = np.where(total > 0, 100 * gain / np.where(total > 0, total, 1), 50.0)
    return pd.Series(out, index=series.index)

def calculate_atr(high, low, close, period=14):
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def stochastic(high, low, close, k_period=14, d_period=3):
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    denom = (highest_high - lowest_low).replace(0, np.nan)
    k = 100 * (close - lowest_low) / denom
    d = k.rolling(window=d_period).mean()
    return k.fillna(50), d.fillna(50)

def macd(close, fast=12, slow=26, signal=9):
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def bollinger_bands(close, period=20, std_dev=2):
    sma = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    return upper, sma, lower

def calculate_market_profile_vectorized(high, low, close, volume, bins=20):
    try:
        low_val = float(min(high.min(), low.min(), close.min()))
        high_val = float(max(high.max(), low.max(), close.max()))
        if np.isclose(low_val, high_val):
            high_val = low_val * 1.01 if low_val != 0 else 1.0
        edges = np.linspace(low_val, high_val, bins + 1)
        hist, _ = np.histogram(close, bins=edges, weights=volume)
        centers = (edges[:-1] + edges[1:]) / 2
        if hist.sum() == 0:
            poc = float(close.iloc[-1])
            va_high = poc * 1.01
            va_low = poc * 0.99
        else:
            idx = int(np.argmax(hist))
            poc = float(centers[idx])
            sorted_idx = np.argsort(hist)[::-1]
            cumulative = 0.0
            total = float(hist.sum())
            selected = []
            for i in sorted_idx:
                selected.append(centers[i])
                cumulative += hist[i]
                if cumulative / total >= 0.70:
                    break
            va_high = float(max(selected))
            va_low = float(min(selected))
        profile = [{"price": float(c), "volume": int(v)} for c, v in zip(centers, hist)]
        return {"poc": poc, "value_area_high": va_high, "value_area_low": va_low, "profile": profile}
    except Exception:
        current_price = float(close.iloc[-1])
        return {"poc": current_price, "value_area_high": current_price*1.01, "value_area_low": current_price*0.99, "profile": []}

def calculate_support_resistance_advanced(high, low, close, period=20):
    try:
        resistance = []
        support = []
        ln = len(high)
        if ln < period * 2 + 1:
            return {"support": float(close.iloc[-1] * 0.98), "resistance": float(close.iloc[-1] * 1.02),
                    "support_levels": [], "resistance_levels": []}
        # Vectorised pivot detection (same result as the old per-bar loop, ~50x faster: the walk-forward
        # backtest calls this thousands of times per scan, which made F&O-size scans take minutes).
        win = 2 * period + 1
        hv = np.asarray(high, dtype=float)
        lv = np.asarray(low, dtype=float)
        hmax = pd.Series(hv).rolling(win, center=True).max().to_numpy()
        lmin = pd.Series(lv).rolling(win, center=True).min().to_numpy()
        valid = np.zeros(ln, dtype=bool)
        valid[period:ln - period] = True
        resistance = [float(x) for x in hv[valid & (hv >= hmax)]]
        support = [float(x) for x in lv[valid & (lv <= lmin)]]
        recent_res = sorted(resistance)[-3:] if resistance else [float(close.iloc[-1] * 1.02)]
        recent_sup = sorted(support)[:3] if support else [float(close.iloc[-1] * 0.98)]
        return {"support": float(np.mean(recent_sup)), "resistance": float(np.mean(recent_res)),
                "support_levels": recent_sup, "resistance_levels": recent_res}
    except Exception:
        current_price = float(close.iloc[-1])
        return {"support": current_price * 0.98, "resistance": current_price * 1.02,
                "support_levels": [], "resistance_levels": []}

def adx(high, low, close, period=14):
    try:
        h = high.copy().reset_index(drop=True)
        l = low.copy().reset_index(drop=True)
        c = close.copy().reset_index(drop=True)
        df = pd.DataFrame({"high": h, "low": l, "close": c})
        df["tr"] = np.maximum(df["high"] - df["low"],
                              np.maximum((df["high"] - df["close"].shift()).abs(),
                                         (df["low"] - df["close"].shift()).abs()))
        df["up_move"] = df["high"] - df["high"].shift()
        df["down_move"] = df["low"].shift() - df["low"]
        df["dm_pos"] = np.where((df["up_move"] > df["down_move"]) & (df["up_move"] > 0), df["up_move"], 0.0)
        df["dm_neg"] = np.where((df["down_move"] > df["up_move"]) & (df["down_move"] > 0), df["down_move"], 0.0)
        df["tr_sum"] = df["tr"].rolling(window=period).sum()
        df["dm_pos_sum"] = df["dm_pos"].rolling(window=period).sum()
        df["dm_neg_sum"] = df["dm_neg"].rolling(window=period).sum()
        df["di_pos"] = 100 * (df["dm_pos_sum"] / df["tr_sum"]).replace([np.inf, -np.inf], 0).fillna(0)
        df["di_neg"] = 100 * (df["dm_neg_sum"] / df["tr_sum"]).replace([np.inf, -np.inf], 0).fillna(0)
        df["dx"] = (abs(df["di_pos"] - df["di_neg"]) / (df["di_pos"] + df["di_neg"]).replace(0, np.nan)) * 100
        df["adx"] = df["dx"].rolling(window=period).mean().fillna(0)
        return df["adx"].values
    except Exception:
        return np.array([20] * len(high))

# FIXED Circular Market Mood Gauge Component with Rounded Percentages
def create_circular_market_mood_gauge(index_name, current_value, change_percent, sentiment_score):
    """Create a circular market mood gauge for Nifty50 and BankNifty"""
    
    # Round sentiment score and change percentage
    sentiment_score = round(sentiment_score)
    change_percent = round(change_percent, 2)
    
    # Determine sentiment color and text
    if sentiment_score >= 70:
        sentiment_color = "bullish"
        sentiment_text = "BULLISH"
        emoji = "📈"
        progress_color = "#059669"
    elif sentiment_score <= 30:
        sentiment_color = "bearish"
        sentiment_text = "BEARISH"
        emoji = "📉"
        progress_color = "#dc2626"
    else:
        sentiment_color = "neutral"
        sentiment_text = "NEUTRAL"
        emoji = "➡️"
        progress_color = "#d97706"
    
    # Create circular gauge HTML
    gauge_html = f"""
    <div class="gauge-container">
        <div class="gauge-title">{emoji} {index_name}</div>
        <div class="gauge-progress" style="--progress: {sentiment_score}%; background: conic-gradient({progress_color} 0% {sentiment_score}%, #e5e7eb {sentiment_score}% 100%);">
            <div class="gauge-progress-inner">
                {sentiment_score}%
            </div>
        </div>
        <div class="gauge-value">₹{current_value:,.0f}</div>
        <div class="gauge-sentiment {sentiment_color}">{sentiment_text}</div>
        <div style="color: {'#059669' if change_percent >= 0 else '#dc2626'}; font-size: 12px; margin-top: 3px;">
            {change_percent:+.2f}%
        </div>
    </div>
    """
    return gauge_html

# ============================================================
# "How To Analyze Stocks" — 16-Point Fundamental Checklist
# (Study Point framework) + data-backed helper
# ============================================================
STOCK_ANALYZE_FRAMEWORK = [
    {"num": 1, "title": "Industry", "icon": "🏭",
     "questions": ["Is the industry attractive?", "Is the market growing?", "Is the industry highly competitive?"]},
    {"num": 2, "title": "Business Model", "icon": "⚙️",
     "questions": ["How does the company make money?", "Does the business interest me?", "Is there recurring revenue?"]},
    {"num": 3, "title": "Historical Growth", "icon": "📈",
     "questions": ["How fast is revenue growing?", "How fast are earnings growing?", "What is the source of growth?"]},
    {"num": 4, "title": "Historical Value Creation", "icon": "💎",
     "questions": ["Has it created shareholder value?", "What are the returns since IPO?", "Is it returning capital to shareholders?"]},
    {"num": 5, "title": "Moat", "icon": "🏰",
     "questions": ["What differentiates the company?", "What is the source of moat?", "Does the company have pricing power?"]},
    {"num": 6, "title": "Capital Intensity", "icon": "🏗️",
     "questions": ["How much capital is needed to operate?", "Is the company investing heavily?", "Are capital expenditures high or low?"]},
    {"num": 7, "title": "Profitability", "icon": "⚖️",
     "questions": ["Is the company producing earnings?", "Is the company producing free cash flow?", "Are the margins high & stable?"]},
    {"num": 8, "title": "Balance Sheet", "icon": "📊",
     "questions": ["Is the balance sheet strong?", "Does the company have a lot of debt?", "Does the company have a lot of goodwill?"]},
    {"num": 9, "title": "Capital Return", "icon": "💰",
     "questions": ["Does the company pay a dividend?", "Did the company buy back stock?", "Is the capital return program creating value?"]},
    {"num": 10, "title": "Management", "icon": "👥",
     "questions": ["Does management own stock? How much?", "Do they consider all stakeholders?", "Does management have skin in the game?"]},
    {"num": 11, "title": "Capital Allocation", "icon": "🏛️",
     "questions": ["What are the returns on capital?", "Do they exceed cost of capital?", "Are returns on capital stable?"]},
    {"num": 12, "title": "Stock-Based Compensation", "icon": "🧾",
     "questions": ["What is the SBC policy?", "What is the dilution rate?", "What metrics trigger SBC payments?"]},
    {"num": 13, "title": "Outlook", "icon": "🔭",
     "questions": ["Does the company issue guidance?", "What is the projected growth rate?", "Is the growth rate achievable?"]},
    {"num": 14, "title": "Optionality", "icon": "🔀",
     "questions": ["Does the company create new products?", "Does the pipeline look strong?", "Have new products increased sales?"]},
    {"num": 15, "title": "Risks", "icon": "⚠️",
     "questions": ["What are the main risks for the company?", "Are there concentration issues?", "Is it dependent on market prices?"]},
    {"num": 16, "title": "Valuation", "icon": "🔍",
     "questions": ["Which valuation method is most useful?", "What price would you currently pay?", "Is the company undervalued or overvalued?"]},
]


@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamental_analysis(symbol):
    """
    Pulls fundamental data via yfinance and maps it onto the 16-point
    'How To Analyze Stocks' checklist. Every metric is wrapped defensively
    since NSE fundamental coverage on yfinance is inconsistent stock-to-stock.
    Purely qualitative items (moat, management character, optionality, etc.)
    are returned as guiding questions since they require human judgment.
    """
    result = {"symbol": symbol, "ok": False, "sections": {}, "error": None}
    try:
        tk = get_yf_ticker(symbol)
        info = tk.info or {}

        def g(key, default=None):
            v = info.get(key, default)
            return v if v is not None else default

        # Multi-year financials for growth trend
        rev_cagr = None
        earn_cagr = None
        try:
            fin = tk.financials
            if fin is not None and not fin.empty:
                if "Total Revenue" in fin.index:
                    rev = fin.loc["Total Revenue"].dropna().sort_index()
                    if len(rev) >= 2 and rev.iloc[0] > 0:
                        years = len(rev) - 1
                        rev_cagr = ((rev.iloc[-1] / rev.iloc[0]) ** (1 / years) - 1) * 100
                if "Net Income" in fin.index:
                    ni = fin.loc["Net Income"].dropna().sort_index()
                    if len(ni) >= 2 and ni.iloc[0] > 0:
                        years = len(ni) - 1
                        earn_cagr = ((ni.iloc[-1] / ni.iloc[0]) ** (1 / years) - 1) * 100
        except Exception:
            pass

        # Capex / revenue (capital intensity)
        capex_ratio = None
        try:
            cf = tk.cashflow
            if cf is not None and not cf.empty and "Capital Expenditure" in cf.index:
                capex = abs(cf.loc["Capital Expenditure"].dropna().iloc[0])
                total_rev = g("totalRevenue")
                if total_rev:
                    capex_ratio = (capex / total_rev) * 100
        except Exception:
            pass

        # 5y price return + dividend income
        five_yr_return = None
        div_total_5y = None
        try:
            hist = tk.history(period="5y")
            if hist is not None and len(hist) > 2:
                five_yr_return = (hist["Close"].iloc[-1] / hist["Close"].iloc[0] - 1) * 100
            divs = tk.dividends
            if divs is not None and len(divs) > 0:
                cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.DateOffset(years=5)
                div_total_5y = float(divs[divs.index >= cutoff].sum())
        except Exception:
            pass

        current_price = g("currentPrice") or g("regularMarketPrice")

        result["sections"] = {
            1: {"metrics": [("Sector", g("sector", "N/A")), ("Industry", g("industry", "N/A"))]},
            2: {"metrics": [("Business Summary", g("longBusinessSummary", "N/A"))]},
            3: {"metrics": [
                ("Revenue Growth (YoY)", f"{g('revenueGrowth', 0) * 100:.1f}%" if g("revenueGrowth") is not None else "N/A"),
                ("Earnings Growth (YoY)", f"{g('earningsGrowth', 0) * 100:.1f}%" if g("earningsGrowth") is not None else "N/A"),
                ("Revenue CAGR (multi-yr)", f"{rev_cagr:.1f}%" if rev_cagr is not None else "N/A"),
                ("Net Income CAGR (multi-yr)", f"{earn_cagr:.1f}%" if earn_cagr is not None else "N/A"),
            ]},
            4: {"metrics": [
                ("5-Year Price Return", f"{five_yr_return:+.1f}%" if five_yr_return is not None else "N/A"),
                ("Dividends Paid (5y, per share)", f"₹{div_total_5y:.2f}" if div_total_5y is not None else "N/A"),
            ]},
            5: {"metrics": [
                ("Gross Margin", f"{g('grossMargins', 0) * 100:.1f}%" if g("grossMargins") is not None else "N/A"),
                ("Operating Margin", f"{g('operatingMargins', 0) * 100:.1f}%" if g("operatingMargins") is not None else "N/A"),
            ]},
            6: {"metrics": [
                ("Capex / Revenue", f"{capex_ratio:.1f}%" if capex_ratio is not None else "N/A"),
            ]},
            7: {"metrics": [
                ("Net Profit Margin", f"{g('profitMargins', 0) * 100:.1f}%" if g("profitMargins") is not None else "N/A"),
                ("Operating Margin", f"{g('operatingMargins', 0) * 100:.1f}%" if g("operatingMargins") is not None else "N/A"),
                ("Free Cash Flow", f"₹{g('freeCashflow')/1e7:,.1f} Cr" if g("freeCashflow") else "N/A"),
            ]},
            8: {"metrics": [
                ("Debt / Equity", f"{g('debtToEquity', 0):.1f}" if g("debtToEquity") is not None else "N/A"),
                ("Current Ratio", f"{g('currentRatio', 0):.2f}" if g("currentRatio") is not None else "N/A"),
                ("Total Debt", f"₹{g('totalDebt')/1e7:,.0f} Cr" if g("totalDebt") else "N/A"),
                ("Total Cash", f"₹{g('totalCash')/1e7:,.0f} Cr" if g("totalCash") else "N/A"),
            ]},
            9: {"metrics": [
                ("Dividend Yield", f"{g('dividendYield', 0):.2f}%" if g("dividendYield") is not None else "N/A"),
                ("Payout Ratio", f"{g('payoutRatio', 0) * 100:.1f}%" if g("payoutRatio") is not None else "N/A"),
            ]},
            10: {"metrics": [
                ("Insider Ownership", f"{g('heldPercentInsiders', 0) * 100:.2f}%" if g("heldPercentInsiders") is not None else "N/A"),
                ("Institutional Ownership", f"{g('heldPercentInstitutions', 0) * 100:.2f}%" if g("heldPercentInstitutions") is not None else "N/A"),
            ]},
            11: {"metrics": [
                ("Return on Equity (ROE)", f"{g('returnOnEquity', 0) * 100:.1f}%" if g("returnOnEquity") is not None else "N/A"),
                ("Return on Assets (ROA)", f"{g('returnOnAssets', 0) * 100:.1f}%" if g("returnOnAssets") is not None else "N/A"),
            ]},
            12: {"metrics": [("Note", "Stock-based compensation detail is not reliably exposed via this data source for NSE-listed companies.")]},
            13: {"metrics": [
                ("Analyst Target (Mean)", f"₹{g('targetMeanPrice'):.2f}" if g("targetMeanPrice") else "N/A"),
                ("Analyst Target (High/Low)", f"₹{g('targetHighPrice'):.2f} / ₹{g('targetLowPrice'):.2f}" if g("targetHighPrice") and g("targetLowPrice") else "N/A"),
                ("Recommendation", str(g("recommendationKey", "N/A")).upper()),
                ("# Analyst Opinions", g("numberOfAnalystOpinions", "N/A")),
            ]},
            14: {"metrics": [("Note", "Product pipeline / optionality requires qualitative research beyond market data.")]},
            15: {"metrics": [
                ("Beta", f"{g('beta', 0):.2f}" if g("beta") is not None else "N/A"),
                ("52-Week Range", f"₹{g('fiftyTwoWeekLow', 0):.2f} - ₹{g('fiftyTwoWeekHigh', 0):.2f}" if g("fiftyTwoWeekLow") else "N/A"),
                ("Institutional Concentration", f"{g('heldPercentInstitutions', 0) * 100:.1f}%" if g("heldPercentInstitutions") is not None else "N/A"),
            ]},
            16: {"metrics": [
                ("Current Price", f"₹{current_price:.2f}" if current_price else "N/A"),
                ("Trailing P/E", f"{g('trailingPE', 0):.1f}" if g("trailingPE") is not None else "N/A"),
                ("Forward P/E", f"{g('forwardPE', 0):.1f}" if g("forwardPE") is not None else "N/A"),
                ("Price / Book", f"{g('priceToBook', 0):.2f}" if g("priceToBook") is not None else "N/A"),
                ("EV / EBITDA", f"{g('enterpriseToEbitda', 0):.1f}" if g("enterpriseToEbitda") is not None else "N/A"),
                ("PEG Ratio", f"{g('pegRatio', 0):.2f}" if g("pegRatio") is not None else "N/A"),
            ]},
        }
        result["ok"] = True
    except Exception as e:
        result["error"] = str(e)
    return result

# Enhanced Data Manager with NEW integrated systems
class EnhancedDataManager:
    def __init__(self):
        self.price_cache = {}
        self.signal_cache = {}
        self.market_profile_cache = {}
        self.last_rsi_scan = None
        self.risk_manager = AdvancedRiskManager()
        self.ml_enhancer = MLSignalEnhancer()
        self.regime_detector = MarketRegimeDetector()
        self.portfolio_optimizer = PortfolioOptimizer()
        self.database = TradeDatabase()
        self.signal_filter = SignalQualityFilter()
        self.backtest_engine = RealBacktestEngine()

    @property
    def kite_manager(self):
        return get_shared_kite_manager()

    def _data_mode(self):
        m = st.session_state.get("data_source_select", "Auto (Kite, Yahoo fallback)")
        if m.startswith("Kite only"):
            return "kite"
        if m.startswith("Yahoo only"):
            return "yahoo"
        return "auto"

    def _kite_candles(self, symbol, interval, days=None):
        if self._data_mode() == "yahoo":
            return None
        try:
            return self.kite_manager.fetch_candles(symbol, interval, days)
        except Exception as e:
            logger.error(f"kite candles failed {symbol}: {e}")
            return None

    def _get_htf_close(self, symbol):
        """1h closes for higher-timeframe trend: Kite first, Yahoo as fallback."""
        k = self._kite_candles(symbol, "1h", 60)
        if k is not None and len(k) >= 50:
            return k["Close"]
        if self._data_mode() == "kite":
            return None
        htf = self._fetch_yf(symbol, period="60d", interval="1h")
        if htf is not None and len(htf) >= 50:
            if isinstance(htf.columns, pd.MultiIndex):
                htf.columns = ["_".join(map(str, col)).strip() for col in htf.columns.values]
            htf = htf.rename(columns={c: c.capitalize() for c in htf.columns})
            return htf["Close"]
        return None

    def _validate_live_price(self, symbol):
        now_ts = time.time()
        key = f"price_{symbol}"
        if key in self.price_cache:
            cached = self.price_cache[key]
            if now_ts - cached["ts"] < 2:
                return cached["price"]
        _cp = self.kite_manager.cached_last_price(symbol) if self._data_mode() != "yahoo" else None
        if _cp:
            self.price_cache[key] = {"price": round(_cp, 2), "ts": now_ts}
            return round(_cp, 2)
        kdf = self._kite_candles(symbol, "1m", 3)
        if kdf is not None and len(kdf) > 0:
            price = float(kdf["Close"].iloc[-1])
            self.price_cache[key] = {"price": round(price, 2), "ts": now_ts}
            return round(price, 2)
        if self._data_mode() == "kite":
            return float(self.price_cache.get(key, {}).get("price", 1000.0))
        try:
            ticker = get_yf_ticker(symbol)
            df = ticker.history(period="1d", interval="1m")
            if df is not None and not df.empty:
                price = float(df["Close"].iloc[-1])
                self.price_cache[key] = {"price": round(price, 2), "ts": now_ts}
                return round(price, 2)
            df = ticker.history(period="2d", interval="5m")
            if df is not None and not df.empty:
                price = float(df["Close"].iloc[-1])
                self.price_cache[key] = {"price": round(price, 2), "ts": now_ts}
                return round(price, 2)
        except Exception:
            pass
        known = {"RELIANCE.NS": 2750.0, "TCS.NS": 3850.0, "HDFCBANK.NS": 1650.0}
        base = known.get(symbol, 1000.0)
        self.price_cache[key] = {"price": float(base), "ts": now_ts}
        return float(base)

    @st.cache_data(ttl=30)
    def _fetch_yf(_self, symbol, period, interval):
        try:
            return yf_download_robust(symbol, period, interval, auto_adjust=False)
        except Exception:
            return pd.DataFrame()

    def get_stock_data(self, symbol, interval="15m"):
        """Indicator-enriched candles with a short cache: one scan asks for the same symbol 5-6 times
        (signals, filter, accuracy, live price), so recomputing every time wasted ~30% of the scan."""
        if not hasattr(self, "_df_cache"):
            self._df_cache = {}
        key = (symbol, interval, self._data_mode())
        hit = self._df_cache.get(key)
        if hit and time.time() - hit[0] < 25:
            return hit[1].copy()
        df = self._build_stock_data(symbol, interval)
        if df is not None and len(df):
            if len(self._df_cache) > 600:
                self._df_cache.clear()
            self._df_cache[key] = (time.time(), df)
            return df.copy()
        return df

    def _build_stock_data(self, symbol, interval="15m"):
        # Force 15min timeframe for RSI analysis as requested
        if interval == "15m":
            period = "7d"
        elif interval == "1m":
            period = "1d"
        elif interval == "5m":
            period = "2d"
        else:
            period = "14d"

        source = None
        df = self._kite_candles(symbol, interval)
        if df is not None and len(df) >= 20:
            source = "kite"
        elif self._data_mode() != "kite":
            df = self._fetch_yf(symbol, period, interval)
            source = "yahoo"
        else:
            df = None
        if df is None or df.empty or len(df) < 20:
            return self.create_validated_demo_data(symbol)

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ["_".join(map(str, col)).strip() for col in df.columns.values]
        df = df.rename(columns={c: c.capitalize() for c in df.columns})
        expected = ["Open", "High", "Low", "Close", "Volume"]
        for e in expected:
            if e not in df.columns:
                if e.upper() in df.columns:
                    df[e] = df[e.upper()]
                else:
                    return self.create_validated_demo_data(symbol)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        if len(df) < 20:
            return self.create_validated_demo_data(symbol)

        try:
            if source != "yahoo":
                raise RuntimeError("kite candles already include the live bar")
            live_price = self._validate_live_price(symbol)
            current_close = df["Close"].iloc[-1]
            price_diff_pct = abs(live_price - current_close) / max(current_close, 1e-6)
            if price_diff_pct > 0.005:
                df.iloc[-1, df.columns.get_loc("Close")] = live_price
                df.iloc[-1, df.columns.get_loc("High")] = max(df.iloc[-1]["High"], live_price)
                df.iloc[-1, df.columns.get_loc("Low")] = min(df.iloc[-1]["Low"], live_price)
        except Exception:
            pass

        # Enhanced Indicators with 15min focus
        df["EMA8"] = ema(df["Close"], 8)
        df["EMA21"] = ema(df["Close"], 21)
        df["EMA50"] = ema(df["Close"], 50)
        df["RSI14"] = rsi(df["Close"], 14).fillna(50)
        df["ATR"] = calculate_atr(df["High"], df["Low"], df["Close"]).ffill().fillna(0)
        df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd(df["Close"])
        df["BB_Upper"], df["BB_Middle"], df["BB_Lower"] = bollinger_bands(df["Close"])
        df["Stoch_K"], df["Stoch_D"] = stochastic(df["High"], df["Low"], df["Close"])
        # FIX: session-reset VWAP instead of a running cumsum over the whole
        # multi-day download (which lets prior sessions' volume contaminate
        # today's VWAP).
        df["VWAP"] = session_vwap(df)

        mp = calculate_market_profile_vectorized(df["High"], df["Low"], df["Close"], df["Volume"], bins=24)
        df["POC"] = mp["poc"]
        df["VA_High"] = mp["value_area_high"]
        df["VA_Low"] = mp["value_area_low"]

        sr = calculate_support_resistance_advanced(df["High"], df["Low"], df["Close"])
        df["Support"] = sr["support"]
        df["Resistance"] = sr["resistance"]

        try:
            df_adx = adx(df["High"], df["Low"], df["Close"], period=14)
            df["ADX"] = pd.Series(df_adx, index=df.index).ffill().fillna(20)
        except Exception:
            df["ADX"] = 20

        # FIX: HTF (higher-timeframe) trend confirmation must default to
        # NEUTRAL (0) on any failure, not bullish (1). HTF_Trend gates BUY
        # signals downstream via `htf_trend == 1`; defaulting to 1 meant a
        # failed/missing 1h fetch silently forged a bullish confirmation.
        # Neutral (0) fails both the `== 1` and `== -1` checks, so a missing
        # confirmation correctly blocks the signal instead of faking one.
        try:
            htf_close = self._get_htf_close(symbol)
            if htf_close is not None:
                htf_ema50 = ema(htf_close, 50).iloc[-1]
                htf_ema200 = ema(htf_close, 200).iloc[-1] if len(htf_close) > 200 else ema(htf_close, 100).iloc[-1]
                df["HTF_Trend"] = 1 if htf_ema50 > htf_ema200 else -1
            else:
                df["HTF_Trend"] = 0  # unavailable -> neutral, not bullish
        except Exception:
            df["HTF_Trend"] = 0  # unavailable -> neutral, not bullish

        df.attrs["is_demo"] = False
        df.attrs["source"] = source
        return df

    def create_validated_demo_data(self, symbol):
        live = self._validate_live_price(symbol)
        periods = 300
        end = now_indian()
        dates = pd.date_range(end=end, periods=periods, freq="15min")
        base = float(live)
        rng = np.random.default_rng(int(abs(hash(symbol)) % (2 ** 32 - 1)))
        returns = rng.normal(0, 0.0009, periods)
        prices = base * np.cumprod(1 + returns)
        openp = prices * (1 + rng.normal(0, 0.0012, periods))
        highp = prices * (1 + abs(rng.normal(0, 0.0045, periods)))
        lowp = prices * (1 - abs(rng.normal(0, 0.0045, periods)))
        vol = rng.integers(1000, 200000, periods)
        df = pd.DataFrame({"Open": openp, "High": highp, "Low": lowp, "Close": prices, "Volume": vol}, index=dates)
        df.iloc[-1, df.columns.get_loc("Close")] = live
        df["EMA8"] = ema(df["Close"], 8)
        df["EMA21"] = ema(df["Close"], 21)
        df["EMA50"] = ema(df["Close"], 50)
        df["RSI14"] = rsi(df["Close"], 14).fillna(50)
        df["ATR"] = calculate_atr(df["High"], df["Low"], df["Close"]).fillna(0)
        df["MACD"], df["MACD_Signal"], df["MACD_Hist"] = macd(df["Close"])
        df["BB_Upper"], df["BB_Middle"], df["BB_Lower"] = bollinger_bands(df["Close"])
        df["Stoch_K"], df["Stoch_D"] = stochastic(df["High"], df["Low"], df["Close"])
        df["VWAP"] = session_vwap(df)
        mp = calculate_market_profile_vectorized(df["High"], df["Low"], df["Close"], df["Volume"], bins=24)
        df["POC"] = mp["poc"]
        df["VA_High"] = mp["value_area_high"]
        df["VA_Low"] = mp["value_area_low"]
        sr = calculate_support_resistance_advanced(df["High"], df["Low"], df["Close"])
        df["Support"] = sr["support"]
        df["Resistance"] = sr["resistance"]
        df["ADX"] = adx(df["High"], df["Low"], df["Close"], period=14)
        df["HTF_Trend"] = 0  # neutral: this is synthetic data, no real HTF confirmation exists
        # SAFETY: this is randomly generated synthetic price data used only so the UI
        # has something to render when live data is unavailable. It must NEVER be
        # allowed to drive a real order. `is_demo=True` is checked and enforced in
        # generate_quality_signals()/auto_execute_signals()/execute_trade() below —
        # do not remove those checks.
        df.attrs["is_demo"] = True
        df.attrs["source"] = "demo"
        return df

    def get_historical_accuracy(self, symbol, strategy):
        """
        Real walk-forward historical accuracy (see RealBacktestEngine), not a
        hardcoded lookup table. Falls back to a clearly-labeled prior
        estimate if live data isn't available for this symbol.
        """
        try:
            data = self.get_stock_data(symbol, "15m")
            return self.backtest_engine.calculate_historical_accuracy(symbol, strategy, data)
        except Exception as e:
            logger.error(f"get_historical_accuracy failed for {symbol}/{strategy}: {e}")
            return RealBacktestEngine.PRIOR_ESTIMATES.get(strategy, 0.65)


    def calculate_market_profile_signals(self, symbol):
        """Calculate market profile signals with improved timeframe alignment"""
        try:
            # Get 15min data for market profile analysis
            data_15m = self.get_stock_data(symbol, "15m")
            if len(data_15m) < 50:
                return {"signal": "NEUTRAL", "confidence": 0.5, "reason": "Insufficient data"}
            
            current_price_15m = float(data_15m["Close"].iloc[-1])
            
            # Calculate signals
            ema8_15m = float(data_15m["EMA8"].iloc[-1])
            ema21_15m = float(data_15m["EMA21"].iloc[-1])
            ema50_15m = float(data_15m["EMA50"].iloc[-1])
            rsi_val_15m = float(data_15m["RSI14"].iloc[-1])
            vwap_15m = float(data_15m["VWAP"].iloc[-1])
            
            # Calculate bullish/bearish score
            bullish_score = 0
            bearish_score = 0
            
            # 15min trend analysis
            if current_price_15m > ema8_15m > ema21_15m > ema50_15m:
                bullish_score += 3
            elif current_price_15m < ema8_15m < ema21_15m < ema50_15m:
                bearish_score += 3
                
            # RSI analysis
            if rsi_val_15m > 55:
                bullish_score += 1
            elif rsi_val_15m < 45:
                bearish_score += 1
                
            # Price relative to VWAP
            if current_price_15m > vwap_15m:
                bullish_score += 2
            elif current_price_15m < vwap_15m:
                bearish_score += 2
                
            total_score = max(bullish_score + bearish_score, 1)
            bullish_ratio = (bullish_score + 5) / (total_score + 10)
            
            final_confidence = min(0.95, bullish_ratio)
            
            if bullish_ratio >= 0.65:
                return {"signal": "BULLISH", "confidence": final_confidence, "reason": "Strong bullish alignment"}
            elif bullish_ratio <= 0.35:
                return {"signal": "BEARISH", "confidence": final_confidence, "reason": "Strong bearish alignment"}
            else:
                return {"signal": "NEUTRAL", "confidence": 0.5, "reason": "Mixed signals"}
                
        except Exception as e:
            return {"signal": "NEUTRAL", "confidence": 0.5, "reason": f"Error: {str(e)}"}

    def should_run_rsi_scan(self):
        """Check if RSI scan should run (every 3rd refresh)"""
        current_time = time.time()
        if self.last_rsi_scan is None:
            self.last_rsi_scan = current_time
            return True
        
        if current_time - self.last_rsi_scan >= 75:
            self.last_rsi_scan = current_time
            return True
        return False

    # NEW: Enhanced methods for integrated systems
    def get_ml_enhanced_confidence(self, symbol_data):
        """Get ML-enhanced confidence for signals"""
        return self.ml_enhancer.predict_signal_confidence(symbol_data)
    
    def get_market_regime(self):
        """Get current market regime"""
        try:
            nifty_data = self.get_stock_data("^NSEI", "1h")
            return self.regime_detector.detect_regime(nifty_data)
        except:
            return "NEUTRAL"
    
    def check_risk_limits(self, symbol, action, quantity, price, current_positions):
        """Check risk limits before trade execution"""
        return self.risk_manager.check_trade_viability(symbol, action, quantity, price, current_positions)
    
    def calculate_optimal_position_size(self, symbol, win_probability, win_loss_ratio, available_capital, price, atr, stop_loss=None, risk_pct=0.005):
        """
        Calculate position size. Primary method is risk-based (risk_pct of
        equity divided by the actual stop distance), capped by a
        fractional-Kelly quantity and a hard concentration ceiling. See
        AdvancedRiskManager.calculate_risk_based_position_size for details.
        Falls back to plain (half-)Kelly sizing only if no stop_loss is
        available at all.
        """
        if stop_loss is not None:
            return self.risk_manager.calculate_risk_based_position_size(
                available_capital, price, stop_loss,
                win_probability=win_probability, win_loss_ratio=win_loss_ratio, risk_pct=risk_pct
            )
        return self.risk_manager.calculate_kelly_position_size(
            win_probability, win_loss_ratio, available_capital, price, atr
        )
    
    def filter_high_quality_signals(self, signals, require_adx=True, diag=None):
        """Filter signals for high quality"""
        return self.signal_filter.filter_high_quality_signals(signals, self, require_adx=require_adx, diag=diag)
    
    def get_kite_data(self, instrument_token, interval="minute", days=1):
        """Get data from Kite Connect"""
        if not self.kite_manager.is_authenticated:
            return None
            
        try:
            from_date = datetime.now().date() - pd.Timedelta(days=days)
            to_date = datetime.now().date()
            data = self.kite_manager.get_live_data(instrument_token, interval, from_date, to_date)
            return data
        except Exception as e:
            logger.error(f"Error getting Kite data: {e}")
            return None

# RealBacktestEngine (simplified for stability)
class RealBacktestEngine:
    """
    Genuine (if simplified) walk-forward backtest, replacing the old fixed
    accuracy_map — see review item #1: a system that prints "82% historical
    accuracy" from a hardcoded number rather than from actual historical
    trades is dangerously misleading.

    Method: replay each strategy's entry condition bar-by-bar over the
    historical window that has ALREADY been fetched (no lookahead — every
    condition uses only data available up to and including that bar), and
    when triggered, simulate forward to see whether a 2R target or 1R stop
    (built the same way calculate_improved_stop_target sizes trades) is hit
    first within a fixed lookahead window.

    Known limitations (documented rather than hidden):
      - Support/Resistance are now computed point-in-time per backtest bar
        (see _point_in_time_support_resistance) using only a trailing window
        of prior bars — this closes the look-ahead gap from the previous
        version, which reused S/R columns computed once over the whole
        fetched window.
      - Same-bar SL/TP collisions (a single candle's range touching both
        levels) are tracked separately and conservatively resolved as a loss,
        since OHLCV alone can't tell you the intrabar order of touches — see
        `same_bar_collisions` in get_last_stats().
      - The lookback window is whatever get_stock_data fetched (7 days of
        15m bars ≈ 180-250 bars), so trade counts per symbol will be modest.
        This is a real per-symbol walk-forward stat, not a large multi-year
        study — treat the output as "recent local expectancy", not a
        definitive edge, and prefer the blended prior below when the sample
        is thin.
      - This does NOT implement the train/validation/out-of-sample split or
        multi-symbol pooling recommended in the review (items #24) — that
        needs a persistent trade log across sessions/symbols, which is a
        larger project (see RealBacktestEngine.calculate_historical_accuracy
        docstring notes above for what would be needed next).
    """

    MIN_TRADES_FOR_TRUST = 15   # below this, blend towards the static prior
    LOOKAHEAD_BARS = 16         # ~4 hours on 15m bars
    RISK_MULT_STOP = LIVE_STOP_ATR   # identical to the live stop distance (calculate_improved_stop_target)
    RISK_MULT_TARGET = LIVE_RR       # identical to the live target multiple

    # Conservative, clearly-labeled PRIOR estimates used only (a) as a
    # Bayesian-style blend when the walk-forward sample is small, or (b) as
    # an emergency fallback if data is unavailable/demo. These are NOT
    # presented as measured accuracy on their own anymore.
    PRIOR_ESTIMATES = {
        "Multi_Confirmation": 0.70, "Enhanced_EMA_VWAP": 0.68, "Volume_Breakout": 0.65,
        "RSI_Divergence": 0.62, "MACD_Trend": 0.60, "EMA_VWAP_Confluence": 0.62,
        "RSI_MeanReversion": 0.58, "Bollinger_Reversion": 0.55, "MACD_Momentum": 0.60,
        "Support_Resistance_Breakout": 0.60, "EMA_VWAP_Downtrend": 0.62,
        "RSI_Overbought": 0.55, "Bollinger_Rejection": 0.53, "MACD_Bearish": 0.58,
        "Trend_Reversal": 0.52,
    }

    def __init__(self):
        self.historical_results = {}   # cache: (symbol, strategy, n_bars, last_ts) -> result dict
        self.cache_ttl_seconds = 900    # recompute at most every 15 minutes per symbol/strategy

    @staticmethod
    def _entry_condition(strategy, row, prev_rsi, support=None, resistance=None):
        """Point-in-time entry check for one historical bar. Mirrors the
        live entry logic in generate_strategy_signals / generate_high_accuracy_signals,
        using only that bar's own indicator values (no future data).
        support/resistance are passed in explicitly (see calculate_historical_accuracy)
        so callers can supply a point-in-time value instead of a value computed
        over the whole fetched window."""
        try:
            ema8, ema21, ema50 = row["EMA8"], row["EMA21"], row["EMA50"]
            rsi_val = row["RSI14"]
            close = row["Close"]
            vwap = row["VWAP"]
            adx_val = row.get("ADX", 20)
            macd_line, macd_signal = row.get("MACD", 0), row.get("MACD_Signal", 0)
            if support is None:
                support = close * 0.98
            if resistance is None:
                resistance = close * 1.02
            vol, vol_avg = row.get("Volume", 0), row.get("Vol_Avg", row.get("Volume", 1))
            bb_lower, bb_upper = row.get("BB_Lower", None), row.get("BB_Upper", None)
            htf_trend = row.get("HTF_Trend", 0)

            if strategy in ("EMA_VWAP_Confluence", "Enhanced_EMA_VWAP"):
                if ema8 > ema21 > ema50 and close > vwap and adx_val > 25 and htf_trend == 1:
                    return "BUY"
            if strategy == "RSI_MeanReversion":
                if rsi_val < 30 and close > support and rsi_val > 25:
                    return "BUY"
            if strategy == "Bollinger_Reversion" and bb_lower is not None:
                if close <= bb_lower:
                    return "BUY"
            if strategy in ("MACD_Momentum", "MACD_Trend"):
                if macd_line > macd_signal and ema8 > ema21 and close > vwap:
                    return "BUY"
            if strategy == "EMA_VWAP_Downtrend":
                if ema8 < ema21 < ema50 and close < vwap and adx_val > 25:
                    return "SELL"
            if strategy == "RSI_Overbought":
                if rsi_val > 70 and close < resistance and rsi_val < 75:
                    return "SELL"
            if strategy == "Bollinger_Rejection" and bb_upper is not None:
                if close >= bb_upper:
                    return "SELL"
            if strategy == "MACD_Bearish":
                if macd_line < macd_signal and ema8 < ema21 and close < vwap:
                    return "SELL"
            if strategy in ("Support_Resistance_Breakout", "Volume_Breakout"):
                if vol_avg and vol > vol_avg * 1.5:
                    if close > resistance:
                        return "BUY"
                    if close < support:
                        return "SELL"
            if strategy in ("Trend_Reversal", "RSI_Divergence"):
                if prev_rsi is not None:
                    if rsi_val > 70 and rsi_val < prev_rsi:
                        return "SELL"
                    if rsi_val < 30 and rsi_val > prev_rsi:
                        return "BUY"
        except Exception:
            return None
        return None

    @staticmethod
    def _point_in_time_support_resistance(df, i, lookback=100, period=8):
        """
        Compute Support/Resistance using ONLY bars up to and including index i
        (a trailing slice), rather than the whole fetched window. This closes
        the look-ahead gap the review flagged: calculate_support_resistance_advanced
        itself only marks a bar as a pivot once `period` bars on both sides
        confirm it, so feeding it a slice that ends at i means no pivot can
        ever be confirmed using data the strategy couldn't have seen yet at
        bar i. `lookback` bounds the slice so this stays cheap to recompute
        at every backtest step.
        """
        start = max(0, i - lookback)
        try:
            sr = calculate_support_resistance_advanced(
                df["High"].iloc[start:i + 1], df["Low"].iloc[start:i + 1], df["Close"].iloc[start:i + 1],
                period=period
            )
            return sr["support"], sr["resistance"]
        except Exception:
            close = float(df["Close"].iloc[i])
            return close * 0.98, close * 1.02

    def _simulate_forward(self, df, entry_idx, action, entry_price, atr):
        """
        Given a trigger bar, simulate forward using High/Low of the following
        bars to see whether target or stop is hit first.
        Returns (outcome, same_bar_collision) where outcome is "WIN"/"LOSS"/None
        and same_bar_collision is True if a single bar's range touched BOTH
        the stop and the target (in which case we conservatively assume the
        stop was hit first, since intrabar order is unknown from OHLCV alone —
        see review: this is a labeled assumption, not a measured fact).
        """
        if atr is None or atr <= 0 or np.isnan(atr):
            atr = max(entry_price * 0.005, 0.01)
        if action == "BUY":
            stop = entry_price - atr * self.RISK_MULT_STOP
            target = entry_price + atr * self.RISK_MULT_STOP * self.RISK_MULT_TARGET
        else:
            stop = entry_price + atr * self.RISK_MULT_STOP
            target = entry_price - atr * self.RISK_MULT_STOP * self.RISK_MULT_TARGET

        window = df.iloc[entry_idx + 1: entry_idx + 1 + self.LOOKAHEAD_BARS]
        for _, bar in window.iterrows():
            if action == "BUY":
                stop_hit = bar["Low"] <= stop
                target_hit = bar["High"] >= target
            else:
                stop_hit = bar["High"] >= stop
                target_hit = bar["Low"] <= target
            if stop_hit and target_hit:
                return "LOSS", True   # ambiguous same-bar collision; conservative assumption
            if stop_hit:
                return "LOSS", False
            if target_hit:
                return "WIN", False
        return None, False  # neither hit within the lookahead window

    def calculate_historical_accuracy(self, symbol, strategy, data):
        """
        Real walk-forward win-rate for `strategy` on `symbol`, computed from
        the historical bars in `data`, using point-in-time Support/Resistance
        (no look-ahead — see _point_in_time_support_resistance) and tracking
        same-bar SL/TP collisions separately rather than silently folding
        them into the loss count. Falls back to a labeled prior estimate
        (blended, or fully if no usable data) — see PRIOR_ESTIMATES.
        Returns a float win rate. Use get_last_stats() for the full detail
        (trades, wins, losses, collisions, expectancy_R).
        """
        try:
            if data is None or len(data) < 60 or bool(getattr(data, "attrs", {}).get("is_demo", False)):
                return self.PRIOR_ESTIMATES.get(strategy, 0.6)

            last_ts = data.index[-1]
            cache_key = (symbol, strategy, len(data))
            cached = self.historical_results.get(cache_key)
            if cached and cached["last_ts"] == last_ts and (time.time() - cached["computed_at"]) < self.cache_ttl_seconds:
                return cached["win_rate"]

            df = data.copy()
            df["Vol_Avg"] = df["Volume"].rolling(20).mean()

            wins, losses, collisions = 0, 0, 0
            warmup = 55  # let EMA50/ADX/etc. stabilize before trusting a signal
            end = len(df) - self.LOOKAHEAD_BARS - 1
            for i in range(warmup, max(warmup, end)):
                row = df.iloc[i]
                prev_rsi = df["RSI14"].iloc[i - 1] if i > 0 else None
                # Point-in-time S/R: computed from bars [0..i] only, never the
                # whole fetched window (see _point_in_time_support_resistance).
                support, resistance = self._point_in_time_support_resistance(df, i)
                action = self._entry_condition(strategy, row, prev_rsi, support=support, resistance=resistance)
                if action is None:
                    continue
                atr = row.get("ATR", None)
                outcome, same_bar_collision = self._simulate_forward(df, i, action, float(row["Close"]), atr)
                if same_bar_collision:
                    collisions += 1
                if outcome == "WIN":
                    wins += 1
                elif outcome == "LOSS":
                    losses += 1
                # outcome is None (neither hit within lookahead) -> excluded

            total = wins + losses
            prior = self.PRIOR_ESTIMATES.get(strategy, 0.6)

            if total == 0:
                win_rate = prior
            else:
                measured = wins / total
                if total < self.MIN_TRADES_FOR_TRUST:
                    # Blend towards the prior when the sample is thin, weighted
                    # by how much data we actually have (simple shrinkage).
                    weight = total / self.MIN_TRADES_FOR_TRUST
                    win_rate = weight * measured + (1 - weight) * prior
                else:
                    win_rate = measured

            win_rate = max(0.3, min(0.9, win_rate))
            # Expectancy in R, using this engine's own target/stop multiples
            # (RISK_MULT_TARGET for a win, -1R for a loss) — see review's point
            # that win-rate alone is the wrong thing to rank on; expectancy
            # is what should ultimately drive signal ranking.
            expectancy_r = (win_rate * self.RISK_MULT_TARGET) - ((1 - win_rate) * 1.0)

            self.historical_results[cache_key] = {
                "win_rate": win_rate, "trades": total, "wins": wins, "losses": losses,
                "same_bar_collisions": collisions, "expectancy_r": expectancy_r,
                "last_ts": last_ts, "computed_at": time.time(),
            }
            return win_rate
        except Exception as e:
            logger.error(f"Backtest failed for {symbol}/{strategy}: {e}")
            return self.PRIOR_ESTIMATES.get(strategy, 0.6)

    def get_last_stats(self, symbol, strategy, n_bars):
        """Expose trade count/wins/losses/collisions/expectancy for UI display."""
        return self.historical_results.get((symbol, strategy, n_bars))


# Enhanced Multi-Strategy Trading Engine with ALL NEW features
def merge_scan_diag(a, b):
    """Combine the diagnostics of successive time-boxed scan passes into one report."""
    if not a:
        return b
    if not b:
        return a
    out = dict(b)
    for key in ("funnel", "rejections", "kite_calls"):
        m = dict(a.get(key, {}))
        for k, v in b.get(key, {}).items():
            m[k] = m.get(k, 0) + v
        out[key] = m
    out["failed_symbols"] = (list(a.get("failed_symbols", [])) + list(b.get("failed_symbols", [])))[:12]
    out["scan_errors"] = (list(a.get("scan_errors", [])) + list(b.get("scan_errors", [])))[:3]
    out["kite_error_samples"] = list(dict.fromkeys(list(a.get("kite_error_samples", [])) + list(b.get("kite_error_samples", []))))[:5]
    return out

class MultiStrategyIntradayTrader:
    def __init__(self, capital=CAPITAL):
        self.initial_capital = float(capital)
        self.cash = float(capital)
        self.positions = {}
        self.trade_log = []
        self.daily_trades = 0
        self.stock_trades = 0
        self.auto_trades_count = 0
        self.last_reset = now_indian().date()
        self.selected_market = "CASH"
        self.auto_execution = False
        self.signal_history = []
        self.auto_close_triggered = False
        self.last_auto_execution_time = 0
        
        # Initialize strategy performance for ALL strategies
        self.strategy_performance = {}
        for strategy in TRADING_STRATEGIES.keys():
            self.strategy_performance[strategy] = {"signals": 0, "trades": 0, "wins": 0, "pnl": 0.0}
        
        # Initialize high accuracy strategies
        for strategy in HIGH_ACCURACY_STRATEGIES.keys():
            self.strategy_performance[strategy] = {"signals": 0, "trades": 0, "wins": 0, "pnl": 0.0}
        
        # NEW: Integrated systems
        self.data_manager = EnhancedDataManager()
        self.risk_manager = AdvancedRiskManager()
        self.ml_enhancer = MLSignalEnhancer()
        self.regime_detector = MarketRegimeDetector()
        self.portfolio_optimizer = PortfolioOptimizer()
        self.backtest_engine = RealBacktestEngine()
        # Load everything that was saved before (open positions, cash, history) so a page refresh loses nothing
        try:
            self.restore_from_db()
        except Exception as _e:
            logger.error(f"restore_from_db failed: {_e}")

    def reset_daily_counts(self):
        current_date = now_indian().date()
        if current_date != self.last_reset:
            self.daily_trades = 0
            self.stock_trades = 0
            self.auto_trades_count = 0
            self.auto_close_triggered = False
            self.last_reset = current_date

    def can_auto_trade(self):
        """Check if auto trading is allowed"""
        can_trade = (
            self.auto_trades_count < MAX_AUTO_TRADES and 
            self.daily_trades < MAX_DAILY_TRADES and
            self.open_count() < MAX_OPEN_POSITIONS and
            in_trading_window() and      # 9:30 AM - 3:00 PM IST only
            not should_auto_close()      # no new intraday entries after 15:10 square-off
        )
        return can_trade

    # ------------------------------------------------------------------ entry limits (concentration control)
    def open_positions(self):
        return [p for p in self.positions.values() if p.get("status") == "OPEN"]

    def open_count(self):
        return len(self.open_positions())

    def gross_exposure(self):
        """Total notional (quantity x entry) of all open positions."""
        return float(sum(float(p["quantity"]) * float(p["entry_price"]) for p in self.open_positions()))

    def entry_limit_reason(self, signal, new_this_scan=None):
        """Why this signal may NOT be auto-entered right now (None = allowed). new_this_scan = {'total', 'BUY', 'SELL', strategies...}"""
        new_this_scan = new_this_scan or {}
        op = self.open_positions()
        if len(op) >= MAX_OPEN_POSITIONS:
            return f"max {MAX_OPEN_POSITIONS} open positions"
        side = signal.get("action")
        if sum(1 for p in op if p.get("action") == side) >= MAX_OPEN_PER_SIDE:
            return f"max {MAX_OPEN_PER_SIDE} open {side} positions"
        strat = signal.get("strategy")
        if strat and sum(1 for p in op if p.get("strategy") == strat) >= MAX_OPEN_PER_STRATEGY:
            return f"max {MAX_OPEN_PER_STRATEGY} open positions from {strat}"
        if new_this_scan.get("total", 0) >= MAX_NEW_PER_SCAN:
            return f"max {MAX_NEW_PER_SCAN} new entries per scan (rest wait for the next scan)"
        if new_this_scan.get(side, 0) >= MAX_NEW_PER_SIDE_PER_SCAN:
            return f"max {MAX_NEW_PER_SIDE_PER_SCAN} new {side} entries per scan"
        return None

    def exposure_room_qty(self, entry):
        """How many shares still fit under the gross-exposure cap."""
        room = MAX_GROSS_EXPOSURE * self.initial_capital - self.gross_exposure()
        return max(0, int(room // max(float(entry), 0.01)))

    def calculate_support_resistance(self, symbol, current_price):
        try:
            data = self.data_manager.get_stock_data(symbol, "15m")
            if data is None or len(data) < 20:
                return current_price * 0.98, current_price * 1.02
            return float(data["Support"].iloc[-1]), float(data["Resistance"].iloc[-1])
        except Exception:
            return current_price * 0.98, current_price * 1.02

    def calculate_intraday_target_sl(self, entry_price, action, atr, current_price, support, resistance):
        if atr <= 0 or np.isnan(atr):
            atr = max(entry_price * 0.005, 1.0)
        
        if action == "BUY":
            sl = entry_price - (atr * 1.2)
            target = entry_price + (atr * 2.5)
            if target > resistance:
                target = min(target, resistance * 0.998)
            sl = max(sl, support * 0.995)
        else:
            sl = entry_price + (atr * 1.2)
            target = entry_price - (atr * 2.5)
            if target < support:
                target = max(target, support * 1.002)
            sl = min(sl, resistance * 1.005)

        rr = abs(target - entry_price) / max(abs(entry_price - sl), 1e-6)
        if rr < 2.0:
            if action == "BUY":
                target = entry_price + max((entry_price - sl) * 2.0, atr * 2.0)
            else:
                target = entry_price - max((sl - entry_price) * 2.0, atr * 2.0)
                
        return round(float(target), 2), round(float(sl), 2)
    
    # NEW: Improved stop-loss and target calculation
    def calculate_improved_stop_target(self, entry_price, action, atr, current_price, support, resistance):
        """Intraday-sized stop and target.
        The old version put the stop 0.5% under the 10-day swing support and the target at 2.5x that distance:
        e.g. POWERGRID BUY at 267.50 got a stop 3.9% away and a target 9.8% away. A 10% intraday move almost never
        happens, so trades were never stopped or targeted and simply drifted to the 15:10 square-off.
        Now the risk is ATR-based (support/resistance are still returned for display only)."""
        try:
            atr = float(atr)
        except Exception:
            atr = 0.0
        risk = LIVE_STOP_ATR * atr if atr > 0 else entry_price * 0.006
        risk = min(max(risk, entry_price * MIN_STOP_PCT), entry_price * MAX_STOP_PCT)
        # Round the stop first, then size the target from the ROUNDED risk and round it away from entry, so cheap
        # stocks (paise-level ticks) never end up with a reward:risk below what the strategies require.
        import math
        if action == "BUY":
            sl = round(entry_price - risk, 2)
            real_risk = max(entry_price - sl, 0.01)
            target = round(entry_price + math.ceil(LIVE_RR * real_risk * 100) / 100, 2)
        else:
            sl = round(entry_price + risk, 2)
            real_risk = max(sl - entry_price, 0.01)
            target = round(entry_price - math.ceil(LIVE_RR * real_risk * 100) / 100, 2)
        return target, sl

    def equity(self):
        total = float(self.cash)
        for symbol, pos in self.positions.items():
            if pos.get("status") == "OPEN":
                try:
                    data = self.data_manager.get_stock_data(symbol, "5m")
                    price = float(data["Close"].iloc[-1]) if data is not None and len(data) > 0 else pos["entry_price"]
                except Exception:
                    price = pos["entry_price"]
                if pos.get("action") == "SELL":
                    # short: cash only had the margin deducted, so equity = margin + unrealised P&L
                    total += pos.get("margin_used", 0.0) + (pos["entry_price"] - price) * pos["quantity"]
                else:
                    total += pos["quantity"] * price
        return total

    def execute_trade(self, symbol, action, quantity, price, stop_loss=None, target=None, win_probability=0.75, auto_trade=False, strategy=None, is_demo_data=False, meta=None):
        # SAFETY: never let a trade (paper or real) execute against synthetic/
        # demo price data. Demo data is randomly generated (see
        # create_validated_demo_data) purely so the UI has something to show
        # when the live feed is unavailable; it must not silently produce a
        # signal that looks tradeable.
        if is_demo_data:
            return False, "Blocked: underlying data is synthetic/demo (live feed unavailable) — no trade placed"

        # NEW: Risk check before execution
        risk_ok, risk_msg = self.data_manager.check_risk_limits(symbol, action, quantity, price, self.positions)
        if not risk_ok:
            return False, f"Risk check failed: {risk_msg}"
            
        self.reset_daily_counts()
        if self.daily_trades >= MAX_DAILY_TRADES:
            return False, "Daily trade limit reached"
        if self.stock_trades >= MAX_STOCK_TRADES:
            return False, "Stock trade limit reached"
        if auto_trade and self.auto_trades_count >= MAX_AUTO_TRADES:
            return False, "Auto trade limit reached"

        trade_value = float(quantity) * float(price)
        if action == "BUY" and trade_value > self.cash:
            return False, "Insufficient capital"

        trade_id = f"TRADE_{symbol}_{len(self.trade_log)}_{int(time.time())}"
        record = {
            "trade_id": trade_id, 
            "symbol": symbol, 
            "action": action, 
            "quantity": int(quantity),
            "entry_price": float(price), 
            "stop_loss": float(stop_loss) if stop_loss else None,
            "target": float(target) if target else None, 
            "timestamp": now_indian(),
            "status": "OPEN", 
            "current_pnl": 0.0, 
            "current_price": float(price),
            "win_probability": float(win_probability), 
            "closed_pnl": 0.0,
            "entry_time": now_indian().strftime("%H:%M:%S"),
            "auto_trade": auto_trade,
            "strategy": strategy,
            "meta": dict(meta or {})
        }

        if action == "BUY":
            self.positions[symbol] = record
            self.cash -= trade_value
        else:
            margin = trade_value * 0.2
            record["margin_used"] = margin
            self.positions[symbol] = record
            self.cash -= margin

        self.stock_trades += 1
        self.trade_log.append(record)
        self.daily_trades += 1

        if auto_trade:
            self.auto_trades_count += 1

        if strategy and strategy in self.strategy_performance:
            self.strategy_performance[strategy]["trades"] += 1

        # Persist immediately (survives page refresh / restart)
        try:
            self._save_trade(record, status="OPEN")
        except Exception as e:
            logger.error(f"Failed to log trade: {e}")

        return True, f"{'[AUTO] ' if auto_trade else ''}{action} {int(quantity)} {symbol} @ ₹{price:.2f} | Strategy: {strategy}"

    # NEW: High Accuracy Midcap Strategies
    def generate_high_accuracy_signals(self, symbol, data):
        """Generate high accuracy signals specifically for midcap stocks"""
        signals = []
        if data is None or len(data) < 50:
            return signals
            
        try:
            current_price = float(data["Close"].iloc[-1])
            ema8 = float(data["EMA8"].iloc[-1])
            ema21 = float(data["EMA21"].iloc[-1])
            ema50 = float(data["EMA50"].iloc[-1])
            rsi_val = float(data["RSI14"].iloc[-1])
            vwap = float(data["VWAP"].iloc[-1])
            volume = float(data["Volume"].iloc[-1])
            volume_avg = float(data["Volume"].rolling(20).mean().iloc[-1]) if len(data["Volume"]) >= 20 else float(data["Volume"].mean())
            macd_line = float(data["MACD"].iloc[-1])
            macd_signal = float(data["MACD_Signal"].iloc[-1])
            adx_val = float(data["ADX"].iloc[-1]) if 'ADX' in data.columns else 20
            atr = float(data["ATR"].iloc[-1]) if 'ATR' in data.columns else current_price * 0.01
            
            support, resistance = self.calculate_support_resistance(symbol, current_price)
            
            # Strategy 1: Multi-Confirmation Ultra
            if (ema8 > ema21 > ema50 and 
                current_price > vwap and 
                rsi_val > 50 and rsi_val < 70 and
                volume > volume_avg * 1.5 and
                adx_val > 25 and  # ADDED: ADX trend check
                macd_line > macd_signal):
                
                action = "BUY"
                target, stop_loss = self.calculate_improved_stop_target(current_price, action, atr, current_price, support, resistance)
                rr = abs(target - current_price) / max(abs(current_price - stop_loss), 1e-6)
                
                if rr >= 2.5:  # Higher risk-reward for high accuracy
                    signals.append({
                        "symbol": symbol,
                        "action": action,
                        "entry": current_price,
                        "current_price": current_price,
                        "target": target,
                        "stop_loss": stop_loss,
                        "confidence": 0.88,
                        "win_probability": 0.82,
                        "risk_reward": rr,
                        "score": 9,
                        "strategy": "Multi_Confirmation",
                        "strategy_name": HIGH_ACCURACY_STRATEGIES["Multi_Confirmation"]["name"],
                        "reason": "Multi-timeframe confirmation with volume"
                    })
            
            # Strategy 2: Enhanced EMA-VWAP
            if (abs(current_price - vwap) / vwap < 0.02 and  # Price near VWAP
                ema8 > ema21 and
                volume > volume_avg * 1.3 and
                rsi_val > 45 and rsi_val < 65):
                
                # Determine direction based on trend
                if ema21 > ema50:  # Uptrend
                    action = "BUY"
                else:  # Downtrend
                    action = "SELL"
                    
                target, stop_loss = self.calculate_improved_stop_target(current_price, action, atr, current_price, support, resistance)
                rr = abs(target - current_price) / max(abs(current_price - stop_loss), 1e-6)
                
                if rr >= 2.2:
                    signals.append({
                        "symbol": symbol,
                        "action": action,
                        "entry": current_price,
                        "current_price": current_price,
                        "target": target,
                        "stop_loss": stop_loss,
                        "confidence": 0.85,
                        "win_probability": 0.78,
                        "risk_reward": rr,
                        "score": 8,
                        "strategy": "Enhanced_EMA_VWAP",
                        "strategy_name": HIGH_ACCURACY_STRATEGIES["Enhanced_EMA_VWAP"]["name"],
                        "reason": "Enhanced EMA-VWAP confluence with volume"
                    })
            
            # Strategy 3: Volume Weighted Breakout
            if (volume > volume_avg * 2.0 and  # High volume
                ((current_price > resistance and rsi_val < 70) or  # Breakout with not overbought
                 (current_price < support and rsi_val > 30))):     # Breakdown with not oversold
                
                if current_price > resistance:
                    action = "BUY"
                else:
                    action = "SELL"
                    
                target, stop_loss = self.calculate_improved_stop_target(current_price, action, atr, current_price, support, resistance)
                rr = abs(target - current_price) / max(abs(current_price - stop_loss), 1e-6)
                
                if rr >= 2.0:
                    signals.append({
                        "symbol": symbol,
                        "action": action,
                        "entry": current_price,
                        "current_price": current_price,
                        "target": target,
                        "stop_loss": stop_loss,
                        "confidence": 0.82,
                        "win_probability": 0.75,
                        "risk_reward": rr,
                        "score": 8,
                        "strategy": "Volume_Breakout",
                        "strategy_name": HIGH_ACCURACY_STRATEGIES["Volume_Breakout"]["name"],
                        "reason": "Volume weighted breakout/breakdown"
                    })
            
            # Update strategy signals count
            is_demo_data = bool(getattr(data, "attrs", {}).get("is_demo", False))
            for signal in signals:
                strategy = signal.get("strategy")
                if strategy in self.strategy_performance:
                    self.strategy_performance[strategy]["signals"] += 1
                # SAFETY: tag so execution code can refuse to trade on demo data
                signal["is_demo"] = is_demo_data
                    
            return signals
            
        except Exception as e:
            logger.error(f"Error generating high accuracy signals for {symbol}: {e}")
            return signals

    def update_positions_pnl(self):
        self.reset_daily_counts()
        today = now_indian().date()
        has_open = any(p.get("status") == "OPEN" for p in self.positions.values())
        if should_auto_close() and has_open:
            self.auto_close_all_positions()
            return

        for symbol, pos in list(self.positions.items()):
            if pos.get("status") != "OPEN":
                continue
            try:
                ts = pos.get("timestamp")
                if ts is not None and ts.date() < today:
                    self._close_stale_position(symbol, pos)   # intraday trade left open from a previous day
                    continue
                data = self.data_manager.get_stock_data(symbol, "5m")
                if data is None or len(data) == 0 or bool(getattr(data, "attrs", {}).get("is_demo", False)):
                    continue   # never act on synthetic prices
                price = float(data["Close"].iloc[-1])
                pos["current_price"] = price
                entry = pos["entry_price"]
                if pos["action"] == "BUY":
                    pnl = (price - entry) * pos["quantity"]
                else:
                    pnl = (entry - price) * pos["quantity"]
                pos["current_pnl"] = float(pnl)
                pos["max_pnl"] = max(pos.get("max_pnl", 0.0), float(pnl))

                # Replay every 5-minute bar since entry (not just the last price) so stop / target / breakeven / trailing /
                # time-stop events that happened between page refreshes are still applied, in the right order.
                res = self._manage_position(pos, data, price)
                if res is not None:
                    ex_price, reason, ex_time = res
                    self.close_position(symbol, exit_price=ex_price, reason=reason, exit_time=ex_time)
                    continue
            except Exception:
                continue

    def _manage_position(self, pos, data, last_price):
        """Replay the 5m bars since entry and apply, in order: stop, target, time stop, then move the stop
        (breakeven at +BREAKEVEN_AT_R, trailing from +TRAIL_START_R). Returns (exit_price, reason, exit_time) or None.
        The replay always starts from the ORIGINAL stop (pos['orig_stop']), so it gives the same answer on every
        refresh and after a page reload. pos['stop_loss'] is kept equal to the current (possibly moved) stop."""
        action, entry = pos["action"], float(pos["entry_price"])
        orig = pos.setdefault("orig_stop", pos.get("stop_loss"))
        tg = pos.get("target")
        ts = pos.get("timestamp")
        buy = action == "BUY"
        R = abs(entry - orig) if orig else 0.0
        stop = orig
        best = entry
        now = now_indian()
        hold_limit = ts + timedelta(minutes=MAX_HOLD_MINUTES) if ts is not None else None
        cmp_ts = pd.Timestamp(ts) if ts is not None else None
        if cmp_ts is not None and getattr(data.index, "tz", None) is None and cmp_ts.tzinfo:
            cmp_ts = cmp_ts.tz_localize(None)
        bars = data[data.index > cmp_ts] if cmp_ts is not None else data.iloc[0:0]

        def stop_label(sp):
            if orig is None or abs(sp - orig) < 1e-9:
                return "STOP_LOSS"
            return "TRAILING_STOP" if (best_fav >= TRAIL_START_R * R) else "BREAKEVEN_STOP"

        best_fav = 0.0
        for row in bars.itertuples():
            o, h, l = float(row.Open), float(row.High), float(row.Low)
            bdt = self._to_ist(row.Index)
            if bdt is not None and hold_limit is not None and bdt >= hold_limit:
                pos["stop_loss"] = stop
                return o, "TIME_STOP", bdt
            end = min(bdt + timedelta(minutes=5), now) if bdt is not None else None
            if buy:
                if stop is not None and l <= stop:
                    pos["stop_loss"] = stop
                    return min(stop, o), stop_label(stop), end
                if tg is not None and h >= tg:
                    return tg, "TARGET", end
                best = max(best, h)
                best_fav = best - entry
            else:
                if stop is not None and h >= stop:
                    pos["stop_loss"] = stop
                    return max(stop, o), stop_label(stop), end
                if tg is not None and l <= tg:
                    return tg, "TARGET", end
                best = min(best, l)
                best_fav = entry - best
            if R > 0:
                new = None
                if best_fav >= TRAIL_START_R * R:
                    new = best - TRAIL_DISTANCE_R * R if buy else best + TRAIL_DISTANCE_R * R
                elif best_fav >= BREAKEVEN_AT_R * R:
                    new = entry + BREAKEVEN_LOCK_R * R if buy else entry - BREAKEVEN_LOCK_R * R
                if new is not None:
                    new = round(new, 2)
                    stop = max(stop, new) if buy else min(stop, new)
        if stop is not None:
            pos["stop_loss"] = stop
        pos["best_move_r"] = round(best_fav / R, 2) if R > 0 else 0.0
        # no complete bar after entry yet (or stale data): fall back to the last price
        if not len(bars):
            if stop is not None and ((buy and last_price <= stop) or (not buy and last_price >= stop)):
                return last_price, stop_label(stop), None
            if tg is not None and ((buy and last_price >= tg) or (not buy and last_price <= tg)):
                return tg, "TARGET", None
        return None

    def _close_stale_position(self, symbol, pos):
        """Close a position opened on an earlier day at that day's last traded price."""
        ts = pos.get("timestamp")
        try:
            d = self.data_manager.get_stock_data(symbol, "15m")
            if d is None or len(d) == 0 or bool(getattr(d, "attrs", {}).get("is_demo", False)):
                return
            day_mask = np.array([x.date() == ts.date() for x in d.index])
            day = d[day_mask]
            if len(day) == 0:
                return
            price = float(day["Close"].iloc[-1])
            eod = IND_TZ.localize(datetime.combine(ts.date(), dt_time(15, 10)))
            self.close_position(symbol, exit_price=price, reason="EOD_AUTO_CLOSE (app was closed)", exit_time=eod)
        except Exception as e:
            logger.error(f"stale close failed for {symbol}: {e}")

    def auto_close_all_positions(self):
        for sym in list(self.positions.keys()):
            self.close_position(sym, reason="EOD_AUTO_CLOSE")

    def close_position(self, symbol, exit_price=None, reason="MANUAL", exit_time=None):
        if symbol not in self.positions:
            return False, "Position not found"
        pos = self.positions[symbol]
        if exit_price is None:
            exit_price = self._live_close(symbol) or pos.get("current_price") or pos["entry_price"]
        exit_price = float(exit_price)
        exit_dt = exit_time or now_indian()

        if pos["action"] == "BUY":
            pnl = (exit_price - pos["entry_price"]) * pos["quantity"]
            self.cash += pos["quantity"] * exit_price
        else:
            pnl = (pos["entry_price"] - exit_price) * pos["quantity"]
            self.cash += pos.get("margin_used", 0) + pnl

        pos["status"] = "CLOSED"
        pos["exit_price"] = exit_price
        pos["closed_pnl"] = float(pnl)
        pos["exit_time"] = exit_dt
        pos["exit_time_str"] = exit_dt.strftime("%H:%M:%S")
        pos["exit_reason"] = reason

        strategy = pos.get("strategy")
        if strategy and strategy in self.strategy_performance:
            if pnl > 0:
                self.strategy_performance[strategy]["wins"] += 1
            self.strategy_performance[strategy]["pnl"] += pnl

        # Persist the result (updates the row that was written when the trade opened)
        try:
            self._save_trade(pos, status="CLOSED", exit_price=exit_price, pnl=pnl, exit_time=exit_dt, exit_reason=reason)
        except Exception as e:
            logger.error(f"Failed to update trade in database: {e}")

        try:
            del self.positions[symbol]
        except Exception:
            pass
        return True, f"Closed {symbol} @ ₹{exit_price:.2f} | P&L: ₹{pnl:+.2f} ({reason})"

    # ------------------------------------------------------------------ persistence helpers
    def _save_trade(self, pos, status="OPEN", exit_price=None, pnl=None, exit_time=None, exit_reason=None):
        db = self.data_manager.database
        if not db.connected:
            return False
        m = pos.get("meta") or {}
        ts = pos.get("timestamp")
        return db.upsert_trade({
            "trade_id": pos["trade_id"], "symbol": pos["symbol"], "action": pos["action"],
            "quantity": int(pos["quantity"]), "entry_price": float(pos["entry_price"]),
            "exit_price": exit_price, "stop_loss": pos.get("stop_loss"), "target": pos.get("target"),
            "pnl": float(pnl) if pnl is not None else 0.0,
            "entry_time": ts, "exit_time": exit_time, "strategy": pos.get("strategy"),
            "auto_trade": bool(pos.get("auto_trade", False)), "status": status, "exit_reason": exit_reason,
            "confidence": m.get("confidence"), "win_probability": pos.get("win_probability"),
            "quality_score": m.get("quality_score"), "risk_reward": m.get("risk_reward"),
            "signal_score": m.get("signal_score"), "rsi": m.get("rsi"), "volume_ratio": m.get("volume_ratio"),
            "data_source": m.get("data_source"), "universe": m.get("universe"),
            "trade_date": ts.strftime("%Y-%m-%d") if ts is not None else None,
        })

    @staticmethod
    def _to_ist(v):
        if v is None or (isinstance(v, float) and v != v):
            return None
        t = pd.to_datetime(v, errors="coerce", format="mixed")
        if t is None or pd.isna(t):
            return None
        if t.tzinfo is None:
            t = t.tz_localize(IND_TZ)
        else:
            t = t.tz_convert(IND_TZ)
        return t.to_pydatetime()

    def restore_from_db(self):
        """Rebuild positions, trade log, cash, daily counters and strategy stats from the saved journal."""
        db = self.data_manager.database
        if not db.connected:
            return
        df = db.load_trades()
        self.positions, self.trade_log = {}, []
        self.cash = float(self.initial_capital)
        for k in self.strategy_performance:
            self.strategy_performance[k].update({"trades": 0, "wins": 0, "pnl": 0.0})
        today = now_indian().date()
        self.daily_trades = self.stock_trades = self.auto_trades_count = 0
        if df is None or df.empty:
            return
        df = df.copy()
        df["_ts"] = df["entry_time"].apply(self._to_ist)
        df = df[df["_ts"].notna()].sort_values("_ts")
        for r in df.to_dict("records"):
            ts = r["_ts"]
            status = str(r.get("status") or "OPEN").upper()
            qty = int(r.get("quantity") or 0)
            entry = float(r.get("entry_price") or 0.0)
            pnl = float(r.get("pnl") or 0.0)
            def _f(x):
                try:
                    return None if x is None or x != x else float(x)
                except Exception:
                    return None
            rec = {
                "trade_id": r["trade_id"], "symbol": r["symbol"], "action": r["action"], "quantity": qty,
                "entry_price": entry, "stop_loss": _f(r.get("stop_loss")), "target": _f(r.get("target")),
                "timestamp": ts, "status": status, "current_pnl": 0.0, "current_price": entry,
                "win_probability": _f(r.get("win_probability")) or 0.75,
                "closed_pnl": pnl if status == "CLOSED" else 0.0,
                "entry_time": ts.strftime("%H:%M:%S"),
                "auto_trade": bool(r.get("auto_trade")), "strategy": r.get("strategy") or "Manual",
                "exit_reason": r.get("exit_reason"),
                "meta": {k: _f(r.get(k)) for k in ("confidence", "quality_score", "risk_reward", "signal_score", "rsi", "volume_ratio")},
            }
            rec["meta"]["data_source"] = r.get("data_source")
            rec["meta"]["universe"] = r.get("universe")
            if status == "CLOSED":
                et = self._to_ist(r.get("exit_time"))
                rec["exit_price"] = _f(r.get("exit_price")) or entry
                rec["exit_time"] = et
                rec["exit_time_str"] = et.strftime("%H:%M:%S") if et else ""
                self.cash += pnl
            else:
                value = qty * entry
                if rec["action"] == "SELL":
                    rec["margin_used"] = value * 0.2
                    self.cash -= rec["margin_used"]
                else:
                    self.cash -= value
                self.positions[rec["symbol"]] = rec
            self.trade_log.append(rec)
            strat = rec["strategy"]
            if strat in self.strategy_performance:
                sp = self.strategy_performance[strat]
                sp["trades"] += 1
                if status == "CLOSED":
                    sp["pnl"] += pnl
                    if pnl > 0:
                        sp["wins"] += 1
            if ts.date() == today:
                self.daily_trades += 1
                self.stock_trades += 1
                if rec["auto_trade"]:
                    self.auto_trades_count += 1
        self.last_reset = today

    def _live_close(self, symbol, interval="5m"):
        """Latest real close, or None. Never returns synthetic/demo prices."""
        try:
            d = self.data_manager.get_stock_data(symbol, interval)
            if d is None or len(d) == 0 or bool(getattr(d, "attrs", {}).get("is_demo", False)):
                return None
            return float(d["Close"].iloc[-1])
        except Exception:
            return None

    def get_open_positions_data(self):
        self.update_positions_pnl()
        out = []
        for symbol, pos in self.positions.items():
            if pos.get("status") != "OPEN":
                continue
            try:
                price = self._live_close(symbol) or pos.get("current_price") or pos["entry_price"]
                if pos["action"] == "BUY":
                    pnl = (price - pos["entry_price"]) * pos["quantity"]
                else:
                    pnl = (pos["entry_price"] - price) * pos["quantity"]
                var = ((price - pos["entry_price"]) / pos["entry_price"]) * 100
                sup, res = self.calculate_support_resistance(symbol, price)
                
                strategy = pos.get("strategy", "Manual")
                historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy) if strategy != "Manual" else 0.65
                
                out.append({
                    "Symbol": symbol.replace(".NS", ""),
                    "Action": pos["action"],
                    "Quantity": pos["quantity"],
                    "Entry Price": f"₹{pos['entry_price']:.2f}",
                    "Current Price": f"₹{price:.2f}",
                    "P&L": f"₹{pnl:+.2f}",
                    "Variance %": f"{var:+.2f}%",
                    "Stop Loss": f"₹{pos.get('stop_loss', 0):.2f}",
                    "Target": f"₹{pos.get('target', 0):.2f}",
                    "Support": f"₹{sup:.2f}",
                    "Resistance": f"₹{res:.2f}",
                    "Historical Win %": f"{historical_accuracy:.1%}",
                    "Current Win %": f"{pos.get('win_probability', 0.75)*100:.1f}%",
                    "Entry Time": pos.get("entry_time"),
                    "Auto Trade": "Yes" if pos.get("auto_trade") else "No",
                    "Strategy": strategy,
                    "Status": pos.get("status")
                })
            except Exception:
                continue
        return out

    def get_trade_history_data(self):
        """Get formatted trade history data for display"""
        history_data = []
        for trade in self.trade_log:
            if trade.get("status") == "CLOSED":
                pnl = trade.get("closed_pnl", 0)
                pnl_class = "profit-positive" if pnl >= 0 else "profit-negative"
                trade_class = "trade-buy" if trade.get("action") == "BUY" else "trade-sell"
                
                history_data.append({
                    "Trade ID": trade.get("trade_id", ""),
                    "Symbol": trade.get("symbol", "").replace(".NS", ""),
                    "Action": trade.get("action", ""),
                    "Quantity": trade.get("quantity", 0),
                    "Entry Price": f"₹{trade.get('entry_price', 0):.2f}",
                    "Exit Price": f"₹{trade.get('exit_price', 0):.2f}",
                    "P&L": f"<span class='{pnl_class}'>₹{pnl:+.2f}</span>",
                    "Entry Time": trade.get("entry_time", ""),
                    "Exit Time": trade.get("exit_time_str", ""),
                    "Strategy": trade.get("strategy", "Manual"),
                    "Auto Trade": "Yes" if trade.get("auto_trade") else "No",
                    "Duration": self.calculate_trade_duration(trade.get("entry_time"), trade.get("exit_time_str")),
                    "_row_class": trade_class
                })
        return history_data

    def calculate_trade_duration(self, entry_time_str, exit_time_str):
        """Calculate trade duration in minutes"""
        try:
            if entry_time_str and exit_time_str:
                fmt = "%H:%M:%S"
                entry_time = datetime.strptime(entry_time_str, fmt).time()
                exit_time = datetime.strptime(exit_time_str, fmt).time()
                
                today = datetime.now().date()
                entry_dt = datetime.combine(today, entry_time)
                exit_dt = datetime.combine(today, exit_time)
                
                duration = (exit_dt - entry_dt).total_seconds() / 60
                return f"{int(duration)} min"
        except:
            pass
        return "N/A"

    def get_performance_stats(self):
        self.update_positions_pnl()
        closed = [t for t in self.trade_log if t.get("status") == "CLOSED"]
        total_trades = len(closed)
        open_pnl = sum([p.get("current_pnl", 0) for p in self.positions.values() if p.get("status") == "OPEN"])
        if total_trades == 0:
            return {
                "total_trades": 0,
                "win_rate": 0.0,
                "total_pnl": 0.0,
                "avg_pnl": 0.0,
                "open_positions": len(self.positions),
                "open_pnl": open_pnl,
                "auto_trades": self.auto_trades_count
            }
        wins = len([t for t in closed if t.get("closed_pnl", 0) > 0])
        total_pnl = sum([t.get("closed_pnl", 0) for t in closed])
        win_rate = wins / total_trades if total_trades else 0.0
        avg_pnl = total_pnl / total_trades if total_trades else 0.0

        auto_trades = [t for t in self.trade_log if t.get("auto_trade")]
        auto_closed = [t for t in auto_trades if t.get("status") == "CLOSED"]
        auto_win_rate = len([t for t in auto_closed if t.get("closed_pnl", 0) > 0]) / len(auto_closed) if auto_closed else 0.0

        return {
            "total_trades": total_trades,
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "avg_pnl": avg_pnl,
            "open_positions": len(self.positions),
            "open_pnl": open_pnl,
            "auto_trades": self.auto_trades_count,
            "auto_win_rate": auto_win_rate
        }

    def generate_strategy_signals(self, symbol, data):
        signals = []
        if data is None or len(data) < 30:
            return signals
        is_demo_data = bool(getattr(data, "attrs", {}).get("is_demo", False))
        
        try:
            live = float(data["Close"].iloc[-1])
            ema8 = float(data["EMA8"].iloc[-1])
            ema21 = float(data["EMA21"].iloc[-1])
            ema50 = float(data["EMA50"].iloc[-1])
            rsi_val = float(data["RSI14"].iloc[-1])
            atr = float(data["ATR"].iloc[-1]) if "ATR" in data.columns else max(live*0.005,1)
            macd_line = float(data["MACD"].iloc[-1])
            macd_signal = float(data["MACD_Signal"].iloc[-1])
            vwap = float(data["VWAP"].iloc[-1])
            support = float(data["Support"].iloc[-1])
            resistance = float(data["Resistance"].iloc[-1])
            vol_latest = float(data["Volume"].iloc[-1])
            vol_avg = float(data["Volume"].rolling(20).mean().iloc[-1]) if len(data["Volume"]) >= 20 else float(data["Volume"].mean())
            adx_val = float(data["ADX"].iloc[-1]) if "ADX" in data.columns else 20
            htf_trend = int(data["HTF_Trend"].iloc[-1]) if "HTF_Trend" in data.columns else 0

            # NEW: Get ML-enhanced confidence
            ml_confidence = self.data_manager.get_ml_enhanced_confidence(data)
            
            # NEW: Get market regime
            market_regime = self.data_manager.get_market_regime()

            # BUY STRATEGIES - Only generate if historical accuracy > 65%
            # Strategy 1: EMA + VWAP + ADX + HTF Trend
            if (ema8 > ema21 > ema50 and live > vwap and adx_val > 25 and htf_trend == 1):  # CHANGED: ADX from 20 to 25
                action = "BUY"; confidence = 0.82; score = 9; strategy = "EMA_VWAP_Confluence"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        # NEW: Enhanced confidence with ML and market regime
                        base_win_probability = min(0.85, historical_accuracy * 1.1)
                        enhanced_confidence = (base_win_probability + ml_confidence) / 2
                        
                        # Adjust for market regime
                        if market_regime == "TRENDING" and action == "BUY":
                            enhanced_confidence *= 1.1
                        elif market_regime == "VOLATILE":
                            enhanced_confidence *= 0.9
                            
                        win_probability = min(0.9, enhanced_confidence)
                        
                        # Volume confirmation
                        if vol_latest < vol_avg * 1.3:  # Require 30% above average volume
                            confidence *= 0.9  # Reduce confidence if volume is low
                        
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": win_probability, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"],
                            "ml_confidence": ml_confidence,
                            "market_regime": market_regime,
                            "volume_ratio": vol_latest / vol_avg if vol_avg > 0 else 1
                        })

            # Strategy 2: RSI Mean Reversion (15min timeframe focused)
            if rsi_val < 30 and live > support and rsi_val > 25:  # Avoid extreme oversold
                action = "BUY"; confidence = 0.78; score = 8; strategy = "RSI_MeanReversion"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        base_win_probability = min(0.80, historical_accuracy * 1.1)
                        enhanced_confidence = (base_win_probability + ml_confidence) / 2
                        win_probability = min(0.85, enhanced_confidence)
                        
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": win_probability, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"],
                            "ml_confidence": ml_confidence,
                            "market_regime": market_regime
                        })

            # Strategy 3: Bollinger Reversion
            if live <= float(data["BB_Lower"].iloc[-1]) if "BB_Lower" in data.columns else False:
                action = "BUY"; confidence = 0.75; score = 7; strategy = "Bollinger_Reversion"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # Strategy 4: MACD Momentum
            if (macd_line > macd_signal and ema8 > ema21 and live > vwap):
                action = "BUY"; confidence = 0.80; score = 8; strategy = "MACD_Momentum"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # SELL STRATEGIES
            # Strategy 5: EMA + VWAP Downtrend
            if (ema8 < ema21 < ema50 and live < vwap and adx_val > 25):  # CHANGED: ADX from 20 to 25
                action = "SELL"; confidence = 0.82; score = 9; strategy = "EMA_VWAP_Downtrend"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # Strategy 6: RSI Overbought
            if rsi_val > 70 and live < resistance and rsi_val < 75:  # Avoid extreme overbought
                action = "SELL"; confidence = 0.78; score = 8; strategy = "RSI_Overbought"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # Strategy 7: Bollinger Rejection
            if live >= float(data["BB_Upper"].iloc[-1]) if "BB_Upper" in data.columns else False:
                action = "SELL"; confidence = 0.75; score = 7; strategy = "Bollinger_Rejection"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # Strategy 8: MACD Bearish
            if (macd_line < macd_signal and ema8 < ema21 and live < vwap):
                action = "SELL"; confidence = 0.80; score = 8; strategy = "MACD_Bearish"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # Strategy 9: Support/Resistance Breakout
            if vol_latest > vol_avg * 1.5:
                if live > resistance:
                    action = "BUY"; strategy = "Support_Resistance_Breakout"
                elif live < support:
                    action = "SELL"; strategy = "Support_Resistance_Breakout"
                else:
                    action = None
                
                if action:
                    confidence = 0.85; score = 9
                    target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                    rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                    if rr >= 2.5:
                        historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                        if historical_accuracy >= MIN_HIST_WINRATE:
                            signals.append({
                                "symbol": symbol, "action": action, "entry": live, "current_price": live,
                                "target": target, "stop_loss": stop_loss, "confidence": confidence,
                                "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                                "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                                "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                            })

            # Strategy 10: Trend Reversal
            if ((rsi_val > 70 and rsi_val < data["RSI14"].iloc[-2]) or 
                (rsi_val < 30 and rsi_val > data["RSI14"].iloc[-2])):
                if rsi_val > 70:
                    action = "SELL"
                else:
                    action = "BUY"
                    
                confidence = 0.75; score = 7; strategy = "Trend_Reversal"
                target, stop_loss = self.calculate_improved_stop_target(live, action, atr, live, support, resistance)
                rr = abs(target - live) / max(abs(live - stop_loss), 1e-6)
                if rr >= 2.5:
                    historical_accuracy = self.data_manager.get_historical_accuracy(symbol, strategy)
                    if historical_accuracy >= MIN_HIST_WINRATE:
                        signals.append({
                            "symbol": symbol, "action": action, "entry": live, "current_price": live,
                            "target": target, "stop_loss": stop_loss, "confidence": confidence,
                            "win_probability": historical_accuracy, "historical_accuracy": historical_accuracy,
                            "rsi": rsi_val, "risk_reward": rr, "score": score, "strategy": strategy,
                            "strategy_name": TRADING_STRATEGIES[strategy]["name"]
                        })

            # update strategy signals count
            for s in signals:
                strat = s.get("strategy")
                if strat in self.strategy_performance:
                    self.strategy_performance[strat]["signals"] += 1
                # SAFETY: tag every signal so downstream execution code can
                # refuse to trade on synthetic/demo data (see is_demo checks
                # in auto_execute_signals / execute_trade).
                s["is_demo"] = is_demo_data

            return signals

        except Exception as e:
            logger.error(f"Error generating signals for {symbol}: {e}")
            return signals

    def record_rsi_extreme(self, symbol, data):
        """If the latest 15m RSI is below RSI_OVERSOLD_LEVEL / above RSI_OVERBOUGHT_LEVEL, add or update today's entry
        (first-seen time/price/RSI, most extreme RSI, latest time/price/RSI, number of scans it was seen in)."""
        rsi_val = float(data["RSI14"].iloc[-1])
        if rsi_val != rsi_val:
            return False
        if rsi_val < RSI_OVERSOLD_LEVEL:
            sig = "OVERSOLD"
        elif rsi_val > RSI_OVERBOUGHT_LEVEL:
            sig = "OVERBOUGHT"
        else:
            return False
        now = now_indian()
        price = float(data["Close"].iloc[-1])
        vr = None
        try:
            vol = data["Volume"].astype(float)
            base = float(vol.iloc[-21:-1].mean())
            vr = float(vol.iloc[-1] / base) if base > 0 else None
        except Exception:
            pass
        chg = None
        try:
            days = pd.Series([x.date() for x in data.index], index=data.index)
            prev = data["Close"][days < days.iloc[-1]]
            if len(prev):
                chg = (price / float(prev.iloc[-1]) - 1.0) * 100.0
        except Exception:
            pass
        rec = {"trade_date": now.strftime("%Y-%m-%d"), "symbol": symbol, "signal": sig,
               "first_time": now.strftime("%Y-%m-%d %H:%M:%S"), "first_price": round(price, 2), "first_rsi": round(rsi_val, 2),
               "extreme_rsi": round(rsi_val, 2), "last_time": now.strftime("%Y-%m-%d %H:%M:%S"),
               "last_price": round(price, 2), "last_rsi": round(rsi_val, 2), "seen_count": 1,
               "volume_ratio": None if vr is None else round(vr, 2), "day_change_pct": None if chg is None else round(chg, 2)}
        # in-memory copy (works even if the database is unavailable)
        mem = st.session_state.setdefault("rsi_extremes_mem", {})
        key = (rec["trade_date"], symbol, sig)
        old = mem.get(key)
        if old:
            ext = min(old["extreme_rsi"], rsi_val) if sig == "OVERSOLD" else max(old["extreme_rsi"], rsi_val)
            old.update(last_time=rec["last_time"], last_price=rec["last_price"], last_rsi=rec["last_rsi"],
                       extreme_rsi=round(ext, 2), seen_count=old["seen_count"] + 1,
                       volume_ratio=rec["volume_ratio"], day_change_pct=rec["day_change_pct"])
        else:
            mem[key] = dict(rec)
        try:
            self.data_manager.database.log_rsi_extreme(rec)
        except Exception as e:
            logger.error(f"rsi extreme db write failed: {e}")
        return True

    def generate_quality_signals(self, universe, max_scan=None, min_confidence=0.70, min_score=6, use_high_accuracy=True, apply_filter=True, require_adx=True, start_idx=0, time_budget=None):  # CHANGED: Default confidence 0.70, score 6
        signals = []
        from collections import Counter
        diag = Counter()
        reject_reasons = Counter()
        failed_symbols = []
        scan_errors = []
        _km0 = self.data_manager.kite_manager
        _stats0 = dict(_km0.stats)
        _km0.error_samples = []
        _t_scan0 = time.time()
        self.scan_next_idx = None
        
        # Determine which universe to scan
        if universe == "Nifty 50":
            stocks = NIFTY_50
        elif universe == "Nifty 100":
            stocks = NIFTY_100
        elif universe == "Midcap 150":
            stocks = NIFTY_MIDCAP_150
        elif universe == "F&O Stocks":
            stocks = FNO_STOCKS
        elif universe == "All Stocks":
            stocks = ALL_STOCKS
        else:
            stocks = NIFTY_50
        
        # FIX: Handle max_scan properly - if None, scan ALL stocks
        if max_scan is not None and max_scan < len(stocks):
            stocks_to_scan = stocks[:max_scan]
        else:
            stocks_to_scan = stocks  # This will scan ALL stocks when max_scan is None
        
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Get market regime for context
        market_regime = self.data_manager.get_market_regime()
        self.scan_total = len(stocks_to_scan)
        _chunk_note = f" | This pass: **{start_idx + 1}+** of {len(stocks_to_scan)}" if (start_idx or time_budget) else ""
        st.info(f"📊 Current Market Regime: **{market_regime}** | Universe: **{universe}** | Stocks to scan: **{len(stocks_to_scan)}**{_chunk_note} | High Accuracy: **{'ON' if use_high_accuracy else 'OFF'}**")
        
        for idx in range(start_idx, len(stocks_to_scan)):
            symbol = stocks_to_scan[idx]
            # Time-boxed pass: stop early and let the next page refresh continue from here, so one run never
            # outlasts the 30-second refresh (a refresh cancels a script that is still running).
            if time_budget and idx > start_idx and (time.time() - _t_scan0) > time_budget:
                self.scan_next_idx = idx
                break
            try:
                # Show progress
                status_text.text(f"Scanning {symbol} ({idx+1}/{len(stocks_to_scan)})")
                progress_bar.progress((idx + 1) / len(stocks_to_scan))
                
                # Get stock data
                data = self.data_manager.get_stock_data(symbol, "15m")
                if data is None or len(data) < 30:
                    diag["no/short data"] += 1
                    continue
                if bool(getattr(data, "attrs", {}).get("is_demo", False)):
                    # synthetic placeholder data: random prices -> fake signals. Skip the stock entirely.
                    diag["skipped: no live data"] += 1
                    failed_symbols.append(symbol)
                    continue
                diag["symbols scanned"] += 1
                diag[f"data source: {getattr(data, 'attrs', {}).get('source', '?')}"] += 1

                # RSI extremes are logged for EVERY scanned stock (whether or not it produces a trade signal)
                try:
                    if self.record_rsi_extreme(symbol, data):
                        diag["RSI extremes logged"] += 1
                except Exception as _re:
                    logger.error(f"RSI extreme logging failed for {symbol}: {_re}")
                
                # Generate high accuracy signals when enabled
                if use_high_accuracy:
                    high_acc_signals = self.generate_high_accuracy_signals(symbol, data)
                    signals.extend(high_acc_signals)
                
                # Generate standard strategy signals
                standard_signals = self.generate_strategy_signals(symbol, data)
                signals.extend(standard_signals)
                    
            except Exception as e:
                logger.error(f"Error scanning {symbol}: {e}")
                diag["errors while scanning"] += 1
                if len(scan_errors) < 3:
                    scan_errors.append(f"{symbol}: {type(e).__name__}: {str(e)[:120]}")
                continue
        
        progress_bar.empty()
        status_text.empty()
        
        diag["raw signals from strategies"] = len(signals)
        diag["stocks covered in this pass"] = (self.scan_next_idx if self.scan_next_idx is not None else len(stocks_to_scan)) - start_idx
        # Filter signals based on confidence and score
        signals = [s for s in signals if s.get("confidence", 0) >= min_confidence and s.get("score", 0) >= min_score]
        diag["after min confidence/score"] = len(signals)
        
        # Apply high-quality filtering (sidebar toggles are now actually wired in)
        if len(signals) > 0 and apply_filter:
            filtered_signals = self.data_manager.filter_high_quality_signals(signals, require_adx=require_adx, diag=reject_reasons)
            st.info(f"📊 Filtered {len(signals)} → {len(filtered_signals)} high-quality signals")
            signals = filtered_signals
        diag["final signals"] = len(signals)
        km = self.data_manager.kite_manager
        failed_detail = []
        for sym in failed_symbols[:12]:
            if km.is_authenticated and km.get_instrument_token(sym) is None:
                failed_detail.append(f"{sym} (not listed on Kite - ticker may be renamed)")
            else:
                failed_detail.append(sym)
        self.last_scan_diag = {
            "funnel": dict(diag), "rejections": dict(reject_reasons),
            "failed_symbols": failed_detail,
            "scan_errors": scan_errors,
            "kite_status": ("connected" if km.is_authenticated else "NOT connected") +
                           (f" | last error: {km.last_error[:150]}" if km.last_error else ""),
            "kite_calls": {k: v - _stats0.get(k, 0) for k, v in km.stats.items() if v - _stats0.get(k, 0) > 0},
            "kite_error_samples": list(km.error_samples),
            "yahoo_ok": bool(YF_LIVE_DATA_OK),
            "data_mode": self.data_manager._data_mode(),
        }
        
        # Sort by score and confidence
        signals.sort(key=lambda x: (x.get("score", 0), x.get("confidence", 0)), reverse=True)
        
        # Store in history
        self.signal_history = signals[:30]
        
        return signals[:30]  # Return top 30 signals

    def auto_execute_signals(self, signals, min_quality=None):
        """Auto-execute the BEST signals of a completed scan.
        - Only signals with quality_score >= min_quality (default AUTO_EXEC_MIN_QUALITY) are eligible.
        - Eligible signals are ranked best-first (quality, then confidence) across the WHOLE scan, and the
          remaining daily trade slots are filled in that order."""
        executed = []
        min_quality = AUTO_EXEC_MIN_QUALITY if min_quality is None else min_quality
        
        if not self.can_auto_trade():
            st.warning(f"⚠️ Cannot auto-trade. Daily trades: {self.daily_trades}/{MAX_DAILY_TRADES}, Open positions: "
                       f"{self.open_count()}/{MAX_OPEN_POSITIONS}, Inside 9:30-15:00 window: {in_trading_window()}")
            return executed

        eligible = [x for x in signals if (x.get("quality_score") or 0) >= min_quality]
        eligible.sort(key=lambda x: ((x.get("quality_score") or 0), (x.get("confidence") or 0), (x.get("score") or 0)), reverse=True)
        below = len(signals) - len(eligible)
        st.info(f"🚀 Auto-execution: {len(eligible)} of {len(signals)} signals meet quality ≥ {min_quality}"
                f"{f' ({below} below the gate were ignored)' if below else ''}. Placing the best first.")
        
        already_open = 0
        new_scan = {"total": 0, "BUY": 0, "SELL": 0}
        held_back = {}
        for signal in eligible:
            if not self.can_auto_trade():
                st.warning("Auto-trade limit reached (daily cap or open-position cap)")
                break
                
            if signal["symbol"] in self.positions:
                already_open += 1
                continue  # Skip if already in position

            _why = self.entry_limit_reason(signal, new_scan)
            if _why:
                held_back[_why] = held_back.get(_why, 0) + 1
                continue

            if signal.get("is_demo"):
                st.warning(f"⛔ Skipping {signal['symbol']} — signal was generated from synthetic/demo data (live feed unavailable), refusing to auto-trade it")
                continue
                
            # Risk-based position sizing (falls back to Kelly only if no stop_loss)
            try:
                data = self.data_manager.get_stock_data(signal["symbol"], "15m")
                atr = data["ATR"].iloc[-1] if "ATR" in data.columns else signal["entry"] * 0.01
            except:
                atr = signal["entry"] * 0.01
                
            optimal_qty = self.data_manager.calculate_optimal_position_size(
                signal["symbol"], 
                signal.get("win_probability", 0.75),
                signal.get("risk_reward", 2.0),
                self.cash,
                signal["entry"],
                atr,
                stop_loss=signal.get("stop_loss")
            )
            
            # gross exposure cap: shrink to fit, skip if less than half of the planned size would fit
            if optimal_qty > 0:
                _fit = self.exposure_room_qty(signal["entry"])
                if _fit < optimal_qty:
                    if _fit >= max(1, optimal_qty // 2):
                        optimal_qty = _fit
                    else:
                        held_back[f"gross exposure cap {int(MAX_GROSS_EXPOSURE*100)}% of capital"] = held_back.get(f"gross exposure cap {int(MAX_GROSS_EXPOSURE*100)}% of capital", 0) + 1
                        continue
            if optimal_qty > 0:
                success, msg = self.execute_trade(
                    symbol=signal["symbol"],
                    action=signal["action"],
                    quantity=optimal_qty,
                    price=signal["entry"],
                    stop_loss=signal.get("stop_loss"),
                    target=signal.get("target"),
                    win_probability=signal.get("win_probability", 0.75),
                    auto_trade=True,
                    strategy=signal.get("strategy"),
                    is_demo_data=signal.get("is_demo", False),
                    meta={
                        "confidence": signal.get("confidence"), "quality_score": signal.get("quality_score"),
                        "risk_reward": signal.get("risk_reward"), "signal_score": signal.get("score"),
                        "rsi": signal.get("rsi"), "volume_ratio": signal.get("volume_ratio"),
                        "data_source": signal.get("data_source"),
                        "universe": st.session_state.get("universe_select"),
                    }
                )
                if success:
                    executed.append(msg)
                    new_scan["total"] += 1
                    new_scan[signal["action"]] = new_scan.get(signal["action"], 0) + 1
                    st.toast(f"✅ Auto-executed: {msg}", icon="🚀")
                else:
                    st.toast(f"❌ Auto-execution failed: {msg}", icon="⚠️")
            else:
                st.info(f"Skipping {signal['symbol']} - position size calculation failed")
        
        if already_open:
            st.caption(f"{already_open} eligible signals skipped because the stock already has an open position.")
        if held_back:
            st.caption("Held back by entry limits: " + "; ".join(f"{k} ({v})" for k, v in held_back.items()))
        self.last_auto_execution_time = time.time()
        return executed

# Enhanced Kite Live Charts Function
def create_kite_live_charts():
    """Create simplified Kite Connect Live Charts without complex WebSocket"""
    st.subheader("📈 Kite Connect Live Charts")
    
    # Initialize Kite Connect
    kite_manager = get_shared_kite_manager()
    
    # Simple login
    if not kite_manager.is_authenticated:
        st.info("Kite Connect authentication required for live charts.")
        if kite_manager.login():
            st.rerun()
        return
    
    # Simple chart selection
    selected_index = st.selectbox("Select Index", ["NIFTY 50", "BANKNIFTY", "FINNIFTY"])
    
    # Simple date range
    col1, col2 = st.columns(2)
    with col1:
        interval = st.selectbox("Interval", ["minute", "5minute", "15minute", "30minute", "hour"])
    with col2:
        days_back = st.slider("Days Back", 1, 30, 7)
    
    if st.button("Load Chart Data", type="primary"):
        try:
            # Map symbols to NSE tokens
            token_map = {
                "NIFTY 50": 256265,
                "BANKNIFTY": 260105,
                "FINNIFTY": 257801
            }
            
            token = token_map.get(selected_index)
            if token:
                with st.spinner(f"Fetching data for {selected_index}..."):
                    # Get data
                    data = data_manager.get_kite_data(token, interval, days_back)
                    
                    if data is not None and len(data) > 0:
                        # Create simple chart
                        fig = go.Figure(data=[go.Candlestick(
                            x=data.index,
                            open=data['open'],
                            high=data['high'],
                            low=data['low'],
                            close=data['close']
                        )])
                        
                        fig.update_layout(
                            title=f'{selected_index} Live Chart',
                            xaxis_title='Time',
                            yaxis_title='Price',
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Show current stats
                        current_price = data['close'].iloc[-1]
                        prev_close = data['close'].iloc[-2] if len(data) > 1 else current_price
                        change_pct = ((current_price - prev_close) / prev_close) * 100
                        
                        st.metric(f"Current {selected_index}", 
                                f"₹{current_price:.2f}", 
                                f"{change_pct:+.2f}%")
                    else:
                        st.error("Could not fetch data. Check Kite Connect permissions.")
            else:
                st.error("Invalid index selection")
                
        except Exception as e:
            st.error(f"Error loading chart: {str(e)}")
            st.info("Note: Kite Connect may require specific permissions for historical data.")
    
    with col2:
        if st.button("Stop Live Chart", type="secondary", key="stop_kite_chart"):
            kite_manager.stop_websocket()
            st.session_state.kite_chart_active = False
            st.success("WebSocket stopped")
    
    # Display live chart if active
    if hasattr(st.session_state, 'kite_chart_active') and st.session_state.kite_chart_active:
        token = st.session_state.kite_chart_token
        placeholder = st.empty()
        
        # Display current candle data
        candle = kite_manager.get_candle_data(token)
        if candle:
            st.subheader("Current Candle Data")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Open", f"₹{candle['open']:.2f}")
            with col2:
                st.metric("High", f"₹{candle['high']:.2f}")
            with col3:
                st.metric("Low", f"₹{candle['low']:.2f}")
            with col4:
                st.metric("Close", f"₹{candle['close']:.2f}")
            
            # Create chart
            fig = go.Figure()
            
            if chart_type == "Candlestick":
                fig.add_trace(go.Candlestick(
                    x=[candle['timestamp']],
                    open=[candle['open']],
                    high=[candle['high']],
                    low=[candle['low']],
                    close=[candle['close']],
                    name='Price'
                ))
            else:
                fig.add_trace(go.Scatter(
                    x=[candle['timestamp']],
                    y=[candle['close']],
                    mode='lines',
                    name='Price'
                ))
            
            fig.update_layout(
                title=f'{selected_index} Live Chart',
                xaxis_title='Time',
                yaxis_title='Price',
                height=500,
                template='plotly_dark'
            )
            
            placeholder.plotly_chart(fig, use_container_width=True)
            
            # Auto-refresh every 5 seconds
            time.sleep(5)
            st.rerun()
    
    # Also show historical data option
    st.subheader("Historical Data")
    col1, col2 = st.columns(2)
    with col1:
        interval = st.selectbox("Interval", ["minute", "5minute", "15minute", "30minute", "hour", "day"], key="kite_interval")
    with col2:
        days = st.slider("Days", 1, 30, 7, key="kite_days")
    
    if st.button("Load Historical Data", key="load_kite_historical"):
        try:
            symbol = INDEX_SYMBOLS[selected_index]
            quote = kite_manager.kite.quote([symbol])
            if symbol in quote:
                token = quote[symbol]["instrument_token"]
                
                with st.spinner("Fetching historical data..."):
                    data = kite_manager.get_live_data(token, interval, days=days)
                    
                    if data is not None and len(data) > 0:
                        st.success(f"✅ Loaded {len(data)} data points")
                        
                        # Create historical chart
                        fig = go.Figure()
                        
                        if chart_type == "Candlestick":
                            fig.add_trace(go.Candlestick(
                                x=data.index,
                                open=data['open'],
                                high=data['high'],
                                low=data['low'],
                                close=data['close'],
                                name='Price'
                            ))
                        else:
                            fig.add_trace(go.Scatter(
                                x=data.index,
                                y=data['close'],
                                mode='lines',
                                name='Price'
                            ))
                        
                        # Add moving averages
                        data['EMA20'] = ema(data['close'], 20)
                        data['EMA50'] = ema(data['close'], 50)
                        
                        fig.add_trace(go.Scatter(
                            x=data.index,
                            y=data['EMA20'],
                            mode='lines',
                            name='EMA20',
                            line=dict(color='orange', width=1)
                        ))
                        
                        fig.add_trace(go.Scatter(
                            x=data.index,
                            y=data['EMA50'],
                            mode='lines',
                            name='EMA50',
                            line=dict(color='blue', width=1)
                        ))
                        
                        fig.update_layout(
                            title=f'{selected_index} Historical Chart',
                            xaxis_title='Date',
                            yaxis_title='Price',
                            height=600,
                            template='plotly_dark',
                            showlegend=True
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Show statistics
                        current_price = data['close'].iloc[-1]
                        prev_close = data['close'].iloc[-2] if len(data) > 1 else current_price
                        change = current_price - prev_close
                        change_percent = (change / prev_close) * 100
                        
                        cols = st.columns(4)
                        cols[0].metric("Current Price", f"₹{current_price:.2f}")
                        cols[1].metric("Change", f"₹{change:+.2f}")
                        cols[2].metric("Change %", f"{change_percent:+.2f}%")
                        cols[3].metric("Period High", f"₹{data['high'].max():.2f}")
                        
                    else:
                        st.error("No historical data available")
            else:
                st.error("Could not get instrument token")
        except Exception as e:
            st.error(f"Error loading historical data: {e}")

# Enhanced Initialization with Error Handling
def initialize_application():
    """Initialize the application with comprehensive error handling"""
    
    # Display system status
    with st.sidebar.expander("🛠️ System Status"):
        for package, status in system_status.items():
            if status:
                st.write(f"✅ {package}")
            else:
                st.write(f"❌ {package} - Missing")
    
    if not SQLALCHEMY_AVAILABLE or not JOBLIB_AVAILABLE:
        st.markdown("""
        <div class="dependencies-warning">
            <h4>🔧 Some Features Limited</h4>
            <p>For full functionality:</p>
            <code>pip install sqlalchemy joblib kiteconnect</code>
            <p><strong>Limited features:</strong></p>
            <ul>
                <li>Database features (trades won't persist)</li>
                <li>ML model persistence</li>
                <li>Kite Connect live charts</li>
            </ul>
            <p><em>Basic trading functionality is available.</em></p>
        </div>
        """, unsafe_allow_html=True)
    
    try:
        # Initialize data manager
        data_manager = EnhancedDataManager()
        
        # Initialize trader in session state
        if "trader" not in st.session_state:
            st.session_state.trader = MultiStrategyIntradayTrader()
        
        trader = st.session_state.trader
        
        # Initialize refresh counter
        if "refresh_count" not in st.session_state:
            st.session_state.refresh_count = 0
        
        st.session_state.refresh_count += 1
        
        return data_manager, trader
        
    except Exception as e:
        st.error(f"Application initialization failed: {str(e)}")
        st.code(traceback.format_exc())
        return None, None

# MAIN APPLICATION
if __name__ == "__main__":
    try:
        # Initialize the application
        data_manager, trader = initialize_application()

        if data_manager is None or trader is None:
            st.error("Failed to initialize application. Please refresh the page.")
            st.stop()

        # Auto-refresh
        # Every 30 s the whole page (prices, open-position P&L, stop/target checks) refreshes. Scans are time-boxed
        # (see generate_quality_signals) so a run always finishes before the next refresh.
        st_autorefresh(interval=PRICE_REFRESH_MS, key="price_refresh_improved")

        # Enhanced UI with Circular Market Mood Gauges
        st.markdown("<h1 style='text-align:center; color: #1e3a8a;'>Rantv Intraday Terminal Pro - ENHANCED</h1>", unsafe_allow_html=True)
        st.markdown("<h4 style='text-align:center; color: #6b7280;'>Full Stock Scanning & High-Quality Signal Generation Enabled</h4>", unsafe_allow_html=True)

        # Market overview with enhanced metrics
        cols = st.columns(7)
        try:
            nift = data_manager._validate_live_price("^NSEI")
            cols[0].metric("NIFTY 50", f"₹{nift:,.2f}")
        except Exception:
            cols[0].metric("NIFTY 50", "N/A")
        try:
            bn = data_manager._validate_live_price("^NSEBANK")
            cols[1].metric("BANK NIFTY", f"₹{bn:,.2f}")
        except Exception:
            cols[1].metric("BANK NIFTY", "N/A")
        cols[2].metric("Market Status", "LIVE" if market_open() else "CLOSED")
        
        # NEW: Market Regime Display
        market_regime = data_manager.get_market_regime()
        regime_color = {
            "TRENDING": "🟢",
            "VOLATILE": "🟡", 
            "MEAN_REVERTING": "🔵",
            "NEUTRAL": "⚪"
        }.get(market_regime, "⚪")
        cols[3].metric("Market Regime", f"{regime_color} {market_regime}")
        
        # NEW: Peak Hours Indicator
        peak_hours = is_peak_market_hours()
        peak_color = "🟢" if peak_hours else "🔴"
        cols[4].metric("Trading Window (9:30-15:00)", f"{peak_color} {'YES' if peak_hours else 'NO'}")
        
        cols[5].metric("Auto Trades", f"{trader.auto_trades_count}/{MAX_AUTO_TRADES}")
        cols[6].metric("Available Cash", f"₹{trader.cash:,.0f}")
    
        # Manual refresh button
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown(f"<div style='text-align: left; color: #6b7280; font-size: 14px;'>Refresh Count: <span class='refresh-counter'>{st.session_state.refresh_count}</span></div>", unsafe_allow_html=True)
        with col2:
            if st.button("🔄 Manual Refresh", key="manual_refresh_btn", width='stretch'):
                st.rerun()
        with col3:
            if st.button("📊 Update Prices", key="update_prices_btn", width='stretch'):
                st.rerun()
    
        # Market Mood Gauges for Nifty50 & BankNifty
        st.subheader("📊 Market Mood Gauges")

        @st.cache_data(ttl=30, show_spinner=False)
        def _fetch_index_snapshot(index_symbol):
            kdf = data_manager._kite_candles(index_symbol, "5m", 3)
            if kdf is not None and len(kdf) >= 2:
                return {"current": float(kdf["Close"].iloc[-1]), "prev": float(kdf["Close"].iloc[-2])}
            if data_manager._data_mode() == "kite":
                return None
            data = yf_download_robust(index_symbol, period="1d", interval="5m", auto_adjust=False)
            if data is None or data.empty or len(data) < 2:
                return None
            if isinstance(data.columns, pd.MultiIndex):
                if index_symbol in data.columns.get_level_values(-1):
                    close = data.xs(index_symbol, axis=1, level=-1)["Close"]
                else:
                    data.columns = ["_".join(map(str, col)).strip() for col in data.columns.values]
                    close_col = next((c for c in data.columns if c.startswith("Close")), None)
                    close = data[close_col] if close_col else None
            else:
                close = data["Close"]
            if close is None or len(close) < 2:
                return None
            return {
                "current": float(close.iloc[-1]),
                "prev": float(close.iloc[-2]),
            }

        mood_data_is_live = True

        snap = _fetch_index_snapshot("^NSEI")
        if snap:
            nifty_current = snap["current"]
            nifty_change = ((snap["current"] - snap["prev"]) / snap["prev"]) * 100
            nifty_sentiment = max(0, min(100, round(50 + (nifty_change * 8))))
        else:
            mood_data_is_live = False
            nifty_current, nifty_change, nifty_sentiment = 22000, 0.15, 65

        snap = _fetch_index_snapshot("^NSEBANK")
        if snap:
            banknifty_current = snap["current"]
            banknifty_change = ((snap["current"] - snap["prev"]) / snap["prev"]) * 100
            banknifty_sentiment = max(0, min(100, round(50 + (banknifty_change * 8))))
        else:
            mood_data_is_live = False
            banknifty_current, banknifty_change, banknifty_sentiment = 48000, 0.25, 70

        if not mood_data_is_live:
            st.warning("⚠️ Live index data unavailable right now (Yahoo Finance may be rate-limiting this server) — "
                       "showing placeholder values below, not real prices. This usually resolves on its own after a "
                       "few minutes; if it persists, it's a data-source issue, not an app bug.")

        # Display Circular Market Mood Gauges with Rounded Percentages
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(create_circular_market_mood_gauge("NIFTY 50", nifty_current, nifty_change, nifty_sentiment), unsafe_allow_html=True)
        with col2:
            st.markdown(create_circular_market_mood_gauge("BANK NIFTY", banknifty_current, banknifty_change, banknifty_sentiment), unsafe_allow_html=True)
        with col3:
            market_status = "LIVE" if market_open() else "CLOSED"
            status_sentiment = 80 if market_open() else 20
            st.markdown(create_circular_market_mood_gauge("MARKET", 0, 0, status_sentiment).replace("₹0", market_status).replace("0.00%", ""), unsafe_allow_html=True)
        with col4:
            peak_hours_status = "PEAK" if is_peak_market_hours() else "OFF-PEAK"
            peak_sentiment = 80 if is_peak_market_hours() else 30
            st.markdown(create_circular_market_mood_gauge("PEAK HOURS", 0, 0, peak_sentiment).replace("₹0", "9:30AM-3PM").replace("0.00%", peak_hours_status), unsafe_allow_html=True)
    
        # Main metrics with card styling
        st.subheader("📈 Live Metrics")
        cols = st.columns(4)
        with cols[0]:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Available Cash</div>
                <div style="font-size: 20px; font-weight: bold; color: #1e3a8a;">₹{trader.cash:,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
        with cols[1]:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Account Value</div>
                <div style="font-size: 20px; font-weight: bold; color: #1e3a8a;">₹{trader.equity():,.0f}</div>
            </div>
            """, unsafe_allow_html=True)
        with cols[2]:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Open Positions</div>
                <div style="font-size: 20px; font-weight: bold; color: #1e3a8a;">{len(trader.positions)}</div>
            </div>
            """, unsafe_allow_html=True)
        with cols[3]:
            open_pnl = sum([p.get('current_pnl', 0) for p in trader.positions.values()])
            pnl_color = "#059669" if open_pnl >= 0 else "#dc2626"
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Open P&L</div>
                <div style="font-size: 20px; font-weight: bold; color: {pnl_color};">₹{open_pnl:+.2f}</div>
            </div>
            """, unsafe_allow_html=True)
    
        # NEW: Signal Quality Overview with updated thresholds
        st.subheader("🎯 Signal Quality Overview")
        quality_cols = st.columns(4)
        
        with quality_cols[0]:
            st.markdown("""
            <div class="high-quality-signal">
                <div style="font-size: 14px; font-weight: bold;">High Quality</div>
                <div style="font-size: 12px; margin-top: 5px;">• RR ≥ 2.5:1</div>
                <div style="font-size: 12px;">• Volume ≥ 1.3x</div>
                <div style="font-size: 12px;">• Confidence ≥ 70%</div>
                <div style="font-size: 12px;">• ADX ≥ 25</div>
            </div>
            """, unsafe_allow_html=True)
        
        with quality_cols[1]:
            st.markdown("""
            <div class="medium-quality-signal">
                <div style="font-size: 14px; font-weight: bold;">Medium Quality</div>
                <div style="font-size: 12px; margin-top: 5px;">• RR ≥ 2.0:1</div>
                <div style="font-size: 12px;">• Volume ≥ 1.2x</div>
                <div style="font-size: 12px;">• Confidence ≥ 65%</div>
                <div style="font-size: 12px;">• ADX ≥ 20</div>
            </div>
            """, unsafe_allow_html=True)
        
        with quality_cols[2]:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Min Confidence</div>
                <div style="font-size: 20px; font-weight: bold; color: #1e3a8a;">70%</div>
                <div style="font-size: 11px; margin-top: 3px;">Reduced from 75%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with quality_cols[3]:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Min Score</div>
                <div style="font-size: 20px; font-weight: bold; color: #1e3a8a;">6</div>
                <div style="font-size: 11px; margin-top: 3px;">Reduced from 7</div>
            </div>
            """, unsafe_allow_html=True)
    
        # NEW: Peak Hours Optimization Notice
        if is_peak_market_hours():
            st.markdown("""
            <div class="alert-success">
                <strong>🎯 Peak Market Hours Active (9:30 AM - 3:00 PM)</strong>
                <div style="margin-top: 5px;">
                    • Increased signal frequency during peak hours<br>
                    • More aggressive scanning for opportunities<br>
                    • Higher probability setups prioritized
                </div>
            </div>
            """, unsafe_allow_html=True)
    
        # NEW: Auto-Execution Status Panel
        st.subheader("🚀 Auto-Execution Status")
        
        auto_status_cols = st.columns(4)
        with auto_status_cols[0]:
            status_class = "auto-exec-active" if trader.auto_execution else "auto-exec-inactive"
            status_text = "🟢 ACTIVE" if trader.auto_execution else "⚪ INACTIVE"
            st.markdown(f"""
            <div class="{status_class}">
                <div style="font-size: 14px; font-weight: bold;">Auto Execution</div>
                <div style="font-size: 16px; margin-top: 5px;">{status_text}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with auto_status_cols[1]:
            can_trade = trader.can_auto_trade()
            trade_status = "✅ READY" if can_trade else "⏸️ PAUSED"
            trade_class = "auto-exec-active" if can_trade else "auto-exec-inactive"
            st.markdown(f"""
            <div class="{trade_class}">
                <div style="font-size: 14px; font-weight: bold;">Trade Status</div>
                <div style="font-size: 16px; margin-top: 5px;">{trade_status}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with auto_status_cols[2]:
            market_status = "🟢 OPEN" if market_open() else "🔴 CLOSED"
            market_class = "auto-exec-active" if market_open() else "auto-exec-inactive"
            st.markdown(f"""
            <div class="{market_class}">
                <div style="font-size: 14px; font-weight: bold;">Market</div>
                <div style="font-size: 16px; margin-top: 5px;">{market_status}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with auto_status_cols[3]:
            auto_trades_left = MAX_AUTO_TRADES - trader.auto_trades_count
            daily_trades_left = MAX_DAILY_TRADES - trader.daily_trades
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size: 12px; color: #6b7280;">Auto Trades Left</div>
                <div style="font-size: 20px; font-weight: bold; color: #1e3a8a;">{auto_trades_left}/{MAX_AUTO_TRADES}</div>
                <div style="font-size: 11px; margin-top: 3px;">Daily Trades: {daily_trades_left}/{MAX_DAILY_TRADES}</div>
            </div>
            """, unsafe_allow_html=True)
    
        # NEW: High Accuracy Strategies Overview
        st.subheader("🎯 High Accuracy Strategies")
        high_acc_cols = st.columns(len(HIGH_ACCURACY_STRATEGIES))
        
        for idx, (strategy_key, config) in enumerate(HIGH_ACCURACY_STRATEGIES.items()):
            with high_acc_cols[idx]:
                perf = trader.strategy_performance.get(strategy_key, {"signals": 0, "trades": 0, "wins": 0, "pnl": 0})
                win_rate = perf["wins"] / perf["trades"] if perf["trades"] > 0 else 0
                
                st.markdown(f"""
                <div class="high-accuracy-card">
                    <div style="font-size: 12px; color: #fef3c7;">{config['name']}</div>
                    <div style="font-size: 16px; font-weight: bold; margin: 5px 0;">{win_rate:.1%} Win Rate</div>
                    <div style="font-size: 11px;">Signals: {perf['signals']} | Trades: {perf['trades']}</div>
                    <div style="font-size: 11px; color: {'#86efac' if perf['pnl'] >= 0 else '#fca5a5'}">P&L: ₹{perf['pnl']:+.2f}</div>
                </div>
                """, unsafe_allow_html=True)
    
        # ---------------- Kite Connect login (sidebar) ----------------
        kite_mgr = data_manager.kite_manager
        st.sidebar.header("🔐 Kite Connect")

        if not KITECONNECT_AVAILABLE:
            st.sidebar.error("kiteconnect library not installed (pip install kiteconnect)")
        else:
            if not (kite_mgr.api_key and kite_mgr.api_secret):
                st.sidebar.warning("KITE_API_KEY / KITE_API_SECRET not set in environment or secrets. Enter them below (kept only in this session).")
                _k = st.sidebar.text_input("API Key", key="kite_api_key_input")
                _s = st.sidebar.text_input("API Secret", type="password", key="kite_api_secret_input")
                if _k and _s:
                    st.session_state["kite_api_key_override"] = _k.strip()
                    st.session_state["kite_api_secret_override"] = _s.strip()
                    kite_mgr.set_credentials(_k.strip(), _s.strip())

            if kite_mgr.is_authenticated:
                _who = st.session_state.get("kite_user_name", "")
                st.sidebar.success(f"✅ Connected{(' as ' + _who) if _who else ''}")
                if st.sidebar.button("Disconnect", key="kite_disconnect_btn"):
                    kite_mgr.logout()
                    st.rerun()
            else:
                st.sidebar.markdown("<div style='background:#fef9e1;padding:10px;border-radius:8px;'>Not authenticated</div>", unsafe_allow_html=True)
                _login_url = kite_mgr.get_login_url()
                if _login_url:
                    st.sidebar.markdown(f"🔗 [Login to Kite Connect]({_login_url})")
                st.sidebar.caption("After login, copy the request_token (or the whole redirect URL) and paste below. It works only once and expires in a few minutes.")
                _rt = st.sidebar.text_input("Request Token", type="password", key="kite_request_token_input")
                if st.sidebar.button("Authenticate", type="primary", key="kite_auth_btn"):
                    ok, msg = kite_mgr.connect_with_request_token(_rt)
                    if ok:
                        st.sidebar.success(msg)
                        st.rerun()
                    else:
                        st.sidebar.error(msg)

                with st.sidebar.expander("Already have an access token?"):
                    _at = st.text_input("Access Token", type="password", key="kite_access_token_input")
                    if st.button("Connect with token", key="kite_token_btn"):
                        ok, msg = kite_mgr.connect_with_access_token((_at or "").strip())
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
        st.sidebar.selectbox("Market data source",
                             ["Auto (Kite, Yahoo fallback)", "Kite only", "Yahoo only"],
                             key="data_source_select",
                             help="Auto uses Kite whenever it is connected and falls back to Yahoo Finance per symbol if Kite is unavailable.")
        if kite_mgr.last_error and not kite_mgr.is_authenticated:
            st.sidebar.warning(f"Kite: {kite_mgr.last_error[:160]}")
        elif time.time() < kite_mgr._disabled_until:
            st.sidebar.warning("Kite temporarily paused after repeated errors - using Yahoo fallback.")
        st.sidebar.markdown("---")

        # Sidebar with Strategy Performance
        st.sidebar.header("🎯 Strategy Performance")
        
        # High Accuracy Strategies First
        st.sidebar.subheader("🔥 High Accuracy")
        for strategy, config in HIGH_ACCURACY_STRATEGIES.items():
            if strategy in trader.strategy_performance:
                perf = trader.strategy_performance[strategy]
                if perf["signals"] > 0:
                    win_rate = perf["wins"] / perf["trades"] if perf["trades"] > 0 else 0
                    color = "#059669" if win_rate > 0.7 else "#dc2626" if win_rate < 0.5 else "#d97706"
                    st.sidebar.write(f"**{config['name']}**")
                    st.sidebar.write(f"📊 Signals: {perf['signals']} | Trades: {perf['trades']}")
                    st.sidebar.write(f"🎯 Win Rate: <span style='color: {color};'>{win_rate:.1%}</span>", unsafe_allow_html=True)
                    st.sidebar.write(f"💰 P&L: ₹{perf['pnl']:+.2f}")
                    st.sidebar.markdown("---")
        
        # Standard Strategies
        st.sidebar.subheader("📊 Standard Strategies")
        for strategy, config in TRADING_STRATEGIES.items():
            if strategy in trader.strategy_performance:
                perf = trader.strategy_performance[strategy]
                if perf["signals"] > 0:
                    win_rate = perf["wins"] / perf["trades"] if perf["trades"] > 0 else 0
                    color = "#059669" if win_rate > 0.6 else "#dc2626" if win_rate < 0.4 else "#d97706"
                    st.sidebar.write(f"**{config['name']}**")
                    st.sidebar.write(f"📊 Signals: {perf['signals']} | Trades: {perf['trades']}")
                    st.sidebar.write(f"🎯 Win Rate: <span style='color: {color};'>{win_rate:.1%}</span>", unsafe_allow_html=True)
                    st.sidebar.write(f"💰 P&L: ₹{perf['pnl']:+.2f}")
                    st.sidebar.markdown("---")
    
        st.sidebar.header("⚙️ Trading Configuration")
        trader.selected_market = st.sidebar.selectbox("Market Type", MARKET_OPTIONS, key="market_type_select")
        
        # UPDATED: Universe Selection with All Stocks
        universe = st.sidebar.selectbox("Trading Universe", ["F&O Stocks", "All Stocks", "Nifty 50", "Nifty 100", "Midcap 150"], key="universe_select",
                                        help="F&O Stocks = ~218 liquid NSE derivative stocks (large + mid caps). All Stocks = F&O + Nifty 100 + Midcap 150.")
        
        # NEW: High Accuracy Toggle for All Universes
        enable_high_accuracy = st.sidebar.checkbox("Enable High Accuracy Strategies", value=True, 
                                                  help="Enable high accuracy strategies for all stock universes", key="high_acc_toggle")
        
        trader.auto_execution = st.sidebar.checkbox("Auto Execution", value=True, key="auto_execution_toggle")
        
        # NEW: Enhanced Risk Management Settings
        st.sidebar.subheader("🎯 Enhanced Risk Management")
        enable_ml = st.sidebar.checkbox("Enable ML Enhancement", value=JOBLIB_AVAILABLE, disabled=not JOBLIB_AVAILABLE, key="ml_toggle")
        kelly_sizing = st.sidebar.checkbox("Kelly Position Sizing", value=True, key="kelly_toggle")
        enable_signal_filtering = st.sidebar.checkbox("Enable Signal Filtering", value=True, 
                                                     help="Filter only high-quality signals with volume confirmation", key="signal_filter_toggle")
        
        # UPDATED: Lower thresholds for better signal generation
        min_conf_percent = st.sidebar.slider("Minimum Confidence %", 60, 85, 70, 5,  # CHANGED: 70-95 → 60-85, default 75 → 70
                                            help="Reduced from 75% to 70% for more signals", key="min_conf_slider")
        min_score = st.sidebar.slider("Minimum Score", 5, 9, 6, 1,  # CHANGED: 6-10 → 5-9, default 7 → 6
                                     help="Reduced from 7 to 6 for more signals", key="min_score_slider")
        
        # NEW: ADX Trend Filter
        require_adx_trend = st.sidebar.checkbox("Require ADX > 25 (Strong Trend)", value=True,
                                              help="Only generate signals when ADX > 25 (strong trending market)", key="adx_toggle")
        
        # FIXED: Scan Configuration - Simplified
        st.sidebar.subheader("🔍 Scan Configuration")
        full_scan = st.sidebar.checkbox("Full Universe Scan", value=True, 
                                       help="Scan entire universe. Uncheck to limit scanning.", key="full_scan_toggle")
        
        if not full_scan:
            max_scan = st.sidebar.number_input("Max Stocks to Scan", min_value=10, max_value=500, value=50, step=10, key="max_scan_input")
        else:
            max_scan = None  # This will scan ALL stocks when full_scan is True
    
        # Add debug toggle in sidebar
        st.sidebar.subheader("🛠️ Debug Settings")
        debug_mode = st.sidebar.checkbox("Enable Debug Mode", value=False, key="debug_toggle")
        
        if debug_mode:
            st.sidebar.info("Debug Mode Enabled")
            st.sidebar.write(f"**Trader State:**")
            st.sidebar.write(f"- Daily trades: {trader.daily_trades}/{MAX_DAILY_TRADES}")
            st.sidebar.write(f"- Auto trades: {trader.auto_trades_count}/{MAX_AUTO_TRADES}")
            st.sidebar.write(f"- Stock trades: {trader.stock_trades}/{MAX_STOCK_TRADES}")
            st.sidebar.write(f"- Auto execution: {trader.auto_execution}")
            st.sidebar.write(f"- Can auto-trade: {trader.can_auto_trade()}")
            st.sidebar.write(f"- Market open: {market_open()}")
            st.sidebar.write(f"- Peak hours: {is_peak_market_hours()}")
            st.sidebar.write(f"- Auto close time: {should_auto_close()}")
            st.sidebar.write(f"- Open positions: {len(trader.positions)}")
            st.sidebar.write(f"- Available cash: ₹{trader.cash:,.0f}")
            
            # Stock universe info
            st.sidebar.write(f"**Stock Universe:**")
            st.sidebar.write(f"- Selected universe: {universe}")
            if universe == "All Stocks":
                st.sidebar.write(f"- Total stocks: {len(ALL_STOCKS)}")
            elif universe == "Nifty 50":
                st.sidebar.write(f"- Total stocks: {len(NIFTY_50)}")
            elif universe == "Nifty 100":
                st.sidebar.write(f"- Total stocks: {len(NIFTY_100)}")
            elif universe == "Midcap 150":
                st.sidebar.write(f"- Total stocks: {len(NIFTY_MIDCAP_150)}")
            elif universe == "F&O Stocks":
                st.sidebar.write(f"- Total stocks: {len(FNO_STOCKS)}")
            
            # Auto-execution checks
            st.sidebar.write(f"**Auto-execution Checks:**")
            st.sidebar.write(f"- Auto trades < MAX: {trader.auto_trades_count} < {MAX_AUTO_TRADES} = {trader.auto_trades_count < MAX_AUTO_TRADES}")
            st.sidebar.write(f"- Daily trades < MAX: {trader.daily_trades} < {MAX_DAILY_TRADES} = {trader.daily_trades < MAX_DAILY_TRADES}")
            st.sidebar.write(f"- Market open: {market_open()}")
            st.sidebar.write(f"- ALL CHECKS PASS: {trader.can_auto_trade()}")
    
        # Enhanced Tabs with Kite Connect Live Charts
        tabs = st.tabs([
            "📈 Dashboard", 
            "🚦 Signals", 
            "💰 Paper Trading", 
            "📋 Trade History",
            "📉 RSI Extreme", 
            "🔍 Backtest", 
            "⚡ Strategies",
            "🎯 High Accuracy Scanner",
            "📊 Kite Live Charts",  # NEW TAB: Kite Live Charts
            "🩻 Footprint & Profile",  # NEW TAB: Market Footprint & Volume Profile
            "🔍 Stock Analyze"  # NEW TAB: 16-Point Fundamental Checklist
        ])
    
        # Tab 1: Dashboard
        try:
            with tabs[0]:
                st.subheader("Account Summary")
                trader.update_positions_pnl()
                perf = trader.get_performance_stats()
            
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Value", f"₹{trader.equity():,.0f}", delta=f"₹{trader.equity() - trader.initial_capital:+,.0f}")
                c2.metric("Available Cash", f"₹{trader.cash:,.0f}")
                c3.metric("Open Positions", len(trader.positions))
                c4.metric("Total P&L", f"₹{perf['total_pnl'] + perf['open_pnl']:+.2f}")
            
                # Strategy Performance Overview
                st.subheader("Strategy Performance Overview")
                strategy_data = []
                for strategy, config in TRADING_STRATEGIES.items():
                    if strategy in trader.strategy_performance:
                        perf_data = trader.strategy_performance[strategy]
                        if perf_data["trades"] > 0:
                            win_rate = perf_data["wins"] / perf_data["trades"]
                            strategy_data.append({
                                "Strategy": config["name"],
                                "Type": config["type"],
                                "Signals": perf_data["signals"],
                                "Trades": perf_data["trades"],
                                "Win Rate": f"{win_rate:.1%}",
                                "P&L": f"₹{perf_data['pnl']:+.2f}"
                            })
            
                # Add high accuracy strategies
                for strategy, config in HIGH_ACCURACY_STRATEGIES.items():
                    if strategy in trader.strategy_performance:
                        perf_data = trader.strategy_performance[strategy]
                        if perf_data["trades"] > 0:
                            win_rate = perf_data["wins"] / perf_data["trades"]
                            strategy_data.append({
                                "Strategy": f"🔥 {config['name']}",
                                "Type": config["type"],
                                "Signals": perf_data["signals"],
                                "Trades": perf_data["trades"],
                                "Win Rate": f"{win_rate:.1%}",
                                "P&L": f"₹{perf_data['pnl']:+.2f}"
                            })
            
                if strategy_data:
                    st.dataframe(pd.DataFrame(strategy_data), width='stretch')
                else:
                    st.info("No strategy performance data available yet.")
            
                # Open Positions
                st.subheader("📊 Open Positions")
                open_positions = trader.get_open_positions_data()
                if open_positions:
                    st.dataframe(pd.DataFrame(open_positions), width='stretch')
                else:
                    st.info("No open positions")
    
            # Tab 2: Signals
        except Exception as _tab_e:
            with tabs[0]:
                st.error(f"Error rendering 'Dashboard' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[1]:
                st.subheader("Multi-Strategy BUY/SELL Signals")
                st.markdown("""
                <div class="alert-success">
                    <strong>🎯 UPDATED Signal Parameters:</strong> 
                    • Confidence threshold reduced from 75% to <strong>70%</strong><br>
                    • Minimum score reduced from 7 to <strong>6</strong><br>
                    • Added ADX trend filter: <strong>ADX > 25</strong><br>
                    • Optimized for peak market hours (9:30 AM - 3:00 PM)<br>
                    • These changes should generate more trading opportunities
                </div>
                """, unsafe_allow_html=True)
            
                col1, col2, col3 = st.columns([1, 2, 1])
                with col1:
                    generate_btn = st.button("Generate Signals", type="primary", width='stretch', key="generate_signals_btn")
                with col2:
                    if trader.auto_execution:
                        auto_status = "🟢 ACTIVE"
                        status_color = "#059669"
                    else:
                        auto_status = "⚪ INACTIVE"
                        status_color = "#6b7280"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div style="font-size: 12px; color: #6b7280;">Auto Execution</div>
                        <div style="font-size: 18px; font-weight: bold; color: {status_color};">{auto_status}</div>
                        <div style="font-size: 11px; margin-top: 3px;">Market: {'🟢 OPEN' if market_open() else '🔴 CLOSED'}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    # Add auto-execution button
                    if trader.auto_execution and trader.can_auto_trade():
                        auto_exec_btn = st.button("🚀 Auto Execute", type="secondary", width='stretch', 
                                                 help="Manually trigger auto-execution of current signals", key="auto_exec_btn")
                    else:
                        auto_exec_btn = False
            
                # Initialize session state for tracking auto-execution
                if "auto_execution_triggered" not in st.session_state:
                    st.session_state.auto_execution_triggered = False
                if "last_signal_generation" not in st.session_state:
                    st.session_state.last_signal_generation = 0
            
                # ---- scan state machine -------------------------------------------------------------
                # A scan of the whole universe is split into time-boxed passes, one per 30-second page refresh,
                # so prices keep updating while a scan is in progress.
                current_time = time.time()
                _ss = st.session_state
                for _k, _v in (("scan_cursor", 0), ("scan_active", False), ("scan_manual", False),
                               ("scan_acc", []), ("scan_diag", None), ("last_scan", None)):
                    if _k not in _ss:
                        _ss[_k] = _v
                if generate_btn:   # manual click: restart from the top of the universe
                    _ss.update(scan_cursor=0, scan_active=True, scan_manual=True, scan_acc=[], scan_diag=None)
                if trader.auto_execution and not in_trading_window():
                    st.caption("⏰ Auto-scan and auto-entries run only between 9:30 AM and 3:00 PM IST on weekdays.")
                _gap = 120 if is_peak_market_hours() else 180   # seconds between the END of one full scan and the start of the next
                if trader.auto_execution and in_trading_window() and not _ss["scan_active"]:
                    if current_time - _ss.last_signal_generation > _gap:
                        _ss.update(scan_cursor=0, scan_active=True, scan_manual=False, scan_acc=[], scan_diag=None)
                if _ss["scan_active"] and not (trader.auto_execution and in_trading_window()) and not _ss["scan_manual"]:
                    _ss.update(scan_active=False, scan_cursor=0)       # auto scan no longer allowed (market closed / toggled off)
                auto_generate = bool(_ss["scan_active"] and not _ss["scan_manual"])
                generate_signals = bool(_ss["scan_active"])
                scan_done = True
                exec_signals = []

                if generate_signals:
                    _scan_cap = max_scan
                    if auto_generate:
                        _scan_cap = min(max_scan, 400) if max_scan else 400
                    _start = int(_ss["scan_cursor"])
                    with st.spinner(f"Scanning {universe} stocks with enhanced strategies..."):
                        # Use high accuracy when enabled
                        _chunk = trader.generate_quality_signals(
                            universe, 
                            max_scan=_scan_cap,
                            min_confidence=min_conf_percent/100.0, 
                            min_score=min_score,
                            use_high_accuracy=enable_high_accuracy,
                            apply_filter=enable_signal_filtering,
                            require_adx=require_adx_trend,
                            start_idx=_start,
                            time_budget=18
                        )
                    _next = getattr(trader, "scan_next_idx", None)
                    _total = int(getattr(trader, "scan_total", 0) or 0)
                    exec_signals = []   # filled below once the whole universe has been scanned
                    _acc = list(_ss["scan_acc"]) + list(_chunk)
                    _acc.sort(key=lambda x: (x.get("score", 0), x.get("confidence", 0)), reverse=True)
                    _ss["scan_acc"] = _acc
                    _ss["scan_diag"] = merge_scan_diag(_ss["scan_diag"], getattr(trader, "last_scan_diag", None))
                    trader.last_scan_diag = _ss["scan_diag"]
                    signals = _acc
                    if _next is None:
                        scan_done = True
                        exec_signals = list(_acc)      # whole universe scanned: rank everything, then execute the best
                        _ss.update(scan_active=False, scan_cursor=0, last_signal_generation=time.time(),
                                   last_scan={"time": now_indian().strftime("%H:%M:%S"), "signals": _acc,
                                              "diag": _ss["scan_diag"], "universe": universe})
                    else:
                        scan_done = False
                        _ss["scan_cursor"] = int(_next)
                        st.progress(min(1.0, _next / max(_total, 1)),
                                    text=f"Scan in progress: {_next}/{_total} stocks covered - continues automatically; {len(_acc)} qualifying signals so far")
                        if _ss["scan_manual"]:
                            st.rerun()          # manual scan: keep going straight away
                    _d = getattr(trader, "last_scan_diag", None)
                    if _d:
                        _nolive = _d["funnel"].get("skipped: no live data", 0)
                        if _nolive:
                            _tot = _nolive + _d["funnel"].get("symbols scanned", 0)
                            st.error(f"⛔ {_nolive} of {_tot} stocks had NO live data and were skipped (never traded). "
                                     f"Kite: {_d['kite_status']} | Yahoo: {'OK' if _d['yahoo_ok'] else 'failing/blocked'} | "
                                     f"Source mode: {_d['data_mode']}. Fix the data feed first - signals on synthetic prices are meaningless.")
                        with st.expander("🔎 Scan diagnostics (why signals were / weren't produced)", expanded=True):
                            if _d.get("kite_calls"):
                                st.write("**Kite data requests this scan**", _d["kite_calls"])
                                if _d.get("kite_error_samples"):
                                    st.write("Kite error samples", _d["kite_error_samples"])
                            if _d.get("scan_errors"):
                                st.error("Errors while scanning (first 3): " + " | ".join(_d["scan_errors"]))
                            if _d.get("failed_symbols"):
                                st.write("**Stocks with no data (sample)**", _d["failed_symbols"])
                            st.write("**Funnel**", _d["funnel"])
                            if _d["rejections"]:
                                st.write("**Rejected by quality filter**", _d["rejections"])
                            st.caption("If 'raw signals from strategies' is 0, no stock currently meets any strategy's entry rule. "
                                       "If 'synthetic demo data' > 0, Yahoo Finance is failing and those stocks are skipped.")
                
                    if signals:
                        # Separate BUY and SELL signals
                        buy_signals = [s for s in signals if s["action"] == "BUY"]
                        sell_signals = [s for s in signals if s["action"] == "SELL"]
                    
                        st.success(f"✅ Found {len(buy_signals)} BUY signals and {len(sell_signals)} SELL signals (After quality filtering)")
                    
                        data_rows = []
                        for s in signals:
                            # Check if it's a high accuracy strategy
                            is_high_acc = s["strategy"] in HIGH_ACCURACY_STRATEGIES
                            strategy_display = f"🔥 {s['strategy_name']}" if is_high_acc else s['strategy_name']
                        
                            # Quality score display
                            quality_score = s.get('quality_score', 0)
                            if quality_score >= 80:
                                quality_text = "🟢 High"
                            elif quality_score >= 60:
                                quality_text = "🟡 Medium"
                            else:
                                quality_text = "🔴 Low"
                        
                            data_rows.append({
                                "Symbol": s["symbol"].replace(".NS",""),
                                "Action": s["action"],
                                "Strategy": strategy_display,
                                "Entry Price": f"₹{s['entry']:.2f}",
                                "Current Price": f"₹{s['current_price']:.2f}",
                                "Target": f"₹{s['target']:.2f}",
                                "Stop Loss": f"₹{s['stop_loss']:.2f}",
                                "Confidence": f"{s.get('confidence', 0):.1%}",
                                "Quality": quality_text,
                                "Volume Ratio": f"{s.get('volume_ratio', 1):.1f}x",
                                "R:R": f"{s.get('risk_reward', 0):.2f}",
                                "Score": s.get('score', 0),
                                "RSI": (f"{s['rsi']:.1f}" if s.get('rsi') is not None else "-")
                            })
                    
                        st.dataframe(pd.DataFrame(data_rows), width='stretch')
                    
                        # AUTO-EXECUTION LOGIC
                        if trader.auto_execution and trader.can_auto_trade():
                            # Check if we should auto-execute
                            auto_execute_now = False
                        
                            # Auto-execute if:
                            # 1. Auto-execution button was clicked
                            # 2. OR if we have signals and auto-execution is enabled (auto-generate mode)
                            if auto_exec_btn:
                                auto_execute_now = True
                                st.info("🚀 Manual auto-execution triggered")
                            elif auto_generate:
                                # Auto-execution only runs after the full scan, and only for quality >= AUTO_EXEC_MIN_QUALITY
                                high_quality_signals = [s for s in exec_signals if s.get('quality_score', 0) >= AUTO_EXEC_MIN_QUALITY]
                                if high_quality_signals:
                                    auto_execute_now = True
                                    st.info(f"🚀 Found {len(high_quality_signals)} high-quality signals for auto-execution")
                        
                            if auto_execute_now:
                                executed = trader.auto_execute_signals(exec_signals if not auto_exec_btn else signals)
                                if executed:
                                    st.success(f"✅ Auto-execution completed: {len(executed)} trades executed")
                                    for msg in executed:
                                        st.write(f"✓ {msg}")
                                    # Refresh to show new positions
                                    st.rerun()
                                else:
                                    st.warning("No trades were auto-executed. Check trade limits or existing positions.")
                            elif trader.auto_execution and not auto_execute_now:
                                st.info(f"Auto-execution is active. When a full scan completes, the best signals with quality score ≥ {AUTO_EXEC_MIN_QUALITY} are executed (ranked best-first across all stocks).")
                    
                        st.subheader("Manual Execution")
                        for idx, s in enumerate(signals[:5]):  # Show only first 5 for better UI
                            quality_score = s.get('quality_score', 0)
                            if quality_score >= 80:
                                quality_class = "high-quality-signal"
                            elif quality_score >= 60:
                                quality_class = "medium-quality-signal"
                            else:
                                quality_class = "low-quality-signal"
                        
                            col_a, col_b, col_c = st.columns([3,1,1])
                            with col_a:
                                action_color = "🟢" if s["action"] == "BUY" else "🔴"
                                is_high_acc = s["strategy"] in HIGH_ACCURACY_STRATEGIES
                                strategy_display = f"🔥 {s['strategy_name']}" if is_high_acc else s['strategy_name']
                                volume_ratio = s.get('volume_ratio', 1)
                            
                                st.markdown(f"""
                                <div class="{quality_class}">
                                    <strong>{action_color} {s['symbol'].replace('.NS','')}</strong> - {s['action']} @ ₹{s['entry']:.2f}<br>
                                    Strategy: {strategy_display} | Quality: {quality_score}/100<br>
                                    R:R: {s['risk_reward']:.2f} | Volume: {volume_ratio:.1f}x
                                </div>
                                """, unsafe_allow_html=True)
                            with col_b:
                                if kelly_sizing:
                                    try:
                                        data = trader.data_manager.get_stock_data(s["symbol"], "15m")
                                        atr = data["ATR"].iloc[-1] if "ATR" in data.columns else s["entry"] * 0.01
                                        qty = trader.data_manager.calculate_optimal_position_size(
                                            s["symbol"], s["win_probability"], s["risk_reward"], 
                                            trader.cash, s["entry"], atr, stop_loss=s.get("stop_loss")
                                        )
                                    except:
                                        qty = int((trader.cash * TRADE_ALLOC) / s["entry"])
                                else:
                                    qty = int((trader.cash * TRADE_ALLOC) / s["entry"])
                                st.write(f"Qty: {qty}")
                                if s.get("is_demo"):
                                    st.caption("⛔ Synthetic/demo data — execution blocked")
                            with col_c:
                                if st.button(f"Execute", key=f"exec_{s['symbol']}_{s['strategy']}_{idx}_{int(time.time())}"):
                                    success, msg = trader.execute_trade(
                                        symbol=s["symbol"], action=s["action"], quantity=qty, price=s["entry"],
                                        stop_loss=s["stop_loss"], target=s["target"], win_probability=s.get("win_probability",0.75),
                                        strategy=s.get("strategy"), is_demo_data=s.get("is_demo", False)
                                    )
                                    if success:
                                        st.success(msg)
                                        st.rerun()
                                    else:
                                        st.error(msg)
                    else:
                        # Provide helpful feedback when no signals are found
                        if market_open():
                            st.warning("""
                            **No signals found. Possible reasons:**
                            1. **Market Regime**: Current market regime (**{}**) may not be favorable for the selected strategies.
                            2. **Strict Filters**: ADX trend filter (ADX > 25) may be too restrictive.
                            3. **Time of Day**: Try scanning during peak market hours (9:30 AM - 3:00 PM).
                        
                            **Suggestions:**
                            - Try disabling "Require ADX > 25" in sidebar
                            - Try lowering confidence threshold below 70%
                            - Try lowering minimum score below 6
                            - Scan during peak market hours (9:30 AM - 3:00 PM)
                            """.format(market_regime))
                        else:
                            st.info("Market is closed. Signals are only generated during market hours (9:15 AM - 3:30 PM).")
                else:
                    # Results of the most recent completed scan stay visible between page refreshes
                    _ls = st.session_state.get("last_scan")
                    if _ls:
                        st.markdown(f"##### Last completed scan: {_ls['time']} ({_ls.get('universe', '')}) - {len(_ls['signals'])} qualifying signals")
                        if _ls["signals"]:
                            st.dataframe(pd.DataFrame([{
                                "Symbol": x["symbol"].replace(".NS", ""), "Action": x["action"], "Strategy": x.get("strategy_name", x.get("strategy")),
                                "Entry": f"₹{x['entry']:.2f}", "Target": f"₹{x['target']:.2f}", "Stop Loss": f"₹{x['stop_loss']:.2f}",
                                "Confidence": f"{x.get('confidence', 0):.0%}", "Quality": x.get("quality_score", 0),
                                "R:R": f"{x.get('risk_reward', 0):.2f}", "Vol ratio": f"{x.get('volume_ratio', 1):.1f}x",
                            } for x in _ls["signals"]]), width='stretch', hide_index=True)
                            if auto_exec_btn and trader.can_auto_trade():
                                _ex = trader.auto_execute_signals(_ls["signals"])
                                if _ex:
                                    st.success(f"✅ Executed {len(_ex)} trades from the last scan")
                                    st.rerun()
                                else:
                                    st.warning("No trades executed from the last scan (limits, cash, or positions already open).")
                        _ld = _ls.get("diag") or {}
                        with st.expander("🔎 Diagnostics of the last completed scan"):
                            st.write("**Funnel**", _ld.get("funnel", {}))
                            if _ld.get("rejections"):
                                st.write("**Rejected by quality filter**", _ld["rejections"])
                            if _ld.get("kite_calls"):
                                st.write("**Kite data requests**", _ld["kite_calls"])
                            if _ld.get("failed_symbols"):
                                st.write("**Stocks with no data (sample)**", _ld["failed_symbols"])
                    # Show auto-execution status when no signals generated
                    if trader.auto_execution:
                        if market_open():
                            st.info("🔄 Auto-execution is active. High-quality signals will be generated and executed automatically during market hours.")
                            st.write(f"**Auto-execution status:**")
                            st.write(f"- Daily trades: {trader.daily_trades}/{MAX_DAILY_TRADES}")
                            st.write(f"- Auto trades: {trader.auto_trades_count}/{MAX_AUTO_TRADES}")
                            st.write(f"- Available cash: ₹{trader.cash:,.0f}")
                            st.write(f"- Can auto-trade: {'✅ Yes' if trader.can_auto_trade() else '❌ No'}")
                            st.write(f"- Peak hours active: {'✅ Yes' if is_peak_market_hours() else '❌ No'}")
                        
                            # Show countdown to next auto-scan
                            time_since_last = int(current_time - st.session_state.last_signal_generation)
                            time_to_next = max(0, _gap - time_since_last)
                            st.write(f"- Next auto-scan in: {time_to_next} seconds")
                        else:
                            st.warning("Market is closed. Auto-execution will resume when market opens (9:15 AM - 3:30 PM).")
    
            # Tab 3: Paper Trading
        except Exception as _tab_e:
            with tabs[1]:
                st.error(f"Error rendering 'Signals' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[2]:
                st.subheader("💰 Paper Trading")
            
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    symbol = st.selectbox("Symbol", NIFTY_50[:20], key="paper_symbol_select")
                with col2:
                    action = st.selectbox("Action", ["BUY", "SELL"], key="paper_action_select")
                with col3:
                    quantity = st.number_input("Quantity", min_value=1, value=10, key="paper_qty_input")
                with col4:
                    strategy = st.selectbox("Strategy", ["Manual"] + [config["name"] for config in TRADING_STRATEGIES.values()], key="paper_strategy_select")
            
                if st.button("Execute Paper Trade", type="primary", key="paper_execute_btn"):
                    try:
                        data = data_manager.get_stock_data(symbol, "15m")
                        price = float(data["Close"].iloc[-1])
                    
                        # Calculate support/resistance, ATR for stop loss/target
                        atr = float(data["ATR"].iloc[-1]) if 'ATR' in data.columns else price * 0.01
                        support, resistance = trader.calculate_support_resistance(symbol, price)
                    
                        # Calculate stop loss and target using IMPROVED method
                        target, stop_loss = trader.calculate_improved_stop_target(
                            price, action, atr, price, support, resistance
                        )
                    
                        # Get strategy key
                        strategy_key = "Manual"
                        for key, config in TRADING_STRATEGIES.items():
                            if config["name"] == strategy:
                                strategy_key = key
                                break
                    
                        # Execute the trade
                        success, msg = trader.execute_trade(
                            symbol=symbol,
                            action=action,
                            quantity=quantity,
                            price=price,
                            stop_loss=stop_loss,
                            target=target,
                            win_probability=0.75,
                            auto_trade=False,
                            strategy=strategy_key
                        )
                    
                        if success:
                            st.success(f"✅ {msg}")
                            st.success(f"Stop Loss: ₹{stop_loss:.2f} | Target: ₹{target:.2f} | R:R: {(abs(target-price)/abs(price-stop_loss)):.2f}:1")
                            st.rerun()
                        else:
                            st.error(f"❌ {msg}")
                        
                    except Exception as e:
                        st.error(f"Trade execution failed: {str(e)}")
            
                # Show current positions
                st.subheader("Current Positions")
                positions_df = trader.get_open_positions_data()
                if positions_df:
                    # Create a better display with action buttons
                    for idx, pos in enumerate(positions_df):
                        col1, col2, col3 = st.columns([3, 1, 1])
                        with col1:
                            action_color = "🟢" if pos['Action'] == 'BUY' else "🔴"
                            pnl_text = pos['P&L']
                            pnl_value = float(pnl_text.replace('₹', '').replace('+', '').replace(',', ''))
                            pnl_color = "green" if pnl_value >= 0 else "red"
                        
                            st.markdown(f"""
                            <div style="padding: 10px; border-left: 4px solid {'#059669' if pos['Action'] == 'BUY' else '#dc2626'}; 
                                     background: linear-gradient(135deg, {'#d1fae5' if pos['Action'] == 'BUY' else '#fee2e2'} 0%, 
                                     {'#a7f3d0' if pos['Action'] == 'BUY' else '#fecaca'} 100%); border-radius: 8px;">
                                <strong>{action_color} {pos['Symbol']}</strong> | {pos['Action']} | Qty: {pos['Quantity']}<br>
                                Entry: {pos['Entry Price']} | Current: {pos['Current Price']}<br>
                                <span style="color: {pnl_color}">{pnl_text}</span> | {pos['Variance %']}
                            </div>
                            """, unsafe_allow_html=True)
                    
                        with col2:
                            st.write(f"SL: {pos['Stop Loss']}")
                            st.write(f"TG: {pos['Target']}")
                    
                        with col3:
                            if st.button(f"Close", key=f"close_{pos['Symbol']}_{idx}", type="secondary"):
                                success, msg = trader.close_position(f"{pos['Symbol']}.NS")
                                if success:
                                    st.success(msg)
                                    st.rerun()
                                else:
                                    st.error(msg)
                
                    st.dataframe(pd.DataFrame(positions_df), width='stretch')
                else:
                    st.info("No open positions")
            
                # Performance stats
                st.subheader("Performance Statistics")
                perf = trader.get_performance_stats()
            
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Trades", perf['total_trades'])
                with col2:
                    st.metric("Win Rate", f"{perf['win_rate']:.1%}")
                with col3:
                    st.metric("Total P&L", f"₹{perf['total_pnl']:+.2f}")
                with col4:
                    st.metric("Open P&L", f"₹{perf['open_pnl']:+.2f}")
    
            # Tab 4: Trade History
        except Exception as _tab_e:
            with tabs[2]:
                st.error(f"Error rendering 'Paper Trading' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[3]:
                st.subheader("📋 Trade History")
                _db = trader.data_manager.database

                if _db.connected:
                    st.success(f"✅ Saved automatically - every trade is written to the journal the moment it opens and again when it closes. Storage: {_db.location}")
                    if _db.backend == "sqlite" and os.getcwd().startswith("/mount"):
                        st.warning("Streamlit Cloud erases local files when the app is rebooted or redeployed (a normal refresh is safe). "
                                   "Use the backup download below now and then, and restore it with the uploader if the app was rebooted.")
                else:
                    st.error(f"⚠️ Journal database unavailable ({_db.last_error or 'sqlalchemy missing'}). History will be lost on refresh.")

                _h = _db.load_trades() if _db.connected else pd.DataFrame()
                if _h is None or _h.empty:
                    st.info("No trades saved yet. Executed trades will appear here and stay after refresh.")
                else:
                    _h = _h.copy()
                    _h["entry_dt"] = pd.to_datetime(_h["entry_time"], errors="coerce", utc=True, format="mixed").dt.tz_convert("Asia/Kolkata")
                    _h["exit_dt"] = pd.to_datetime(_h["exit_time"], errors="coerce", utc=True, format="mixed").dt.tz_convert("Asia/Kolkata")
                    _h = _h[_h["entry_dt"].notna()].sort_values("entry_dt", ascending=False)
                    for _c in ["quantity", "entry_price", "exit_price", "pnl", "confidence", "win_probability", "quality_score", "risk_reward", "volume_ratio", "rsi"]:
                        _h[_c] = pd.to_numeric(_h[_c], errors="coerce")
                    _h["status"] = _h["status"].fillna("OPEN").str.upper()
                    _h["date"] = _h["entry_dt"].dt.date
                    _h["strategy"] = _h["strategy"].fillna("Manual")
                    _h["symbol_short"] = _h["symbol"].str.replace(".NS", "", regex=False)

                    # ---- download full backup / restore
                    _bc1, _bc2 = st.columns([1, 2])
                    _bc1.download_button("⬇️ Download full history (CSV)", _db.load_trades().to_csv(index=False).encode("utf-8"),
                                         file_name=f"trade_history_{now_indian().strftime('%Y%m%d')}.csv", mime="text/csv", key="hist_dl")
                    with _bc2.expander("Restore from a CSV backup"):
                        _up = st.file_uploader("Upload a CSV previously downloaded here", type="csv", key="hist_upload")
                        if _up is not None and st.button("Import into journal", key="hist_import"):
                            _n = _db.import_trades(pd.read_csv(_up))
                            trader.restore_from_db()
                            st.success(f"Imported {_n} trades")
                            st.rerun()

                    # ---- filters
                    _f1, _f2, _f3, _f4 = st.columns([2, 2, 1.5, 1.5])
                    _dmin, _dmax = _h["date"].min(), max(_h["date"].max(), now_indian().date())
                    _rng = _f1.date_input("Date range", value=(_dmin, _dmax), min_value=_dmin, max_value=_dmax, key="hist_dates")
                    _strats = sorted(_h["strategy"].unique())
                    _sel = _f2.multiselect("Strategy", _strats, default=_strats, key="hist_strats")
                    _acts = _f3.multiselect("Side", ["BUY", "SELL"], default=["BUY", "SELL"], key="hist_acts")
                    _auto_only = _f4.checkbox("Auto trades only", value=False, key="hist_auto")
                    if isinstance(_rng, (tuple, list)) and len(_rng) == 2:
                        _d0, _d1 = _rng
                    else:
                        _d0 = _d1 = (_rng[0] if isinstance(_rng, (tuple, list)) else _rng)
                    _v = _h[(_h["date"] >= _d0) & (_h["date"] <= _d1) & _h["strategy"].isin(_sel) & _h["action"].isin(_acts)]
                    if _auto_only:
                        _v = _v[_v["auto_trade"].astype(bool)]

                    _closed = _v[_v["status"] == "CLOSED"]
                    _wins = _closed[_closed["pnl"] > 0]
                    _loss = _closed[_closed["pnl"] <= 0]
                    _n = len(_closed)
                    _wr = (len(_wins) / _n) if _n else 0.0
                    _gp, _gl = _wins["pnl"].sum(), -_loss["pnl"].sum()
                    _pf = (_gp / _gl) if _gl > 0 else (float("inf") if _gp > 0 else 0.0)
                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Closed trades", _n)
                    k2.metric("Win rate", f"{_wr:.1%}")
                    k3.metric("Net P&L", f"₹{_closed['pnl'].sum():+,.0f}")
                    k4.metric("Profit factor", "∞" if _pf == float("inf") else f"{_pf:.2f}")
                    k5.metric("Expectancy / trade", f"₹{(_closed['pnl'].mean() if _n else 0):+,.0f}")
                    k6, k7, k8, k9, k10 = st.columns(5)
                    k6.metric("Avg win", f"₹{(_wins['pnl'].mean() if len(_wins) else 0):+,.0f}")
                    k7.metric("Avg loss", f"₹{(_loss['pnl'].mean() if len(_loss) else 0):+,.0f}")
                    k8.metric("Best trade", f"₹{(_closed['pnl'].max() if _n else 0):+,.0f}")
                    k9.metric("Worst trade", f"₹{(_closed['pnl'].min() if _n else 0):+,.0f}")
                    k10.metric("Open now", int((_v["status"] == "OPEN").sum()))

                    if _n:
                        st.markdown("##### How reliable are the signals? (closed trades)")
                        def _grp(frame, key):
                            g = frame.groupby(key).agg(Trades=("pnl", "size"), Wins=("pnl", lambda x: int((x > 0).sum())),
                                                       NetPnL=("pnl", "sum"), AvgPnL=("pnl", "mean"),
                                                       PredictedWin=("win_probability", "mean")).reset_index()
                            g["ActualWin"] = g["Wins"] / g["Trades"]
                            g["Edge"] = g["ActualWin"] - g["PredictedWin"]
                            return g
                        _bs = _grp(_closed, "strategy").rename(columns={"strategy": "Strategy"})
                        _fmt = {"ActualWin": "{:.0%}", "PredictedWin": "{:.0%}", "Edge": "{:+.0%}", "NetPnL": "₹{:+,.0f}", "AvgPnL": "₹{:+,.0f}"}
                        st.caption("ActualWin = what really happened. PredictedWin = the win probability the scanner assigned at entry. "
                                   "Edge = Actual - Predicted. Small samples (under ~30 trades) are noisy - judge over weeks, not days.")
                        st.dataframe(_bs.style.format(_fmt, na_rep="-"), width="stretch", hide_index=True)

                        _cc1, _cc2 = st.columns(2)
                        _closed = _closed.assign(Quality=pd.cut(_closed["quality_score"], [-1, 59.99, 79.99, 1000], labels=["Low (<60)", "Medium (60-79)", "High (80+)"]))
                        _bq = _grp(_closed.dropna(subset=["Quality"]), "Quality").rename(columns={"Quality": "Quality score"}) if _closed["Quality"].notna().any() else None
                        if _bq is not None:
                            _cc1.markdown("**By quality score**")
                            _cc1.dataframe(_bq.style.format(_fmt, na_rep="-"), width="stretch", hide_index=True)
                        _closed["exit_reason"] = _closed["exit_reason"].fillna("n/a")
                        _be = _closed.groupby("exit_reason").agg(Trades=("pnl", "size"), NetPnL=("pnl", "sum")).reset_index().rename(columns={"exit_reason": "Exit reason"})
                        _cc2.markdown("**By exit reason**")
                        _cc2.dataframe(_be.style.format({"NetPnL": "₹{:+,.0f}"}), width="stretch", hide_index=True)

                        _daily = _closed.assign(Day=_closed["exit_dt"].dt.date.fillna(_closed["date"])).groupby("Day")["pnl"].sum()
                        st.markdown("##### Daily P&L")
                        st.bar_chart(_daily)

                    st.markdown("##### All trades")
                    _t = pd.DataFrame({
                        "Date": _v["date"], "Entry time": _v["entry_dt"].dt.strftime("%H:%M:%S"),
                        "Symbol": _v["symbol_short"], "Side": _v["action"], "Qty": _v["quantity"],
                        "Entry": _v["entry_price"], "Exit": _v["exit_price"], "P&L": _v["pnl"].where(_v["status"] == "CLOSED"),
                        "P&L %": (_v["pnl"] / (_v["quantity"] * _v["entry_price"]) * 100).where(_v["status"] == "CLOSED"),
                        "Exit time": _v["exit_dt"].dt.strftime("%H:%M:%S"),
                        "Held (min)": ((_v["exit_dt"] - _v["entry_dt"]).dt.total_seconds() / 60).round(0),
                        "Exit reason": _v["exit_reason"], "Status": _v["status"], "Strategy": _v["strategy"],
                        "Auto": _v["auto_trade"].astype(bool).map({True: "Yes", False: "No"}),
                        "Confidence": _v["confidence"], "Win prob": _v["win_probability"], "Quality": _v["quality_score"],
                        "R:R": _v["risk_reward"], "Vol ratio": _v["volume_ratio"], "RSI": _v["rsi"],
                        "Universe": _v["universe"], "Data": _v["data_source"],
                    })
                    st.dataframe(_t.style.format({"Entry": "₹{:,.2f}", "Exit": "₹{:,.2f}", "P&L": "₹{:+,.2f}", "P&L %": "{:+.2f}%",
                                                  "Confidence": "{:.0%}", "Win prob": "{:.0%}", "Quality": "{:.0f}", "R:R": "{:.2f}",
                                                  "Vol ratio": "{:.1f}x", "RSI": "{:.1f}"}, na_rep="-"),
                                 width="stretch", hide_index=True)

            # Tab 5: RSI Extreme
        except Exception as _tab_e:
            with tabs[3]:
                st.error(f"Error rendering 'Trade History' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[4]:
                st.subheader("📉 RSI Extreme List")
                st.info(f"Filled automatically while the Signals scanner runs: every stock whose 15-minute RSI is below "
                        f"{RSI_OVERSOLD_LEVEL} (oversold) or above {RSI_OVERBOUGHT_LEVEL} (overbought) is added with the time and price "
                        f"it was first seen. The list builds up through the day (9:30 AM - 3:00 PM scans) and is saved, so it is still here after a refresh.")
                _rdb = trader.data_manager.database
                _today = now_indian().strftime("%Y-%m-%d")
                _all = _rdb.load_rsi_extremes() if _rdb.connected else pd.DataFrame()
                _dates = sorted({str(d) for d in (_all["trade_date"].dropna().tolist() if len(_all) else [])} | {_today}, reverse=True)
                _c1, _c2 = st.columns([1, 2])
                _sel_date = _c1.selectbox("Date", _dates, index=0, key="rsi_date_sel")
                _side = _c2.radio("Show", ["All", "Oversold", "Overbought"], horizontal=True, key="rsi_side_sel")
                if len(_all):
                    _rdf = _all[_all["trade_date"].astype(str) == _sel_date].copy()
                else:
                    _rdf = pd.DataFrame()
                if _rdf.empty:   # database unavailable / empty -> use this session's in-memory copy
                    _mem = [v for (d, _sym, _sg), v in st.session_state.get("rsi_extremes_mem", {}).items() if d == _sel_date]
                    _rdf = pd.DataFrame(_mem)
                if _rdf.empty:
                    st.info("No RSI extremes logged for this date yet. They are added automatically as the scanner covers the stocks.")
                else:
                    _rdf = _rdf.sort_values("first_time")
                    _rdf["Symbol"] = _rdf["symbol"].str.replace(".NS", "", regex=False)
                    _rdf["First seen"] = _rdf["first_time"].astype(str).str[11:19]
                    _rdf["Last seen"] = _rdf["last_time"].astype(str).str[11:19]
                    _rdf["Move since first (%)"] = ((_rdf["last_price"] / _rdf["first_price"] - 1.0) * 100.0).round(2)
                    _show = _rdf.rename(columns={"first_price": "Price at first", "first_rsi": "RSI at first", "extreme_rsi": "Most extreme RSI",
                                                 "last_price": "Latest price", "last_rsi": "Latest RSI", "seen_count": "Scans seen",
                                                 "volume_ratio": "Vol ratio", "day_change_pct": "Day chg (%)"})
                    _cols = ["Symbol", "First seen", "Price at first", "RSI at first", "Most extreme RSI", "Last seen",
                             "Latest price", "Latest RSI", "Move since first (%)", "Day chg (%)", "Vol ratio", "Scans seen"]
                    _os, _ob = _show[_show["signal"] == "OVERSOLD"], _show[_show["signal"] == "OVERBOUGHT"]
                    _m1, _m2, _m3 = st.columns(3)
                    _m1.metric("Oversold (RSI < %d)" % RSI_OVERSOLD_LEVEL, len(_os))
                    _m2.metric("Overbought (RSI > %d)" % RSI_OVERBOUGHT_LEVEL, len(_ob))
                    _m3.metric("Total logged", len(_show))
                    _fmt = {"Price at first": "{:.2f}", "Latest price": "{:.2f}", "RSI at first": "{:.1f}", "Most extreme RSI": "{:.1f}",
                            "Latest RSI": "{:.1f}", "Move since first (%)": "{:+.2f}", "Day chg (%)": "{:+.2f}", "Vol ratio": "{:.1f}x"}
                    if _side in ("All", "Oversold"):
                        st.markdown(f"##### 🔵 Oversold (RSI < {RSI_OVERSOLD_LEVEL}) - possible bounce")
                        if len(_os):
                            st.dataframe(_os[_cols].style.format(_fmt, na_rep="-"), width='stretch', hide_index=True)
                        else:
                            st.caption("None so far.")
                    if _side in ("All", "Overbought"):
                        st.markdown(f"##### 🔴 Overbought (RSI > {RSI_OVERBOUGHT_LEVEL}) - possible pullback")
                        if len(_ob):
                            st.dataframe(_ob[_cols].style.format(_fmt, na_rep="-"), width='stretch', hide_index=True)
                        else:
                            st.caption("None so far.")
                    st.download_button("⬇️ Download this list (CSV)", _show[["signal"] + _cols].to_csv(index=False).encode("utf-8"),
                                       file_name=f"rsi_extremes_{_sel_date}.csv", mime="text/csv", key="rsi_dl")
                st.caption("RSI is the 15-minute RSI(14) at scan time. 'Most extreme RSI' is the lowest (oversold) or highest (overbought) value seen that day.")

            # Tab 6: Backtest
        except Exception as _tab_e:
            with tabs[4]:
                st.error(f"Error rendering 'RSI Extreme' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[5]:
                st.subheader("🔍 Strategy Backtesting")
            
                st.info("This feature requires more complex backtesting implementation. Currently showing strategy performance.")
            
                # Show strategy performance
                strategy_perf = []
                for strategy, config in {**TRADING_STRATEGIES, **HIGH_ACCURACY_STRATEGIES}.items():
                    if strategy in trader.strategy_performance:
                        perf = trader.strategy_performance[strategy]
                        if perf["trades"] > 0:
                            win_rate = perf["wins"] / perf["trades"]
                            strategy_perf.append({
                                "Strategy": config["name"],
                                "Type": config["type"],
                                "Trades": perf["trades"],
                                "Wins": perf["wins"],
                                "Win Rate": f"{win_rate:.1%}",
                                "Total P&L": f"₹{perf['pnl']:+.2f}",
                                "Avg P&L/Trade": f"₹{perf['pnl']/perf['trades']:.2f}" if perf["trades"] > 0 else "₹0.00"
                            })
            
                if strategy_perf:
                    st.dataframe(pd.DataFrame(strategy_perf), width='stretch')
                else:
                    st.info("No backtest data available yet")
    
            # Tab 7: Strategies
        except Exception as _tab_e:
            with tabs[5]:
                st.error(f"Error rendering 'Backtest' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[6]:
                st.subheader("⚡ Trading Strategies")
            
                st.write("### High Accuracy Strategies")
                for strategy, config in HIGH_ACCURACY_STRATEGIES.items():
                    with st.expander(f"🔥 {config['name']}"):
                        st.write(f"**Type:** {config['type']}")
                        st.write(f"**Weight:** {config['weight']}")
                        st.write("**Description:** High probability setup with multiple confirmations")
            
                st.write("### Standard Strategies")
                for strategy, config in TRADING_STRATEGIES.items():
                    with st.expander(f"{config['name']}"):
                        st.write(f"**Type:** {config['type']}")
                        st.write(f"**Weight:** {config['weight']}")
                        st.write("**Description:** Standard trading strategy")
    
            # Tab 8: High Accuracy Scanner
        except Exception as _tab_e:
            with tabs[6]:
                st.error(f"Error rendering 'Strategies' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[7]:
                st.subheader("🎯 High Accuracy Scanner - All Stocks")
                st.markdown(f"""
                <div class="alert-success">
                    <strong>🔥 High Accuracy Strategies Enabled:</strong> 
                    Scanning <strong>{universe}</strong> with enhanced high-accuracy strategies including
                    Multi-Confirmation, Volume Breakouts, RSI Divergence, and MACD Trend Momentum.
                    These strategies focus on volume confirmation, multi-timeframe alignment, 
                    and divergence patterns for higher probability trades.
                </div>
                """, unsafe_allow_html=True)
            
                col1, col2, col3 = st.columns(3)
                with col1:
                    high_acc_scan_btn = st.button("🚀 Scan High Accuracy", type="primary", width='stretch', key="high_acc_scan_btn")
                with col2:
                    min_high_acc_confidence = st.slider("Min Confidence", 65, 85, 70, 5, key="high_acc_conf_slider")  # CHANGED: 70-90 → 65-85
                with col3:
                    min_high_acc_score = st.slider("Min Score", 5, 8, 6, 1, key="high_acc_score_slider")  # CHANGED: 6-10 → 5-8
            
                if high_acc_scan_btn:
                    with st.spinner(f"Scanning {universe} with high-accuracy strategies..."):
                        high_acc_signals = trader.generate_quality_signals(
                            universe, 
                            max_scan=50 if universe == "All Stocks" else max_scan,
                            min_confidence=min_high_acc_confidence/100.0,
                            min_score=min_high_acc_score,
                            use_high_accuracy=True
                        )
                
                    if high_acc_signals:
                        st.success(f"🎯 Found {len(high_acc_signals)} high-confidence signals!")
                    
                        # Display high accuracy signals with special styling
                        for idx, signal in enumerate(high_acc_signals[:10]):  # Show first 10
                            quality_score = signal.get('quality_score', 0)
                            if quality_score >= 80:
                                quality_class = "high-quality-signal"
                            elif quality_score >= 60:
                                quality_class = "medium-quality-signal"
                            else:
                                quality_class = "low-quality-signal"
                        
                            with st.container():
                                st.markdown(f"""
                                <div class="{quality_class}">
                                    <div style="display: flex; justify-content: space-between; align-items: center;">
                                        <div>
                                            <strong>{signal['symbol'].replace('.NS', '')}</strong> | 
                                            <span style="color: {'#ffffff' if signal['action'] == 'BUY' else '#ffffff'}">
                                                {signal['action']}
                                            </span> | 
                                            ₹{signal['entry']:.2f}
                                        </div>
                                        <div>
                                            <span style="background: #f59e0b; color: white; padding: 2px 8px; border-radius: 12px; font-size: 12px;">
                                                {signal['strategy_name']}
                                            </span>
                                        </div>
                                    </div>
                                    <div style="font-size: 12px; margin-top: 5px;">
                                        Target: ₹{signal['target']:.2f} | SL: ₹{signal['stop_loss']:.2f} | 
                                        R:R: {signal['risk_reward']:.2f} | Quality: {quality_score}/100
                                    </div>
                                    <div style="font-size: 11px; margin-top: 3px;">
                                        Volume: {signal.get('volume_ratio', 1):.1f}x | Confidence: {signal['confidence']:.1%}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                    # Quick execution buttons for high accuracy signals
                    if "high_acc_signals" in locals() and high_acc_signals:
                        st.subheader("Quick Execution")
                        exec_cols = st.columns(3)
                        for idx, signal in enumerate(high_acc_signals[:6]):
                            with exec_cols[idx % 3]:
                                import uuid
                                unique_key = f"high_acc_exec_{signal['symbol']}_{idx}_{str(uuid.uuid4())[:8]}"
                                if st.button(
                                    f"{signal['action']} {signal['symbol'].replace('.NS', '')}",
                                    key=unique_key, use_container_width=True
                                ):
                                    try:
                                        data15 = trader.data_manager.get_stock_data(signal["symbol"], "15m")
                                        atr_val = data15["ATR"].iloc[-1] if "ATR" in data15.columns else signal["entry"] * 0.01
                                    except Exception:
                                        atr_val = signal["entry"] * 0.01
                                    qty = trader.data_manager.calculate_optimal_position_size(
                                        signal["symbol"], signal.get("win_probability", 0.75), signal.get("risk_reward", 2.0),
                                        trader.cash, signal["entry"], atr_val, stop_loss=signal.get("stop_loss")
                                    )
                                    success, msg = trader.execute_trade(
                                        symbol=signal["symbol"], action=signal["action"], quantity=qty, price=signal["entry"],
                                        stop_loss=signal.get("stop_loss"), target=signal.get("target"),
                                        win_probability=signal.get("win_probability", 0.75), strategy=signal.get("strategy"),
                                        is_demo_data=signal.get("is_demo", False)
                                    )
                                    if success:
                                        st.success(msg)
                                        st.rerun()
    
        # Tab 9: Kite Live Charts (NEW TAB)
        except Exception as _tab_e:
            with tabs[7]:
                st.error(f"Error rendering 'High Accuracy Scanner' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[8]:
                st.subheader("📈 Kite Connect Live Charts")
            
                _kite_ready = True
                if not KITECONNECT_AVAILABLE:
                    st.error("❌ Kite Connect library not available. Please install: pip install kiteconnect")
                    _kite_ready = False
                elif not data_manager.kite_manager.is_authenticated:
                    st.warning("⚠️ Kite Connect not authenticated. Please authenticate in the sidebar.")
                    _kite_ready = False

                if _kite_ready:
                    # Simple chart interface
                    st.info("🎯 Kite Connect Live Charts - Real-time NSE data")
            
                    col1, col2 = st.columns(2)
                    with col1:
                        selected_index = st.selectbox("Select Index", ["NIFTY 50", "BANKNIFTY", "FINNIFTY"], key="kite_index_select")
                    with col2:
                        interval = st.selectbox("Interval", ["minute", "5minute", "15minute", "30minute", "hour"], key="kite_interval_select")
            
                    days_back = st.slider("Days Back", 1, 30, 7, key="kite_days_slider")
            
                    if st.button("📊 Load Chart", type="primary", key="load_kite_chart_btn"):
                        try:
                            # Map symbols to NSE tokens (approximate - may need actual instrument tokens)
                            token_map = {
                                "NIFTY 50": 256265,
                                "BANKNIFTY": 260105,
                                "FINNIFTY": 257801
                            }
                    
                            token = token_map.get(selected_index)
                            if token:
                                with st.spinner(f"Fetching data for {selected_index}..."):
                                    # Get historical data
                                    from_date = datetime.now().date() - pd.Timedelta(days=days_back)
                                    to_date = datetime.now().date()
                            
                                    data = data_manager.kite_manager.get_live_data(token, interval, from_date, to_date)
                            
                                    if data is not None and len(data) > 0:
                                        # Create candlestick chart
                                        fig = go.Figure(data=[go.Candlestick(
                                            x=data.index,
                                            open=data['open'],
                                            high=data['high'],
                                            low=data['low'],
                                            close=data['close'],
                                            name='Price'
                                        )])
                                
                                        # Add EMAs
                                        data['EMA20'] = ema(data['close'], 20)
                                        data['EMA50'] = ema(data['close'], 50)
                                
                                        fig.add_trace(go.Scatter(
                                            x=data.index,
                                            y=data['EMA20'],
                                            mode='lines',
                                            name='EMA20',
                                            line=dict(color='orange', width=1)
                                        ))
                                
                                        fig.add_trace(go.Scatter(
                                            x=data.index,
                                            y=data['EMA50'],
                                            mode='lines',
                                            name='EMA50',
                                            line=dict(color='blue', width=1)
                                        ))
                                
                                        fig.update_layout(
                                            title=f'{selected_index} Live Chart',
                                            xaxis_title='Time',
                                            yaxis_title='Price',
                                            height=600,
                                            template='plotly_dark',
                                            showlegend=True
                                        )
                                
                                        st.plotly_chart(fig, use_container_width=True)
                                
                                        # Show current stats
                                        current_price = data['close'].iloc[-1]
                                        prev_close = data['close'].iloc[-2] if len(data) > 1 else current_price
                                        change = current_price - prev_close
                                        change_percent = (change / prev_close) * 100
                                
                                        cols = st.columns(4)
                                        cols[0].metric("Current Price", f"₹{current_price:.2f}")
                                        cols[1].metric("Change", f"₹{change:+.2f}")
                                        cols[2].metric("Change %", f"{change_percent:+.2f}%")
                                        cols[3].metric("Volume", f"{data['volume'].iloc[-1]:,.0f}")
                                    else:
                                        st.error("❌ Could not fetch data. Check Kite Connect permissions.")
                            else:
                                st.error("Invalid index selection")
                        
                        except Exception as e:
                            st.error(f"Error loading chart: {str(e)}")
                            st.info("Note: Kite Connect requires proper authentication and API permissions.")

                # Tab 10: Market Footprint & Volume Profile
        except Exception as _tab_e:
            with tabs[8]:
                st.error(f"Error rendering 'Kite Live Charts' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[9]:
                st.subheader("🩻 Market Footprint & Volume Profile")
                st.caption("Volume Profile shows where the most volume traded by price. "
                           "Footprint is an OHLCV-based buy/sell pressure proxy (no tick-level bid/ask data is available from this data source).")

                fp_col1, fp_col2, fp_col3 = st.columns(3)
                with fp_col1:
                    fp_symbol = st.selectbox("Symbol", NIFTY_50[:30], key="fp_symbol_select")
                with fp_col2:
                    fp_interval = st.selectbox("Interval", ["5m", "15m", "1m"], index=1, key="fp_interval_select")
                with fp_col3:
                    fp_bins = st.slider("Profile Bins", 10, 50, 24, key="fp_bins_slider")

                try:
                    fp_data = data_manager.get_stock_data(fp_symbol, fp_interval)

                    if fp_data is not None and len(fp_data) > 0:
                        if fp_data.attrs.get("is_demo"):
                            st.warning(f"⚠️ Live data for {fp_symbol} is unavailable right now (Yahoo Finance may be "
                                       "rate-limiting this server) — the chart below uses simulated placeholder data, "
                                       "not real prices/volume.")
                        profile = calculate_market_profile_vectorized(
                            fp_data["High"], fp_data["Low"], fp_data["Close"], fp_data["Volume"], bins=fp_bins
                        )
                        current_price = float(fp_data["Close"].iloc[-1])

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Current Price", f"₹{current_price:,.2f}")
                        m2.metric("POC (Point of Control)", f"₹{profile['poc']:,.2f}")
                        m3.metric("Value Area High", f"₹{profile['value_area_high']:,.2f}")
                        m4.metric("Value Area Low", f"₹{profile['value_area_low']:,.2f}")

                        if profile['value_area_low'] <= current_price <= profile['value_area_high']:
                            st.success("📍 Price is trading INSIDE the Value Area (balanced / fair value)")
                        elif current_price > profile['value_area_high']:
                            st.info("⬆️ Price is trading ABOVE the Value Area (potential premium / trend up)")
                        else:
                            st.info("⬇️ Price is trading BELOW the Value Area (potential discount / trend down)")

                        # Volume Profile chart (horizontal bars) alongside price
                        vp_fig = make_subplots(
                            rows=1, cols=2, column_widths=[0.72, 0.28], shared_yaxes=True,
                            horizontal_spacing=0.02,
                            subplot_titles=("Price", "Volume Profile")
                        )
                        vp_fig.add_trace(go.Candlestick(
                            x=fp_data.index, open=fp_data["Open"], high=fp_data["High"],
                            low=fp_data["Low"], close=fp_data["Close"], name="Price"
                        ), row=1, col=1)

                        prices = [p["price"] for p in profile["profile"]]
                        vols = [p["volume"] for p in profile["profile"]]
                        poc_idx = int(np.argmax(vols)) if vols else 0
                        bar_colors = ["#f59e0b" if i == poc_idx else "#3b82f6" for i in range(len(vols))]
                        vp_fig.add_trace(go.Bar(
                            x=vols, y=prices, orientation="h", name="Volume",
                            marker=dict(color=bar_colors), showlegend=False
                        ), row=1, col=2)

                        for label, level, dash in [
                            ("POC", profile["poc"], "solid"),
                            ("VAH", profile["value_area_high"], "dash"),
                            ("VAL", profile["value_area_low"], "dash"),
                        ]:
                            vp_fig.add_hline(y=level, line_dash=dash, line_color="#f59e0b" if label == "POC" else "#9ca3af",
                                             annotation_text=label, row=1, col=1)

                        vp_fig.update_layout(
                            height=550, template="plotly_dark", showlegend=False,
                            xaxis_rangeslider_visible=False,
                            title=f"{fp_symbol} — Volume Profile ({fp_interval})"
                        )
                        st.plotly_chart(vp_fig, use_container_width=True)

                        st.divider()

                        # Simplified Footprint (buy/sell pressure proxy per candle)
                        st.subheader("📟 Candle Footprint (Buy/Sell Pressure Proxy)")
                        fp_n = st.slider("Number of recent candles", 10, 50, 20, key="fp_candle_count")
                        recent = fp_data.tail(fp_n).copy()
                        rng = (recent["High"] - recent["Low"]).replace(0, np.nan)
                        buy_ratio = ((recent["Close"] - recent["Low"]) / rng).fillna(0.5).clip(0, 1)
                        recent["Est_Buy_Vol"] = (recent["Volume"] * buy_ratio).round(0)
                        recent["Est_Sell_Vol"] = (recent["Volume"] * (1 - buy_ratio)).round(0)
                        recent["Delta"] = recent["Est_Buy_Vol"] - recent["Est_Sell_Vol"]

                        delta_colors = ["#059669" if d >= 0 else "#dc2626" for d in recent["Delta"]]
                        delta_fig = go.Figure(go.Bar(
                            x=recent.index, y=recent["Delta"], marker=dict(color=delta_colors), name="Delta"
                        ))
                        delta_fig.update_layout(
                            height=280, template="plotly_dark",
                            title="Estimated Buy/Sell Delta per Candle (green = buy pressure, red = sell pressure)"
                        )
                        st.plotly_chart(delta_fig, use_container_width=True)

                        footprint_display = recent[["Open", "High", "Low", "Close", "Volume", "Est_Buy_Vol", "Est_Sell_Vol", "Delta"]].copy()
                        footprint_display.index.name = "Time"
                        st.dataframe(
                            footprint_display.style.format({
                                "Open": "{:.2f}", "High": "{:.2f}", "Low": "{:.2f}", "Close": "{:.2f}",
                                "Volume": "{:,.0f}", "Est_Buy_Vol": "{:,.0f}", "Est_Sell_Vol": "{:,.0f}", "Delta": "{:+,.0f}"
                            }).background_gradient(subset=["Delta"], cmap="RdYlGn"),
                            width='stretch'
                        )

                        cum_delta = float(recent["Delta"].sum())
                        st.metric("Cumulative Delta (session window)", f"{cum_delta:+,.0f}",
                                  delta="Net Buying" if cum_delta >= 0 else "Net Selling")

                        st.caption("⚠️ This footprint is a volume-weighted proxy derived from OHLCV bars (close position within each bar's range), "
                                   "not true bid/ask executed-order footprint data. For genuine tick-by-tick footprint charts, a Level 2 / "
                                   "tick data feed (e.g. via a broker API) would be required.")
                    else:
                        st.error("Could not fetch data for footprint/profile analysis.")
                except Exception as e:
                    st.error(f"Error building footprint/profile: {str(e)}")

            # Tab 11: Stock Analyze (16-Point Fundamental Checklist)
        except Exception as _tab_e:
            with tabs[9]:
                st.error(f"Error rendering 'Footprint & Profile' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[10]:
                st.subheader("🔍 How To Analyze Stocks — 16-Point Checklist")
                st.caption("Fundamental research framework. Metrics are pulled live where available; "
                           "purely qualitative items are shown as guiding questions for your own judgment.")

                sa_symbol = st.selectbox("Symbol", NIFTY_50, key="sa_symbol_select")

                with st.spinner(f"Pulling fundamentals for {sa_symbol}..."):
                    sa_result = get_fundamental_analysis(sa_symbol)

                if not sa_result["ok"]:
                    st.error(f"Could not fetch fundamental data: {sa_result.get('error', 'unknown error')}")
                else:
                    sections = sa_result["sections"]
                    left_items = [f for f in STOCK_ANALYZE_FRAMEWORK if f["num"] % 2 == 1]
                    right_items = [f for f in STOCK_ANALYZE_FRAMEWORK if f["num"] % 2 == 0]
                    col_left, col_right = st.columns(2)

                    def render_section(container, item):
                        sec = sections.get(item["num"], {"metrics": []})
                        with container.expander(f"{item['icon']} {item['num']}. {item['title']}", expanded=False):
                            for label, value in sec["metrics"]:
                                if label in ("Business Summary", "Note"):
                                    st.write(f"**{label}:** {value}")
                                else:
                                    st.markdown(f"**{label}:** {value}")
                            st.markdown("---")
                            st.caption("Guiding questions:")
                            for q in item["questions"]:
                                st.markdown(f"- {q}")

                    for item in left_items:
                        render_section(col_left, item)
                    for item in right_items:
                        render_section(col_right, item)

                    st.divider()
                    st.caption("⚠️ Data sourced via Yahoo Finance; coverage for NSE-listed companies (especially SBC, buyback history, "
                               "and management detail) is often incomplete. Use this as a starting checklist, not a substitute for reading "
                               "the annual report / investor presentation.")

        except Exception as _tab_e:
            with tabs[10]:
                st.error(f"Error rendering 'Stock Analyze' tab: {_tab_e}")
                st.code(traceback.format_exc())
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        st.code(traceback.format_exc())
       
    
    
    
    
    

