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

import html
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
import backtest_gate as bg      # pre-trade backtest gate (pure maths, unit tested)
import strategy_rules as sr     # one entry rule for live scan and backtest replay, signal grades (pure, unit tested)
import backtest as bt         # replay backtest of the option-call strategy on Kite history (paper only)
import option_chain as oc      # NIFTY / SENSEX / BANKNIFTY option-chain analytics from Kite
import hedge as hg             # index-option hedge structures and calendar spread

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
SQUARE_OFF_TIME = dt_time(15, 10)   # all intraday paper positions are closed at this time


def _setting_number(name, default):
    """Optional override from Streamlit secrets / environment; falls back to the default."""
    try:
        v = float(_get_secret(name) or default)
        return v if v > 0 else default
    except Exception:
        return default


# --- Risk (1R = rupees lost if the ORIGINAL stop is hit, before charges). Both can be changed in the sidebar. ---
RISK_PER_TRADE = _setting_number("RISK_PER_TRADE", 1000.0)
DAILY_LOSS_LIMIT = _setting_number("DAILY_LOSS_LIMIT", 10000.0)   # today's net loss (after charges) that stops new entries
MIN_SIZE_FRACTION = 0.5         # skip a trade if the position/exposure limits leave less than this share of the planned size

# --- Signal freshness ---
MAX_SIGNAL_DRIFT_R = 0.5        # reject if price already moved this far (in R) from the signal candle's close
MAX_ENTRY_DRIFT_R = 0.25        # reject if price moved this far (in R) between the scan and the entry
MAX_CANDLE_AGE_MIN = 30         # during market hours, ignore a stock whose last closed 15m candle is older than this

# --- RSI extremes (logged during every scan) ---
RSI_OVERSOLD_LEVEL = 30
RSI_OVERBOUGHT_LEVEL = 70

SIGNAL_REFRESH_MS = 30000
AUTO_EXEC_MIN_QUALITY = 65
# Backtest win-rate gate. The old 0.65 gate was inconsistent with the engine itself: it simulates a 2R target
# vs 1R stop (break-even win rate ~33%), and every standard strategy's prior (0.52-0.62) is BELOW 0.65, so
# standard strategies could essentially never pass. 0.45 at 2:1 payoff is still clearly positive expectancy.
MIN_HIST_WINRATE = bg.BT_MIN_WIN_RATE   # kept in step with the pre-trade backtest gate
BT_SLIPPAGE_PCT = 0.0005        # 0.05% adverse slippage per fill in the backtest (entry and non-target exits)
# Stop = LIVE_STOP_ATR x ATR(15m); target = LIVE_RR x risk. The walk-forward backtest uses the SAME numbers, so the
# 'Historical Win %' shown for a signal describes the trade that is actually placed. LIVE_RR is just above 2.5 so
# rounding to paise on low-priced stocks cannot push a signal under the strategies' 2.5 minimum.
LIVE_STOP_ATR = 1.2
LIVE_RR = 2.55
MIN_STOP_PCT = 0.0035       # stop never tighter than 0.35% of price (noise)
MAX_STOP_PCT = 0.015        # ...or wider than 1.5% (not an intraday-sized risk)
REVERSION_STRATEGIES = {"RSI_MeanReversion", "Bollinger_Reversion", "RSI_Overbought",
                        "Bollinger_Rejection", "Trend_Reversal", "RSI_Divergence"}  # quality_score gate for auto-execution (80 was almost unreachable)
NO_LIVE_RULE = {"RSI_Divergence", "MACD_Trend"}   # listed in HIGH_ACCURACY_STRATEGIES but no live signal and no replay rule exists for them
SURFACE_UNPROVEN_SIGNALS = True   # a signal whose backtest evidence is missing or weak is no longer dropped silently inside the strategy;
                                  # it reaches the backtest-gate stage, which blocks it (never trades it) and records WHY. Set False for the old behaviour.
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

# Card styles used by the tabs. Each sets its own background AND text colour, so they read in dark or light theme.
st.markdown("""
<style>
    .block-container { padding-top: 3rem; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
    .metric-card, .auto-exec-active, .auto-exec-inactive, .alert-success, .alert-warning, .alert-danger,
    .midcap-signal, .dependencies-warning, .trade-buy, .trade-sell {
        background: #10141b; color: #e6e9ee; border: 1px solid #28303d; border-left: 4px solid #6aabf1;
        padding: 10px 14px; border-radius: 6px; margin: 6px 0;
    }
    .alert-success, .auto-exec-active, .trade-buy { border-left-color: #0aac23; }
    .alert-warning, .dependencies-warning { border-left-color: #fbb315; }
    .alert-danger, .trade-sell { border-left-color: #dc3c3d; }
    .high-accuracy-card, .high-quality-signal, .medium-quality-signal, .low-quality-signal {
        background: #10141b; color: #e6e9ee; border: 1px solid #28303d; border-left: 4px solid #0aac23;
        padding: 10px 14px; border-radius: 6px; margin: 6px 0;
    }
    .medium-quality-signal { border-left-color: #fbb315; }
    .low-quality-signal { border-left-color: #dc3c3d; }
    .profit-positive { color: #0aac23; font-weight: bold; }
    .profit-negative { color: #dc3c3d; font-weight: bold; }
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
            name = "INDIA VIX" if symbol == "^INDIAVIX" else symbol.replace(".NS", "")
            return self._ensure_instruments().get(name)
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

    def fetch_candles(self, symbol, interval="15m", days=None, ttl=None):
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
        ttl = ttl or (900 if interval == "1h" else 30)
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
    """Sizing helpers. The daily loss limit and position limits are enforced by the trader
    (MultiStrategyIntradayTrader.loss_limit_reason / entry_limit_reason / max_quantity)."""

    def __init__(self):
        self.position_sizing_enabled = True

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
    
# NEW: Enhanced Signal Filtering System with ADX Trend Check
class SignalQualityFilter:
    """Enhanced signal filtering to improve trade quality"""
    
    @staticmethod
    def filter_high_quality_signals(signals, data_manager, require_adx=True, diag=None, rejected=None):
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
            if rejected is not None:
                rejected.append((signal, reason))

        for signal in signals:
            symbol = signal["symbol"]
            is_reversion = signal.get("strategy") in REVERSION_STRATEGIES

            try:
                data = data_manager.get_signal_data(symbol)
                if data is None or len(data) < 30:
                    reject("not enough data"); continue

                # 1. Volume of the last CLOSED candle against its 20-candle average
                vol_s = data["Volume"]
                avg_volume = vol_s.rolling(20).mean().iloc[-1] if len(data) >= 20 else vol_s.iloc[-1]
                last_vol = vol_s.iloc[-1]
                volume_ratio = last_vol / avg_volume if avg_volume > 0 else 1
                min_vol = 1.0 if is_reversion else 1.2
                if volume_ratio < min_vol:
                    reject("volume too low"); continue

                price = data["Close"].iloc[-1]
                ema8, ema21, ema50 = data["EMA8"].iloc[-1], data["EMA21"].iloc[-1], data["EMA50"].iloc[-1]
                rsi_val = data["RSI14"].iloc[-1]
                vwap = data["VWAP"].iloc[-1]

                is_breakout = signal.get("strategy") in sr.BREAKOUT_STRATEGIES
                if not is_reversion:
                    # 2. Trend alignment: a HARD test for trend strategies. A breakout fires before the averages line up,
                    #    so for it the EMA stack and ADX only count in the quality score (soft), and the backtest gate still applies.
                    if not is_breakout:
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
                    # 5. ADX trend strength (sidebar toggle; trend strategies only)
                    if require_adx and not is_breakout:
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
                signal["grade"] = sr.grade_signal(signal["quality_score"])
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
            "volume_ratio", "data_source", "universe", "trade_date",
            "initial_stop", "charges", "rel_strength", "prev_day_zone", "tod_volume", "cost_risk_pct",
            "india_vix", "signal_candle"]
    EXTRA_COLS = {"exit_reason": "TEXT", "confidence": "DOUBLE PRECISION", "win_probability": "DOUBLE PRECISION",
                  "quality_score": "DOUBLE PRECISION", "risk_reward": "DOUBLE PRECISION", "signal_score": "DOUBLE PRECISION",
                  "rsi": "DOUBLE PRECISION", "volume_ratio": "DOUBLE PRECISION", "data_source": "TEXT",
                  "universe": "TEXT", "trade_date": "TEXT", "initial_stop": "DOUBLE PRECISION",
                  "charges": "DOUBLE PRECISION", "rel_strength": "DOUBLE PRECISION", "prev_day_zone": "TEXT",
                  "tod_volume": "DOUBLE PRECISION", "cost_risk_pct": "DOUBLE PRECISION",
                  "india_vix": "DOUBLE PRECISION", "signal_candle": "TEXT"}
    SIGNAL_COLS = ["trade_date", "symbol", "strategy", "action", "status", "reason", "slot", "detail", "first_time",
                   "last_time", "seen_count", "entry", "stop_loss", "target", "quality_score", "rel_strength",
                   "prev_day_zone", "tod_volume", "cost_risk_pct", "india_vix"]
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
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS signal_log (
                        trade_date TEXT, symbol TEXT, strategy TEXT, action TEXT, status TEXT, reason TEXT,
                        slot TEXT, detail TEXT, first_time TEXT, last_time TEXT, seen_count INTEGER,
                        entry DOUBLE PRECISION, stop_loss DOUBLE PRECISION, target DOUBLE PRECISION,
                        quality_score DOUBLE PRECISION, rel_strength DOUBLE PRECISION, prev_day_zone TEXT,
                        tod_volume DOUBLE PRECISION, cost_risk_pct DOUBLE PRECISION, india_vix DOUBLE PRECISION,
                        PRIMARY KEY (trade_date, symbol, strategy, action, status, reason, slot)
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

    # ------------------------------------------------------------------ signal log (traded and rejected signals)
    def log_signals(self, rows):
        """Rejections: one row per day/stock/strategy/side/reason; repeats update the time, prices and counter.
        Every entry (TRADED) keeps its own row (`slot` = its time)."""
        if not self.connected or not rows:
            return False
        try:
            keys = ("trade_date", "symbol", "strategy", "action", "status", "reason", "slot")
            keep = ("first_time", "seen_count") + keys
            with self.engine.begin() as conn:
                for d in rows:
                    row = {c: self._norm(d.get(c)) for c in self.SIGNAL_COLS}
                    row["strategy"] = row["strategy"] or "Manual"
                    row["seen_count"] = 1
                    row["slot"] = row["first_time"] if row["status"] == "TRADED" else ""
                    sets = ", ".join(f"{c} = :{c}" for c in self.SIGNAL_COLS if c not in keep)
                    where = " AND ".join(f"{c} = :{c}" for c in keys)
                    res = conn.execute(text(f"UPDATE signal_log SET {sets}, seen_count = seen_count + 1 WHERE {where}"), row)
                    if res.rowcount == 0:
                        conn.execute(text("INSERT INTO signal_log (" + ", ".join(self.SIGNAL_COLS) + ") VALUES (" +
                                          ", ".join(f":{c}" for c in self.SIGNAL_COLS) + ")"), row)
            return True
        except Exception as e:
            logger.error(f"Error saving signal log: {e}")
            self.last_error = str(e)
            return False

    def load_signals(self, trade_date=None):
        if not self.connected:
            return pd.DataFrame(columns=self.SIGNAL_COLS)
        try:
            q, params = "SELECT * FROM signal_log", {}
            if trade_date:
                q += " WHERE trade_date = :d"
                params["d"] = str(trade_date)
            with self.engine.connect() as conn:
                return pd.read_sql(text(q + " ORDER BY last_time DESC"), conn, params=params)
        except Exception as e:
            logger.error(f"Error loading signal log: {e}")
            self.last_error = str(e)
            return pd.DataFrame(columns=self.SIGNAL_COLS)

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
        auto_close_time = IND_TZ.localize(datetime.combine(n.date(), SQUARE_OFF_TIME))
        return n >= auto_close_time
    except Exception:
        return False


# ============================================================================
# Shared trade maths: used by the live paper trader, the backtest and the dashboard
# ============================================================================
def estimate_charges(action, qty, entry, exit_price):
    """Estimated Zerodha NSE intraday-equity charges for one round trip (rates checked Nov 2026)."""
    buy = qty * (entry if action == "BUY" else exit_price)
    sell = qty * (exit_price if action == "BUY" else entry)
    brokerage = min(20.0, buy * 0.0003) + min(20.0, sell * 0.0003)
    exchange = (buy + sell) * 0.0000307
    sebi = (buy + sell) * 0.000001
    stt = sell * 0.00025
    stamp = buy * 0.00003
    gst = 0.18 * (brokerage + exchange + sebi)
    return brokerage + exchange + sebi + stt + stamp + gst


def _num(v):
    """float or None (NaN, blank and junk become None)."""
    try:
        f = float(v)
        return f if f == f else None
    except Exception:
        return None


def initial_risk_per_share(trade):
    """Distance from entry to the ORIGINAL stop. Trades saved by older versions did not store it, and their
    stop_loss may have been moved to breakeven, so it is rebuilt from the target (target = LIVE_RR x risk)."""
    entry = _num(trade.get("entry_price")) or 0.0
    first = _num(trade.get("initial_stop"))
    if first:
        return abs(entry - first)
    target = _num(trade.get("target"))
    if target:
        return abs(target - entry) / LIVE_RR
    stop = _num(trade.get("stop_loss"))
    return abs(entry - stop) if stop else 0.0


def trade_economics(trade, exit_price=None):
    """Gross, charges, net and result in R for one trade (at its exit price, or at `exit_price`)."""
    qty = int(_num(trade.get("quantity")) or 0)
    entry = _num(trade.get("entry_price")) or 0.0
    price = _num(exit_price if exit_price is not None else trade.get("exit_price")) or entry
    action = trade.get("action")
    gross = (price - entry) * qty if action == "BUY" else (entry - price) * qty
    cost = estimate_charges(action, qty, entry, price) if qty else 0.0
    risk = initial_risk_per_share(trade) * qty
    net = gross - cost
    return {"gross": gross, "charges": cost, "net": net, "risk": risk, "r": net / risk if risk > 0 else None}


INTERVAL_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def _ist_index(index):
    idx = pd.DatetimeIndex(index)
    return idx.tz_localize(IND_TZ) if idx.tz is None else idx.tz_convert(IND_TZ)


def candle_end_times(index, interval):
    """When each candle (stamped with its start time) is complete; never later than that day's 15:30 close."""
    starts = _ist_index(index)
    ends = starts + pd.Timedelta(minutes=INTERVAL_MINUTES.get(interval, 15))
    session_close = starts.normalize() + pd.Timedelta(hours=15, minutes=30)
    return ends.where(ends <= session_close, session_close)


def closed_candles(df, interval="15m", now=None):
    """Drop the candle that is still forming."""
    if df is None or len(df) == 0:
        return df
    out = df[candle_end_times(df.index, interval) <= pd.Timestamp(now or now_indian())]
    out.attrs = dict(df.attrs)
    return out


def align_htf_trend(index_15m, htf_index, htf_trend):
    """Give every 15m candle the 1h trend that was already known when that candle closed (no look-ahead)."""
    def naive(i):
        return i.tz_localize(None).astype("datetime64[ns]")
    left = pd.DataFrame({"t": naive(candle_end_times(index_15m, "15m")), "pos": np.arange(len(index_15m))})
    right = pd.DataFrame({"t": naive(candle_end_times(htf_index, "1h")), "trend": np.asarray(htf_trend)})
    merged = pd.merge_asof(left.sort_values("t"), right.sort_values("t"), on="t", direction="backward")
    return merged.sort_values("pos")["trend"].fillna(0).astype(int).to_numpy()


def flatten_yf_columns(df):
    """yfinance returns (field, ticker) column pairs; keep the field name."""
    if df is None or not isinstance(df.columns, pd.MultiIndex):
        return df
    for level in range(df.columns.nlevels):
        names = [str(x) for x in df.columns.get_level_values(level)]
        if any(n.lower() == "close" for n in names):
            df = df.copy()
            df.columns = names
            return df.loc[:, ~df.columns.duplicated()]
    return df


def breakeven_stop(action, entry, risk_per_share, qty):
    """Stop level used once a trade is +BREAKEVEN_AT_R in profit: at least BREAKEVEN_LOCK_R beyond entry, and far
    enough beyond entry to pay the round-trip charges (a price gap through the stop can still lose money)."""
    cost = estimate_charges(action, qty, entry, entry) / qty if qty else 0.0
    lock = max(BREAKEVEN_LOCK_R * risk_per_share, cost * 1.1 + 0.05)
    lock = min(lock, 0.9 * BREAKEVEN_AT_R * risk_per_share)
    if action == "BUY":
        return math.ceil((entry + lock) * 100 - 1e-6) / 100
    return math.floor((entry - lock) * 100 + 1e-6) / 100


def replay_exits(action, entry, orig_stop, target, qty, entry_time, bars, bar_minutes=5, now=None):
    """THE exit rules, shared by live paper trades and the backtest. For each candle after entry, in order:
    time stop (exit at its open), stop, target, then move the stop (breakeven / trailing).
    bars = iterable of (start_time, open, high, low). Returns exit=(price, reason, time) or None."""
    buy = action == "BUY"
    risk = abs(entry - orig_stop) if orig_stop else 0.0
    stop, best, best_fav = orig_stop, entry, 0.0
    lock = breakeven_stop(action, entry, risk, qty) if risk > 0 else None
    hold_limit = entry_time + timedelta(minutes=MAX_HOLD_MINUTES) if entry_time is not None else None
    bars_seen = 0

    def label():
        if orig_stop is None or abs(stop - orig_stop) < 1e-9:
            return "STOP_LOSS"
        return "TRAILING_STOP" if best_fav >= TRAIL_START_R * risk else "BREAKEVEN_STOP"

    def result(exit_, both=False):
        return {"exit": exit_, "stop": stop, "best_r": round(best_fav / risk, 2) if risk > 0 else 0.0,
                "both_touched": both, "bars": bars_seen}

    for start, o, h, l in bars:
        bars_seen += 1
        if start is not None and hold_limit is not None and start >= hold_limit:
            return result((o, "TIME_STOP", start))
        end = start + timedelta(minutes=bar_minutes) if start is not None else None
        if end is not None and now is not None:
            end = min(end, now)
        stop_hit = stop is not None and (l <= stop if buy else h >= stop)
        target_hit = target is not None and (h >= target if buy else l <= target)
        if stop_hit:                       # if one candle touched both, assume the stop came first
            return result((min(stop, o) if buy else max(stop, o), label(), end), both=target_hit)
        if target_hit:
            return result((target, "TARGET", end))
        best = max(best, h) if buy else min(best, l)
        best_fav = best - entry if buy else entry - best
        if risk > 0 and best_fav >= BREAKEVEN_AT_R * risk:
            moves = [lock]
            if best_fav >= TRAIL_START_R * risk:
                moves.append(round(best - TRAIL_DISTANCE_R * risk if buy else best + TRAIL_DISTANCE_R * risk, 2))
            stop = max([stop] + moves) if buy else min([stop] + moves)
    return result(None)


def stop_and_target(entry_price, action, atr):
    """ATR-based intraday stop and target (identical for live signals and the backtest)."""
    atr = _num(atr) or 0.0
    risk = LIVE_STOP_ATR * atr if atr > 0 else entry_price * 0.006
    risk = min(max(risk, entry_price * MIN_STOP_PCT), entry_price * MAX_STOP_PCT)
    # Round the stop first, then size the target from the ROUNDED risk and round it away from entry, so cheap
    # stocks (paise-level ticks) never end up with a reward:risk below what the strategies require.
    if action == "BUY":
        sl = round(entry_price - risk, 2)
        real_risk = max(entry_price - sl, 0.01)
        target = round(entry_price + math.ceil(LIVE_RR * real_risk * 100) / 100, 2)
    else:
        sl = round(entry_price + risk, 2)
        real_risk = max(sl - entry_price, 0.01)
        target = round(entry_price - math.ceil(LIVE_RR * real_risk * 100) / 100, 2)
    return target, sl


def planned_quantity(price, stop, risk_per_trade, capital=CAPITAL):
    """Shares so that a stop-out loses `risk_per_trade`, capped at TRADE_ALLOC of capital per position."""
    per_share = abs(price - stop) if stop else 0.0
    if price <= 0 or per_share <= 0:
        return 0
    return max(0, int(min(risk_per_trade / per_share + 1e-9, TRADE_ALLOC * capital / price)))


def signal_context(signal, data, nifty_change_pct=None, vix=None, risk_per_trade=RISK_PER_TRADE):
    """RECORD-ONLY measurements saved with every signal and trade. Nothing here blocks a trade."""
    ctx = {"rel_strength": None, "prev_day_zone": None, "tod_volume": None, "cost_risk_pct": None, "india_vix": vix}
    try:
        price, stop = float(signal["entry"]), float(signal["stop_loss"])
        qty = planned_quantity(price, stop, risk_per_trade)
        if qty:
            ctx["cost_risk_pct"] = round(100 * estimate_charges(signal["action"], qty, price, price) / (qty * abs(price - stop)), 1)
        idx = _ist_index(data.index)
        days = np.array(idx.date)
        before = days < days[-1]
        if before.any():
            prev_day = days[before][-1]
            prev = data[days == prev_day]
            if nifty_change_pct is not None:
                stock_change = (price / float(data["Close"][before].iloc[-1]) - 1) * 100
                ctx["rel_strength"] = round(stock_change - nifty_change_pct, 2)
            if len(prev) >= 10:
                profile = calculate_market_profile_vectorized(prev["High"], prev["Low"], prev["Close"], prev["Volume"], bins=24)
                if price > prev["High"].max():
                    zone = "above prev high"
                elif price < prev["Low"].min():
                    zone = "below prev low"
                elif price > profile["value_area_high"]:
                    zone = "above value area"
                elif price < profile["value_area_low"]:
                    zone = "below value area"
                else:
                    zone = "inside value area"
                ctx["prev_day_zone"] = zone
        slots = np.array(idx.strftime("%H:%M"))
        same_time = data["Volume"][(slots == slots[-1]) & before]
        if len(same_time) >= 3 and same_time.mean() > 0:
            ctx["tod_volume"] = round(float(data["Volume"].iloc[-1]) / float(same_time.mean()), 2)
    except Exception as e:
        logger.error(f"signal context failed for {signal.get('symbol')}: {e}")
    return ctx


CONTEXT_FIELDS = ("rel_strength", "prev_day_zone", "tod_volume", "cost_risk_pct", "india_vix")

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

    def _kite_candles(self, symbol, interval, days=None, ttl=None):
        if self._data_mode() == "yahoo":
            return None
        try:
            return self.kite_manager.fetch_candles(symbol, interval, days, ttl)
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
            htf = flatten_yf_columns(htf)
            htf = htf.rename(columns={c: c.capitalize() for c in htf.columns})
            return htf["Close"].dropna()
        return None

    def get_signal_data(self, symbol):
        """15m candles that have CLOSED, with indicators. Signals, the quality filter and the backtest use this,
        so a signal cannot appear and vanish while a candle is forming. attrs['last_price'] is the latest price."""
        full = self.get_stock_data(symbol, "15m")
        if full is None or len(full) == 0 or bool(full.attrs.get("is_demo", False)):
            return full
        closed = closed_candles(full, "15m")
        attrs = dict(full.attrs, last_price=float(full["Close"].iloc[-1]),
                     candle_time=None if not len(closed) else _ist_index(closed.index)[-1])
        if len(closed) != len(full):
            closed = closed.copy()
            if len(closed) >= 20:
                # every other indicator only looks backwards; support/resistance must be rebuilt without the forming bar
                sr = calculate_support_resistance_advanced(closed["High"], closed["Low"], closed["Close"])
                closed["Support"], closed["Resistance"] = sr["support"], sr["resistance"]
        closed.attrs = attrs
        return closed

    def get_index_snapshot(self, symbol):
        """Last value and change from the previous day's close for an index (None if unavailable)."""
        if not hasattr(self, "_index_cache"):
            self._index_cache = {}
        key = (symbol, self._data_mode())
        hit = self._index_cache.get(key)
        if hit and time.time() - hit[0] < 30:
            return hit[1]
        snap = None
        try:
            df = self._kite_candles(symbol, "15m")
            source = "kite"
            if (df is None or len(df) == 0) and self._data_mode() != "kite":
                df = flatten_yf_columns(self._fetch_yf(symbol, "5d", "15m"))
                source = "yahoo"
            if df is not None and len(df):
                df = df.rename(columns={c: str(c).capitalize() for c in df.columns})
                close = df["Close"].dropna()
                days = np.array(_ist_index(close.index).date)
                earlier = close[days < days[-1]]
                last = float(close.iloc[-1])
                snap = {"last": last, "source": source, "date": days[-1],
                        "change_pct": (last / float(earlier.iloc[-1]) - 1) * 100 if len(earlier) else None}
        except Exception as e:
            logger.error(f"index snapshot failed for {symbol}: {e}")
        self._index_cache[key] = (time.time(), snap)
        return snap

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
            return self.price_cache.get(key, {}).get("price")   # None = no real price (never a made-up one)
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
        return None   # no real price available (never a made-up one)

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

        df = flatten_yf_columns(df)
        df = df.rename(columns={c: str(c).capitalize() for c in df.columns})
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
            if len(closed_candles(df, interval)) == len(df):
                raise RuntimeError("last candle is complete: keep its real close")
            live_price = self._validate_live_price(symbol)
            current_close = df["Close"].iloc[-1]
            price_diff_pct = abs(live_price - current_close) / max(current_close, 1e-6) if live_price else 0.0
            if price_diff_pct > 0.005:
                df.iloc[-1, df.columns.get_loc("Close")] = live_price
                df.iloc[-1, df.columns.get_loc("High")] = max(df.iloc[-1]["High"], live_price)
                df.iloc[-1, df.columns.get_loc("Low")] = min(df.iloc[-1]["Low"], live_price)
        except Exception:
            pass

        return self._add_indicators(df, symbol, interval, source)

    def _add_indicators(self, df, symbol, interval, source):
        """Indicator columns used by the strategies. Shared by live scans and the pre-trade backtest."""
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
            htf_close = self._get_htf_close(symbol) if interval == "15m" else None
            if htf_close is not None:
                fast = ema(htf_close, 50)
                slow = ema(htf_close, 200 if len(htf_close) > 200 else 100)
                trend = np.where(fast > slow, 1, -1)
                df["HTF_Trend"] = align_htf_trend(df.index, htf_close.index, trend)   # as known at each candle
            else:
                df["HTF_Trend"] = 0  # unavailable -> neutral, not bullish
        except Exception:
            df["HTF_Trend"] = 0  # unavailable -> neutral, not bullish

        df.attrs["is_demo"] = False
        df.attrs["source"] = source
        return df

    def create_validated_demo_data(self, symbol):
        live = self._validate_live_price(symbol) or 1000.0   # demo shape only; frames are flagged is_demo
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

    def get_backtest_frame(self, symbol):
        """BT_LOOKBACK_DAYS of closed 15m candles with indicators, for the pre-trade backtest. Cached for hours
        (history does not change intraday). Kite first; Yahoo only if the data source setting allows it."""
        if not hasattr(self, "_bt_frames"):
            self._bt_frames = {}
        key = (symbol, self._data_mode(), now_indian().date())
        hit = self._bt_frames.get(key)
        if hit and time.time() - hit[0] < hit[2]:
            return hit[1]
        df, source = None, None
        k = self._kite_candles(symbol, "15m", bg.BT_LOOKBACK_DAYS, ttl=6 * 3600)
        if k is not None and len(k) >= 200:
            df, source = k, "kite"
        elif self._data_mode() != "kite":
            y = self._fetch_yf(symbol, "60d", "15m")
            if y is not None and len(y) >= 200:
                y = flatten_yf_columns(y)
                df = y.rename(columns={c: str(c).capitalize() for c in y.columns})[["Open", "High", "Low", "Close", "Volume"]].dropna()
                source = "yahoo"
        frame, ttl = None, 300          # a failed fetch is retried after 5 minutes, not hammered
        if df is not None and len(df) >= 200:
            frame = closed_candles(self._add_indicators(df.copy(), symbol, "15m", source), "15m")
            ttl = 6 * 3600
        if len(self._bt_frames) > 300:
            self._bt_frames.clear()
        self._bt_frames[key] = (time.time(), frame, ttl)
        return frame

    def get_backtest_gate(self, symbol, strategy):
        """bg.GateResult for this stock + strategy. Fail-closed: any error means NOT passed."""
        try:
            return self.backtest_engine.gate(symbol, strategy, self.get_backtest_frame(symbol))
        except Exception as e:
            logger.error(f"backtest gate failed for {symbol}/{strategy}: {e}")
            return bg.GateResult(False, f"backtest error: {type(e).__name__}")

    def get_historical_accuracy(self, symbol, strategy):
        """Measured win rate of this strategy on this stock (60-day replay, after charges and slippage) when the
        backtest gate passes; 0.0 when it does not, so the scanner's win-rate check rejects the signal."""
        res = self.get_backtest_gate(symbol, strategy)
        return res.win_rate if res.passed else 0.0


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
    
    def calculate_optimal_position_size(self, symbol, win_probability, win_loss_ratio, available_capital, price, atr, stop_loss=None, risk_pct=0.005):
        """Legacy helper (the trader sizes with max_quantity)."""
        if stop_loss is not None:
            return self.risk_manager.calculate_risk_based_position_size(
                available_capital, price, stop_loss,
                win_probability=win_probability, win_loss_ratio=win_loss_ratio, risk_pct=risk_pct
            )
        return self.risk_manager.calculate_kelly_position_size(
            win_probability, win_loss_ratio, available_capital, price, atr
        )

    def filter_high_quality_signals(self, signals, require_adx=True, diag=None, rejected=None):
        """Filter signals for high quality"""
        return self.signal_filter.filter_high_quality_signals(signals, self, require_adx=require_adx, diag=diag,
                                                              rejected=rejected)
    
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
    Walk-forward check of each strategy on the candles already fetched for one stock.

    It follows the live paper rules:
      - entry at the close of a signal candle, only inside the 9:30-15:00 window,
      - the same ATR stop and target as a live signal (stop_and_target),
      - the same exits (replay_exits): stop, target, breakeven, trailing, time stop, 15:10 square-off,
      - one position per stock/strategy at a time,
      - a WIN means the result is positive AFTER estimated charges.
    Each candle sees only information that existed when it closed (support/resistance are recomputed per candle;
    the 1h trend is the one already complete at that time).

    Remaining differences from live: exits are checked on 15m candles (live uses 5m), and if one candle touches
    both stop and target the stop is assumed first (conservative). Fills include BT_SLIPPAGE_PCT slippage and
    charges. The quality filter is not applied. History is BT_LOOKBACK_DAYS (60) days; there are NO hard-coded
    prior win rates any more: with too little evidence the gate says no.
    """

    def __init__(self):
        self.gate_cache = {}    # (symbol, strategy, date) -> (computed_at, GateResult, ttl)
        self.gate_log = {}      # (symbol, strategy) -> latest gate result (shown in the Backtest tab)
        self.pool_by = {}       # strategy -> {symbol: (trades, sum of net R)}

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

            if strategy == "EMA_VWAP_Confluence":
                if ema8 > ema21 > ema50 and close > vwap and adx_val > 25 and htf_trend == 1:
                    return "BUY"
            # The three high-accuracy strategies below mirror generate_high_accuracy_signals exactly (same
            # thresholds), so the backtest replays the rule that is actually traded.
            if strategy == "Multi_Confirmation":
                return sr.multi_confirmation_side(ema8, ema21, ema50, close, vwap, rsi_val, vol, vol_avg, adx_val,
                                                  macd_line, macd_signal)
            if strategy == "Enhanced_EMA_VWAP":
                return sr.ema_vwap_side(ema8, ema21, ema50, close, vwap, rsi_val, vol, vol_avg)
            if strategy == "Volume_Breakout":
                if vol_avg and vol > vol_avg * 2.0:
                    if close > resistance and rsi_val < 70:
                        return "BUY"
                    if close < support and rsi_val > 30:
                        return "SELL"
            if strategy == "RSI_MeanReversion":
                if rsi_val < 30 and close > support and rsi_val > 25:
                    return "BUY"
            if strategy == "Bollinger_Reversion" and bb_lower is not None:
                if close <= bb_lower:
                    return "BUY"
            if strategy == "MACD_Momentum":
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
            if strategy == "Support_Resistance_Breakout":
                if vol_avg and vol > vol_avg * 1.5:
                    if close > resistance:
                        return "BUY"
                    if close < support:
                        return "SELL"
            if strategy == "Trend_Reversal":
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

    def _simulate_forward(self, df, times, entry_idx, action, entry_price, atr):
        """Trade a signal on candle `entry_idx` (entry at its close) with the live exit rules.
        Returns dict(net_r, reason, exit_idx, both_touched), or None if it cannot be judged
        (outside the entry window, or the day's candles end before the trade does)."""
        decided = times[entry_idx] + pd.Timedelta(minutes=15)
        if not (TRADE_WINDOW_START <= decided.time() <= TRADE_WINDOW_END):
            return None
        target, stop = stop_and_target(entry_price, action, atr)
        qty = planned_quantity(entry_price, stop, RISK_PER_TRADE)
        if qty < 1:
            return None
        day = times[entry_idx].date()
        later = []
        for j in range(entry_idx + 1, len(df)):
            if times[j].date() != day or times[j].time() >= SQUARE_OFF_TIME:
                break
            later.append(j)
        bars = [(times[j], float(df["Open"].iat[j]), float(df["High"].iat[j]), float(df["Low"].iat[j])) for j in later]
        res = replay_exits(action, entry_price, stop, target, qty, decided, bars, bar_minutes=15)
        if res["exit"] is not None:
            price, reason, _ = res["exit"]
            exit_idx = later[res["bars"] - 1]
        elif later and times[later[-1]].time() >= dt_time(15, 0):
            exit_idx = later[-1]
            price, reason = float(df["Close"].iat[exit_idx]), "EOD_AUTO_CLOSE"
        else:
            return None
        # slippage: the entry fills worse than the signal price, and every exit except a resting target order too
        slip = BT_SLIPPAGE_PCT
        buy = action == "BUY"
        fill_in = entry_price * (1 + slip if buy else 1 - slip)
        fill_out = price if reason == "TARGET" else price * (1 - slip if buy else 1 + slip)
        econ = trade_economics({"action": action, "quantity": qty, "entry_price": fill_in,
                                "initial_stop": stop}, exit_price=fill_out)
        if econ["r"] is None:
            return None
        return {"net_r": econ["r"], "reason": reason, "exit_idx": exit_idx, "both_touched": res["both_touched"],
                "entry_time": times[entry_idx], "net": econ["net"]}

    SR_STRATEGIES = {"RSI_MeanReversion", "RSI_Overbought", "Support_Resistance_Breakout", "Volume_Breakout"}

    def simulate(self, strategy, data):
        """Replay one strategy over the candles with the live entry window, exits, charges and slippage.
        One position at a time. Returns the chronological list of simulated trades."""
        df = data.copy()
        df["Vol_Avg"] = df["Volume"].rolling(20).mean()
        times = _ist_index(df.index)
        needs_sr = strategy in self.SR_STRATEGIES
        results, busy_until, warmup = [], -1, 55     # warm-up lets EMA50/ADX settle
        for i in range(warmup, len(df) - 1):
            if i <= busy_until:
                continue
            decided = times[i] + pd.Timedelta(minutes=15)
            if not (TRADE_WINDOW_START <= decided.time() <= TRADE_WINDOW_END):
                continue
            row = df.iloc[i]
            support, resistance = self._point_in_time_support_resistance(df, i) if needs_sr else (None, None)
            action = self._entry_condition(strategy, row, df["RSI14"].iloc[i - 1], support=support, resistance=resistance)
            if action is None:
                continue
            res = self._simulate_forward(df, times, i, action, float(row["Close"]), row.get("ATR", None))
            if res is None:
                continue
            results.append(res)
            busy_until = res["exit_idx"]
        return results

    def pool_stats(self, strategy, exclude_symbol=None):
        """Evidence for the strategy across all stocks tested so far (other than exclude_symbol)."""
        n = tot = 0
        for sym, (cnt, sum_r) in self.pool_by.get(strategy, {}).items():
            if sym != exclude_symbol:
                n += cnt
                tot += sum_r
        return {"trades": n, "expectancy_r": (tot / n) if n else 0.0}

    def gate(self, symbol, strategy, data):
        """THE pre-trade backtest gate. Returns bg.GateResult; cached per stock + strategy for the day."""
        key = (symbol, strategy, now_indian().date())
        hit = self.gate_cache.get(key)
        if hit and time.time() - hit[0] < hit[2]:
            return hit[1]
        ttl = 6 * 3600
        if data is None or len(data) < 200 or bool(getattr(data, "attrs", {}).get("is_demo", False)):
            res, ttl = bg.GateResult(False, "no real 60-day history available"), 300
        else:
            trades = self.simulate(strategy, data)
            res = bg.evaluate(trades, self.pool_stats(strategy, exclude_symbol=symbol))
            self.pool_by.setdefault(strategy, {})[symbol] = (len(trades), sum(t["net_r"] for t in trades))
        self.gate_cache[key] = (time.time(), res, ttl)
        self.gate_log[(symbol, strategy)] = dict(res.as_dict(), symbol=symbol, strategy=strategy,
                                                 checked=now_indian().strftime("%d %b %H:%M"))
        return res

    def calculate_historical_accuracy(self, symbol, strategy, data):
        """Kept for compatibility: measured win rate if the gate passes, else 0.0 (never a hard-coded prior)."""
        res = self.gate(symbol, strategy, data)
        return res.win_rate if res.passed else 0.0

    def gate_table(self):
        return pd.DataFrame(list(self.gate_log.values()))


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
    out["watch"] = (list(a.get("watch", [])) + list(b.get("watch", [])))[:200]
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
        self.risk_per_trade = RISK_PER_TRADE
        self.daily_loss_limit = DAILY_LOSS_LIMIT
        self.loss_limit_hit = None
        self.unpriced = {}          # symbol -> why it could not be squared off (no real price)
        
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
        self.backtest_engine = self.data_manager.backtest_engine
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

    def entry_block_reason(self):
        """Why NO new auto entry is possible right now (None = entries allowed)."""
        if not in_trading_window() or should_auto_close():      # 9:30 AM - 3:00 PM IST only
            return "outside the 9:30-15:00 entry window"
        why = self.loss_limit_reason()
        if why:
            return why
        if self.auto_trades_count >= MAX_AUTO_TRADES or self.daily_trades >= MAX_DAILY_TRADES:
            return "daily trade cap reached"
        if self.open_count() >= MAX_OPEN_POSITIONS:
            return f"max {MAX_OPEN_POSITIONS} open positions"
        return None

    def can_auto_trade(self):
        """Check if auto trading is allowed"""
        return self.entry_block_reason() is None

    # ------------------------------------------------------------------ today's result and risk
    def todays_closed(self):
        today = now_indian().date()
        return [t for t in self.trade_log if t.get("status") == "CLOSED"
                and t.get("exit_time") is not None and t["exit_time"].date() == today]

    def day_stats(self):
        """Today's result after estimated charges, and what is still at risk."""
        closed = [trade_economics(t) for t in self.todays_closed()]
        stats = {"closed": len(closed), "wins": sum(1 for e in closed if e["net"] > 0),
                 "gross": sum(e["gross"] for e in closed), "charges": sum(e["charges"] for e in closed),
                 "net": sum(e["net"] for e in closed), "r": sum(e["r"] or 0.0 for e in closed),
                 "open_net": 0.0, "open_risk": 0.0, "if_stopped": 0.0}
        for p in self.open_positions():
            last = p.get("current_price") or p["entry_price"]
            now_e = trade_economics(p, exit_price=last)
            stop = p.get("stop_loss") or p["entry_price"]
            stop_e = trade_economics(p, exit_price=stop)
            stats["open_net"] += now_e["net"]
            stats["if_stopped"] += stop_e["net"]
            stats["open_risk"] += max(0.0, -stop_e["net"])
        stats["day_net"] = stats["net"] + stats["open_net"]
        stats["day_if_stopped"] = stats["net"] + stats["if_stopped"]
        stats["loss_used"] = max(0.0, -stats["day_net"])
        return stats

    def loss_limit_reason(self):
        """Once today's net result (closed + open, after charges) reaches the limit, no new trades until tomorrow.
        Open positions keep their own stops."""
        key = (now_indian().date(), self.daily_loss_limit)      # changing the limit in the sidebar re-evaluates it
        if self.loss_limit_hit != key and self.day_stats()["day_net"] <= -self.daily_loss_limit:
            self.loss_limit_hit = key
        if self.loss_limit_hit == key:
            return "daily loss limit reached"
        return None

    def max_quantity(self, action, price, stop):
        """(shares allowed, which limit decided it) for one new position."""
        per_share = abs(price - stop) if stop else 0.0
        if price <= 0 or per_share <= 0:
            return 0, "no valid stop distance"
        unit_cash = price if action == "BUY" else price * 0.2
        limits = {
            f"risk per trade Rs {self.risk_per_trade:,.0f}": int(self.risk_per_trade / per_share + 1e-9),
            f"{int(TRADE_ALLOC * 100)}% of capital per position": int(TRADE_ALLOC * self.initial_capital / price),
            f"gross exposure cap {int(MAX_GROSS_EXPOSURE * 100)}%": self.exposure_room_qty(price),
            "available cash": int(max(self.cash, 0.0) / unit_cash),
        }
        name = min(limits, key=limits.get)
        return max(0, limits[name]), name

    def refresh_signal(self, signal):
        """Re-price a signal just before entry. Returns (reject_reason or None, detail, signal)."""
        price = self._live_close(signal["symbol"])
        if price is None:
            return "no live price to confirm the entry", "", signal
        stop, target = signal.get("stop_loss"), signal.get("target")
        if not stop or not target or abs(signal["entry"] - stop) <= 0:
            return "no valid stop distance", "", signal
        drift = abs(price - signal["entry"]) / abs(signal["entry"] - stop)
        if drift > MAX_ENTRY_DRIFT_R:
            return ("price moved since the scan",
                    f"{drift:.2f}R: {signal['entry']:.2f} -> {price:.2f}", signal)
        shift = price - signal["entry"]
        return None, "", dict(signal, entry=price, current_price=price,
                              stop_loss=round(stop + shift, 2), target=round(target + shift, 2))

    def signal_meta(self, signal):
        meta = {
            "confidence": signal.get("confidence"), "quality_score": signal.get("quality_score"),
            "risk_reward": signal.get("risk_reward"), "signal_score": signal.get("score"),
            "rsi": signal.get("rsi"), "volume_ratio": signal.get("volume_ratio"),
            "data_source": signal.get("data_source"), "universe": st.session_state.get("universe_select"),
            "signal_candle": signal.get("signal_candle"),
        }
        meta.update({k: signal.get(k) for k in CONTEXT_FIELDS})
        return meta

    def execute_signal(self, signal):
        """A 'click to execute' on a scanner signal: fresh price, risk-based size, same limits as auto entries."""
        why, detail, fresh = self.refresh_signal(signal)
        if why:
            self.log_signal(signal, "REJECTED", why, detail)
            return False, f"Not entered: {why} {detail}"
        qty, limit_name = self.max_quantity(fresh["action"], fresh["entry"], fresh["stop_loss"])
        success, msg = (False, f"Blocked: no quantity possible ({limit_name})") if qty < 1 else self.execute_trade(
            symbol=fresh["symbol"], action=fresh["action"], quantity=qty, price=fresh["entry"],
            stop_loss=fresh["stop_loss"], target=fresh["target"], win_probability=fresh.get("win_probability", 0.75),
            strategy=fresh.get("strategy"), is_demo_data=fresh.get("is_demo", False), meta=self.signal_meta(fresh))
        self.log_signal(fresh, "TRADED" if success else "REJECTED", "entered (manual click)" if success else msg, msg)
        return success, msg

    def log_signal(self, signal, status, reason, detail=""):
        self.log_signal_rows([self._signal_row(signal, status, reason, detail)])

    def _signal_row(self, signal, status, reason, detail=""):
        now = now_indian()
        row = {k: signal.get(k) for k in ("symbol", "strategy", "action", "entry", "stop_loss", "target",
                                          "quality_score") + CONTEXT_FIELDS}
        row.update(trade_date=now.strftime("%Y-%m-%d"), status=status, reason=reason, detail=detail,
                   first_time=now.strftime("%H:%M:%S"), last_time=now.strftime("%H:%M:%S"))
        return row

    def log_signal_rows(self, rows):
        try:
            self.data_manager.database.log_signals(rows)
        except Exception as e:
            logger.error(f"signal log failed: {e}")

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
            data = self.data_manager.get_signal_data(symbol)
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
        return stop_and_target(entry_price, action, atr)

    def equity(self):
        total = float(self.cash)
        for symbol, pos in self.positions.items():
            if pos.get("status") == "OPEN":
                price = self._live_close(symbol) or pos.get("current_price") or pos["entry_price"]
                if pos.get("action") == "SELL":
                    # short: cash only had the margin deducted, so equity = margin + unrealised P&L
                    total += pos.get("margin_used", 0.0) + (pos["entry_price"] - price) * pos["quantity"]
                else:
                    total += pos["quantity"] * price
        return total

    def execute_trade(self, symbol, action, quantity, price, stop_loss=None, target=None, win_probability=0.75, auto_trade=False, strategy=None, is_demo_data=False, meta=None):
        """Open a paper position. Every entry (auto or manual) passes through the same limits here;
        a quantity above a limit is REDUCED to it."""
        # SAFETY: never trade on synthetic/demo price data (randomly generated, only so the UI has something to show)
        if is_demo_data:
            return False, "Blocked: underlying data is synthetic/demo (live feed unavailable) — no trade placed"
        # PRE-TRADE BACKTEST GATE: a strategy trades a stock only if its 60-day replay on that stock shows a
        # positive edge after charges and slippage. Fail-closed. ("Manual" has no strategy to replay.)
        if strategy and strategy != "Manual":
            gate = self.data_manager.get_backtest_gate(symbol, strategy)
            if not gate.passed:
                return False, f"Blocked by backtest gate: {gate.reason}"

        self.reset_daily_counts()
        if symbol in self.positions:
            return False, f"{symbol} already has an open position"
        if not price or price <= 0 or action not in ("BUY", "SELL"):
            return False, "Invalid price or side"
        if should_auto_close() or not in_trading_window():
            return False, "New entries are allowed only 09:30 - 15:00 IST on market days"
        why = self.loss_limit_reason()
        if why:
            return False, f"Blocked: {why}"
        if self.daily_trades >= MAX_DAILY_TRADES:
            return False, "Daily trade limit reached"
        if self.stock_trades >= MAX_STOCK_TRADES:
            return False, "Stock trade limit reached"
        if auto_trade and self.auto_trades_count >= MAX_AUTO_TRADES:
            return False, "Auto trade limit reached"
        why = self.entry_limit_reason({"action": action, "strategy": None if strategy == "Manual" else strategy})
        if why:
            return False, f"Blocked: {why}"
        if not stop_loss or (action == "BUY" and stop_loss >= price) or (action == "SELL" and stop_loss <= price):
            return False, "Blocked: a stop-loss on the losing side of the entry is required"

        allowed, limit_name = self.max_quantity(action, float(price), float(stop_loss))
        requested = int(quantity)
        quantity = min(requested, allowed)
        if quantity < 1:
            return False, f"Blocked: no quantity possible ({limit_name})"
        trade_value = float(quantity) * float(price)
        meta = dict(meta or {})
        meta["cost_risk_pct"] = round(100 * estimate_charges(action, quantity, price, price)
                                      / (quantity * abs(price - stop_loss)), 1)

        trade_id = f"TRADE_{symbol}_{len(self.trade_log)}_{int(time.time())}"
        record = {
            "trade_id": trade_id, 
            "symbol": symbol, 
            "action": action, 
            "quantity": int(quantity),
            "entry_price": float(price), 
            "stop_loss": float(stop_loss) if stop_loss else None,
            "target": float(target) if target else None,
            "initial_stop": float(stop_loss),
            "orig_stop": float(stop_loss),
            "timestamp": now_indian(),
            "status": "OPEN", 
            "current_pnl": 0.0, 
            "current_price": float(price),
            "win_probability": float(win_probability), 
            "closed_pnl": 0.0,
            "entry_time": now_indian().strftime("%H:%M:%S"),
            "auto_trade": auto_trade,
            "strategy": strategy,
            "meta": meta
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

        note = f" | qty reduced from {requested}: {limit_name}" if quantity < requested else ""
        return True, f"{'[AUTO] ' if auto_trade else ''}{action} {int(quantity)} {symbol} @ ₹{price:.2f} | Strategy: {strategy}{note}"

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
            
            # Strategy 1: Multi-Confirmation Ultra (BUY and its mirrored SELL: see strategy_rules.py)
            action = sr.multi_confirmation_side(ema8, ema21, ema50, current_price, vwap, rsi_val, volume, volume_avg,
                                                adx_val, macd_line, macd_signal)
            if action:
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
                        "volume_ratio": volume / volume_avg if volume_avg > 0 else 1.0,
                        "reason": "Multi-timeframe confirmation with volume"
                    })
            
            # Strategy 2: Enhanced EMA-VWAP: BUY needs ema8 > ema21 > ema50, SELL needs ema8 < ema21 < ema50 (strategy_rules.py).
            # It used to require ema8 > ema21 and then SELL whenever ema21 <= ema50, i.e. a SELL with the fast EMA above the slow one.
            action = sr.ema_vwap_side(ema8, ema21, ema50, current_price, vwap, rsi_val, volume, volume_avg)
            if action:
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
                        "volume_ratio": volume / volume_avg if volume_avg > 0 else 1.0,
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
        for symbol, pos in list(self.positions.items()):
            if pos.get("status") != "OPEN":
                continue
            try:
                ts = pos.get("timestamp")
                if should_auto_close() or (ts is not None and ts.date() < today):
                    self._settle_position(symbol, pos)     # square-off, or left open from an earlier day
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
            except Exception as e:
                logger.error(f"position update failed for {symbol}: {e}")
                continue

    def _manage_position(self, pos, data, last_price):
        """Apply the shared exit rules (replay_exits) to the 5m bars since entry.
        Returns (exit_price, reason, exit_time) or None. The replay always starts from the ORIGINAL stop
        (pos['orig_stop']), so it gives the same answer on every refresh and after a page reload.
        pos['stop_loss'] is kept equal to the current (possibly moved) stop."""
        action, entry = pos["action"], float(pos["entry_price"])
        orig = pos.get("orig_stop") or pos.get("initial_stop") or pos.get("stop_loss")
        pos["orig_stop"] = orig
        tg = pos.get("target")
        ts = pos.get("timestamp")
        cmp_ts = pd.Timestamp(ts) if ts is not None else None
        if cmp_ts is not None and getattr(data.index, "tz", None) is None and cmp_ts.tzinfo:
            cmp_ts = cmp_ts.tz_localize(None)
        bars = data[data.index > cmp_ts] if cmp_ts is not None else data.iloc[0:0]
        rows = ((self._to_ist(r.Index), float(r.Open), float(r.High), float(r.Low)) for r in bars.itertuples())
        res = replay_exits(action, entry, orig, tg, int(pos["quantity"]), ts, rows, bar_minutes=5, now=now_indian())
        if res["stop"] is not None:
            pos["stop_loss"] = res["stop"]
        pos["best_move_r"] = res["best_r"]
        if res["exit"] is not None:
            return res["exit"]
        # no complete bar after entry yet (or stale data): fall back to the last price
        if not len(bars):
            buy, stop = action == "BUY", pos.get("stop_loss")
            if stop is not None and ((buy and last_price <= stop) or (not buy and last_price >= stop)):
                return last_price, "STOP_LOSS", None
            if tg is not None and ((buy and last_price >= tg) or (not buy and last_price <= tg)):
                return tg, "TARGET", None
        return None

    def _day_candles(self, symbol, day):
        """That day's real candles that started before the square-off time: 5m if available, else 15m."""
        best = None
        for interval in ("5m", "15m"):
            d = self.data_manager.get_stock_data(symbol, interval)
            if d is None or len(d) == 0 or bool(getattr(d, "attrs", {}).get("is_demo", False)):
                continue
            times = [self._to_ist(i) for i in d.index]
            bars = d[np.array([t.date() == day and t.time() < SQUARE_OFF_TIME for t in times])]
            if len(bars):
                if self._to_ist(bars.index[-1]).time() >= dt_time(15, 0):
                    return bars
                best = best if best is not None else bars
        return best

    def _settle_position(self, symbol, pos):
        """Square off an intraday position from that day's real candles: first apply any stop / target / time stop
        that happened, otherwise exit at the last price before 15:10. A price is never invented: with no usable
        candles the position stays open and is flagged on the dashboard."""
        ts = pos.get("timestamp") or now_indian()
        day = ts.date()
        bars = self._day_candles(symbol, day)
        if bars is None:
            self.unpriced[symbol] = f"no real candles for {day:%d %b}"
            return False
        last = float(bars["Close"].iloc[-1])
        hit = self._manage_position(pos, bars, last)
        if hit is not None and hit[2] is not None:
            price, reason, when = hit
        elif self._to_ist(bars.index[-1]).time() >= dt_time(15, 0):
            price, reason = last, "EOD_AUTO_CLOSE"
            if day < now_indian().date():
                reason = "EOD_AUTO_CLOSE (app was closed)"
            when = max(ts, IND_TZ.localize(datetime.combine(day, SQUARE_OFF_TIME)))
        else:
            self.unpriced[symbol] = f"candles for {day:%d %b} stop at {self._to_ist(bars.index[-1]):%H:%M}"
            return False
        return self.close_position(symbol, exit_price=price, reason=reason, exit_time=when)[0]

    def auto_close_all_positions(self):
        for sym, pos in list(self.positions.items()):
            self._settle_position(sym, pos)

    def close_position(self, symbol, exit_price=None, reason="MANUAL", exit_time=None):
        if symbol not in self.positions:
            return False, "Position not found"
        pos = self.positions[symbol]
        if exit_price is None:
            exit_price = self._live_close(symbol)
            if exit_price is None:
                return False, f"No real price for {symbol}: position kept open"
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
        econ = trade_economics(pos)
        pos["charges"] = round(econ["charges"], 2)

        strategy = pos.get("strategy")
        if strategy and strategy in self.strategy_performance:
            if econ["net"] > 0:
                self.strategy_performance[strategy]["wins"] += 1
            self.strategy_performance[strategy]["pnl"] += econ["net"]

        # Persist the result (updates the row that was written when the trade opened)
        try:
            self._save_trade(pos, status="CLOSED", exit_price=exit_price, pnl=pnl, exit_time=exit_dt, exit_reason=reason)
        except Exception as e:
            logger.error(f"Failed to update trade in database: {e}")

        self.positions.pop(symbol, None)
        self.unpriced.pop(symbol, None)
        return True, (f"Closed {symbol} @ ₹{exit_price:.2f} | Net P&L: ₹{econ['net']:+.2f} "
                      f"(gross ₹{pnl:+.2f}, charges ₹{econ['charges']:.2f}) ({reason})")

    # ------------------------------------------------------------------ persistence helpers
    def _save_trade(self, pos, status="OPEN", exit_price=None, pnl=None, exit_time=None, exit_reason=None):
        db = self.data_manager.database
        if not db.connected:
            return False
        m = pos.get("meta") or {}
        ts = pos.get("timestamp")
        row = {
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
            "initial_stop": pos.get("initial_stop"), "charges": pos.get("charges"),
            "signal_candle": m.get("signal_candle"),
        }
        row.update({k: m.get(k) for k in CONTEXT_FIELDS})
        return db.upsert_trade(row)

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
            for k in ("data_source", "universe", "signal_candle", "prev_day_zone"):
                v = r.get(k)
                rec["meta"][k] = v if isinstance(v, str) else None
            for k in ("rel_strength", "tod_volume", "cost_risk_pct", "india_vix"):
                rec["meta"][k] = _f(r.get(k))
            rec["initial_stop"] = _f(r.get("initial_stop"))
            if rec["initial_stop"]:
                rec["orig_stop"] = rec["initial_stop"]
            rec["charges"] = _f(r.get("charges"))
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
                    net = trade_economics(rec)["net"]
                    sp["pnl"] += net
                    if net > 0:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                        if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
                    if historical_accuracy >= MIN_HIST_WINRATE or SURFACE_UNPROVEN_SIGNALS:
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
        """If the RSI of the last CLOSED 15m candle is below RSI_OVERSOLD_LEVEL / above RSI_OVERBOUGHT_LEVEL, add or update today's entry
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
        price = float(data.attrs.get("last_price") or data["Close"].iloc[-1])    # latest price when seen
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
        nifty = self.data_manager.get_index_snapshot("^NSEI") or {}
        vix = (self.data_manager.get_index_snapshot("^INDIAVIX") or {}).get("last")
        vix = round(vix, 2) if vix else None
        rejected_rows = []          # saved to the signal log at the end of the pass
        latest_candle = None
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
                
                # Closed 15m candles only (attrs["last_price"] holds the latest price)
                data = self.data_manager.get_signal_data(symbol)
                if data is None or len(data) < 30:
                    diag["no/short data"] += 1
                    continue
                if bool(getattr(data, "attrs", {}).get("is_demo", False)):
                    # synthetic placeholder data: random prices -> fake signals. Skip the stock entirely.
                    diag["skipped: no live data"] += 1
                    failed_symbols.append(symbol)
                    continue
                candle_time = data.attrs.get("candle_time")
                if candle_time is not None:
                    age = (now_indian() - candle_time).total_seconds() / 60 - 15
                    if market_open() and age > MAX_CANDLE_AGE_MIN:
                        diag["skipped: stale candles"] += 1
                        failed_symbols.append(symbol)
                        continue
                    latest_candle = max(latest_candle or candle_time, candle_time)
                diag["symbols scanned"] += 1
                diag[f"data source: {getattr(data, 'attrs', {}).get('source', '?')}"] += 1

                # RSI extremes are logged for EVERY scanned stock (whether or not it produces a trade signal)
                try:
                    if self.record_rsi_extreme(symbol, data):
                        diag["RSI extremes logged"] += 1
                except Exception as _re:
                    logger.error(f"RSI extreme logging failed for {symbol}: {_re}")
                
                found = []
                # Generate high accuracy signals when enabled
                if use_high_accuracy:
                    found.extend(self.generate_high_accuracy_signals(symbol, data))

                # Generate standard strategy signals
                found.extend(self.generate_strategy_signals(symbol, data))

                # Strategies decided on the closed candle; the entry is the latest price (same stop/target distance)
                last_price = float(data.attrs.get("last_price") or data["Close"].iloc[-1])
                for s in found:
                    candle_close = s["entry"]
                    distance = abs(candle_close - s["stop_loss"])
                    drift = abs(last_price - candle_close) / distance if distance > 0 else 0.0
                    shift = last_price - candle_close
                    s.update(entry=last_price, current_price=last_price, signal_close=candle_close,
                             stop_loss=round(s["stop_loss"] + shift, 2), target=round(s["target"] + shift, 2),
                             signal_candle=None if candle_time is None else candle_time.strftime("%Y-%m-%d %H:%M"))
                    s.update(signal_context(s, data, nifty.get("change_pct"), vix, self.risk_per_trade))
                    if drift > MAX_SIGNAL_DRIFT_R:
                        diag["price already moved from signal candle"] += 1
                        rejected_rows.append(self._signal_row(
                            s, "REJECTED", "price already moved from the signal candle",
                            f"{drift:.2f}R: candle close {candle_close:.2f}, now {last_price:.2f}"))
                    else:
                        signals.append(s)
                    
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
        kept = []
        for s in signals:
            if s.get("confidence", 0) >= min_confidence and s.get("score", 0) >= min_score:
                kept.append(s)
            else:
                rejected_rows.append(self._signal_row(s, "REJECTED", "below minimum confidence / score"))
        signals = kept
        diag["after min confidence/score"] = len(signals)

        # Pre-trade backtest gate: replay each surviving signal's strategy on that stock's last 60 days
        validated, unproven = [], []
        for s in signals:
            g = self.data_manager.get_backtest_gate(s["symbol"], s.get("strategy"))
            if g.passed:
                s["bt_trades"], s["bt_win_pct"] = g.trades, round(g.win_rate * 100)
                s["bt_expectancy_r"], s["bt_pf"] = round(g.expectancy_r, 2), round(min(g.profit_factor, 99.0), 2)
                validated.append(s)
            else:
                diag["blocked by backtest gate"] += 1
                reject_reasons[f"backtest gate: {g.reason.split(' (')[0].split(' is ')[0]}"] += 1
                rejected_rows.append(self._signal_row(s, "REJECTED", f"backtest gate: {g.reason}"))
                if getattr(g, "insufficient", False):
                    # too few simulated trades to judge: NOT a bad edge. Shown on the watchlist, never traded.
                    s["bt_trades"], s["bt_reason"] = g.trades, g.reason
                    unproven.append(s)
        signals = validated
        diag["after backtest gate"] = len(signals)
        
        # Apply high-quality filtering (sidebar toggles are now actually wired in)
        if len(signals) > 0 and apply_filter:
            dropped = []
            filtered_signals = self.data_manager.filter_high_quality_signals(signals, require_adx=require_adx,
                                                                             diag=reject_reasons, rejected=dropped)
            rejected_rows.extend(self._signal_row(s, "REJECTED", f"quality filter: {why}") for s, why in dropped)
            st.info(f"📊 Filtered {len(signals)} → {len(filtered_signals)} high-quality signals")
            signals = filtered_signals
        diag["final signals"] = len(signals)

        # Grades (A / B / WATCH) for the tradable list; WATCH-grade and unproven signals are never auto-executed
        for s in signals:
            if s.get("grade") is None:
                s["grade"] = sr.grade_signal(s.get("quality_score"))
            diag[f"grade {s['grade']}" if s.get("grade") else "no grade (quality below 50)"] += 1

        # Watchlist: the strategy fired and passed the quality rules but there is not enough backtest history to judge it
        watch = []
        if unproven:
            if apply_filter:
                unproven = self.data_manager.filter_high_quality_signals(unproven, require_adx=require_adx, diag=None, rejected=None)
            for s in unproven:
                watch.append({"Symbol": s["symbol"].replace(".NS", ""), "Action": s["action"],
                              "Strategy": s.get("strategy_name") or s.get("strategy"), "Entry": round(float(s["entry"]), 2),
                              "Target": round(float(s["target"]), 2), "Stop": round(float(s["stop_loss"]), 2),
                              "R:R": round(float(s.get("risk_reward", 0)), 2), "Quality": s.get("quality_score"),
                              "Evidence": s.get("bt_reason", "")})
        diag["watchlist: not enough backtest evidence"] = len(watch)
        self.log_signal_rows(rejected_rows)
        km = self.data_manager.kite_manager
        failed_detail = []
        for sym in failed_symbols[:12]:
            if km.is_authenticated and km.get_instrument_token(sym) is None:
                failed_detail.append(f"{sym} (not listed on Kite - ticker may be renamed)")
            else:
                failed_detail.append(sym)
        self.last_scan_diag = {
            "funnel": dict(diag), "rejections": dict(reject_reasons), "watch": watch,
            "failed_symbols": failed_detail,
            "scan_errors": scan_errors,
            "kite_status": ("connected" if km.is_authenticated else "NOT connected") +
                           (f" | last error: {km.last_error[:150]}" if km.last_error else ""),
            "kite_calls": {k: v - _stats0.get(k, 0) for k, v in km.stats.items() if v - _stats0.get(k, 0) > 0},
            "kite_error_samples": list(km.error_samples),
            "yahoo_ok": bool(YF_LIVE_DATA_OK),
            "data_mode": self.data_manager._data_mode(),
            "latest_candle": None if latest_candle is None else latest_candle.strftime("%d %b %H:%M"),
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

        eligible = [x for x in signals if (x.get("quality_score") or 0) >= min_quality]
        eligible.sort(key=lambda x: ((x.get("quality_score") or 0), (x.get("confidence") or 0), (x.get("score") or 0)), reverse=True)
        below = [x for x in signals if (x.get("quality_score") or 0) < min_quality]
        log_rows = [self._signal_row(x, "REJECTED", f"quality below {min_quality}") for x in below]

        blocked = self.entry_block_reason()
        if blocked:
            log_rows += [self._signal_row(x, "REJECTED", blocked) for x in eligible]
            self.log_signal_rows(log_rows)
            st.warning(f"⚠️ No new entries: {blocked}")
            return executed

        st.info(f"🚀 Auto-execution: {len(eligible)} of {len(signals)} signals meet quality ≥ {min_quality}"
                f"{f' ({len(below)} below the gate were ignored)' if below else ''}. Placing the best first.")

        new_scan = {"total": 0, "BUY": 0, "SELL": 0}
        held_back = {}

        def hold(signal, reason, detail=""):
            held_back[reason] = held_back.get(reason, 0) + 1
            log_rows.append(self._signal_row(signal, "REJECTED", reason, detail))

        for signal in eligible:
            blocked = self.entry_block_reason()
            if blocked:
                hold(signal, blocked)
                continue
            if signal["symbol"] in self.positions:
                hold(signal, "already holding this stock")
                continue
            why = self.entry_limit_reason(signal, new_scan)
            if why:
                hold(signal, why)
                continue
            if signal.get("is_demo"):
                hold(signal, "synthetic/demo data (live feed unavailable)")
                continue
            # a full scan takes minutes: confirm the price again before entering
            why, detail, fresh = self.refresh_signal(signal)
            if why:
                hold(signal, why, detail)
                continue
            planned = planned_quantity(fresh["entry"], fresh["stop_loss"], self.risk_per_trade, self.initial_capital)
            qty, limit_name = self.max_quantity(fresh["action"], fresh["entry"], fresh["stop_loss"])
            if qty < 1 or qty < int(planned * MIN_SIZE_FRACTION):
                hold(fresh, f"not enough room: {limit_name}", f"allowed {qty} of planned {planned}")
                continue
            success, msg = self.execute_trade(
                symbol=fresh["symbol"], action=fresh["action"], quantity=qty, price=fresh["entry"],
                stop_loss=fresh.get("stop_loss"), target=fresh.get("target"),
                win_probability=fresh.get("win_probability", 0.75), auto_trade=True,
                strategy=fresh.get("strategy"), is_demo_data=fresh.get("is_demo", False), meta=self.signal_meta(fresh))
            if success:
                executed.append(msg)
                new_scan["total"] += 1
                new_scan[fresh["action"]] = new_scan.get(fresh["action"], 0) + 1
                log_rows.append(self._signal_row(fresh, "TRADED", "entered", msg))
                st.toast(f"✅ Auto-executed: {msg}", icon="🚀")
            else:
                hold(fresh, msg)

        self.log_signal_rows(log_rows)
        if held_back:
            st.caption("Not entered: " + "; ".join(f"{k} ({v})" for k, v in held_back.items()))
        self.last_auto_execution_time = time.time()
        return executed

TERMINAL_CSS = """
<style>
.term{--bg:#10141b;--head:#161c26;--line:#28303d;--ink:#e6e9ee;--mute:#93a0b4;--up:#4cc95a;--dn:#ff7b7c;--warn:#fbb315;--accent:#6aabf1;
  color:var(--ink);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace;font-variant-numeric:tabular-nums;}
.term .up{color:var(--up)} .term .dn{color:var(--dn)} .term .warn{color:var(--warn)} .term .mute{color:var(--mute)}
.t-strip{display:flex;flex-wrap:wrap;background:#0b0e13;border:1px solid var(--line);border-radius:6px;margin-bottom:6px}
.t-strip>div{padding:6px 10px;border-right:1px solid var(--line);flex:1 0 auto}
.t-strip>div.brand{color:var(--warn);font-weight:700;letter-spacing:1px;display:flex;align-items:center}
.t-k{font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute)}
.t-v{font-size:14px;font-weight:600;white-space:nowrap}
.t-tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-bottom:8px}
@media (min-width:1500px){.t-tiles{grid-template-columns:repeat(8,minmax(0,1fr))}}
@media (max-width:700px){.t-tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
.t-tile{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px 12px}
.t-tile .big{font-size:22px;font-weight:700;line-height:1.35}
.t-tile .sub{font-size:11px;color:var(--mute)}
.t-panel{background:var(--bg);border:1px solid var(--line);border-radius:6px;margin-bottom:8px;overflow:hidden}
.t-head{background:var(--head);border-bottom:1px solid var(--line);padding:5px 12px;font-size:11px;font-weight:700;letter-spacing:.1em;
  text-transform:uppercase;color:var(--accent);display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
.t-head span{color:var(--mute);font-weight:400;letter-spacing:0;text-transform:none}
.t-scroll{overflow:auto;max-height:460px}
.term table{width:100%;border-collapse:collapse;font-size:12px;margin:0}
.term th{position:sticky;top:0;background:var(--bg);color:var(--mute);font-weight:500;text-align:left;padding:5px 10px;
  border:0;border-bottom:1px solid var(--line);white-space:nowrap}
.term td{padding:4px 10px;border:0;border-bottom:1px solid #1c232e;white-space:nowrap;text-align:left}
.term th.n,.term td.n{text-align:right}
.term table.wrap td,.term table.wrap th{white-space:normal}
.term table.wrap td.n{white-space:nowrap}
@media (max-width:700px){.term table.wrap td.n{white-space:normal}}
.term tr:hover td{background:#18202b}
.t-empty{padding:10px 12px;font-size:12px;color:var(--mute)}
.t-meter{height:8px;background:#222a36;border-radius:4px;overflow:hidden;margin:2px 12px 8px}
.t-meter i{display:block;height:100%}
.t-alert{border:1px solid var(--line);border-left:4px solid var(--warn);background:var(--bg);border-radius:4px;padding:7px 12px;
  margin-bottom:6px;font-size:12px}
.t-alert.bad{border-left-color:#dc3c3d}
</style>
"""


def _esc(v):
    return html.escape(str(v))


def _blank(v):
    return v is None or (isinstance(v, float) and v != v)


def _money(v, signed=True):
    if _blank(v):
        return "-"
    sign = ("+" if v > 0.5 else "−" if v < -0.5 else "") if signed else ("−" if v < -0.5 else "")
    return f"{sign}₹{abs(v):,.0f}"


def _val(v, spec="{:.2f}"):
    return "-" if _blank(v) else spec.format(v)


def _tone(v):
    if _blank(v) or abs(v) < 1e-9:
        return ""
    return "up" if v > 0 else "dn"


def term_table(headers, rows, empty="Nothing yet.", wrap=False):
    """headers: labels, a leading '>' right-aligns the column. rows: lists of text or (text, tone)."""
    if not rows:
        return f"<div class='t-empty'>{_esc(empty)}</div>"
    numeric = [h.startswith(">") for h in headers]
    head = "".join(f"<th class='{'n' if n else ''}'>{_esc(h.lstrip('>'))}</th>" for h, n in zip(headers, numeric))
    body = []
    for row in rows:
        cells = []
        for value, n in zip(row, numeric):
            text_, tone = value if isinstance(value, tuple) else (value, "")
            cls = " ".join(c for c in ("n" if n else "", tone) if c)
            cells.append(f"<td class='{cls}'>{_esc(text_)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    css = " class='wrap'" if wrap else ""
    return f"<div class='t-scroll'><table{css}><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def term_panel(title, body, note=""):
    return (f"<div class='term'><div class='t-panel'><div class='t-head'>{_esc(title)}<span>{_esc(note)}</span></div>"
            f"{body}</div></div>")


def _term_html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def closed_trades_frame(trades):
    """Closed trades with results after estimated charges (input: trade dicts from the trader or the journal)."""
    rows = []
    for t in trades:
        if str(t.get("status", "")).upper() != "CLOSED":
            continue
        e = trade_economics(t)
        m = t.get("meta") or t
        entry_time, exit_time = t.get("timestamp"), t.get("exit_time")
        rows.append({
            "symbol": str(t.get("symbol", "")).replace(".NS", ""), "action": t.get("action"),
            "qty": t.get("quantity"), "entry": t.get("entry_price"), "exit": t.get("exit_price"),
            "entry_time": entry_time, "exit_time": exit_time,
            "date": None if exit_time is None else exit_time.date(),
            "hour": "-" if entry_time is None else f"{entry_time.hour:02d}:00",
            "strategy": t.get("strategy") or "Manual", "exit_reason": t.get("exit_reason") or "n/a",
            "gross": e["gross"], "charges": e["charges"], "net": e["net"], "risk": e["risk"], "r": e["r"],
            "held": None if entry_time is None or exit_time is None else (exit_time - entry_time).total_seconds() / 60,
            **{k: m.get(k) for k in CONTEXT_FIELDS},
        })
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.sort_values("exit_time", na_position="first").reset_index(drop=True)
    return frame


def breakdown(frame, key):
    if frame is None or not len(frame):
        return []
    rows = []
    for name, g in frame.groupby(key):
        rows.append({"name": name, "trades": len(g), "wins": int((g["net"] > 0).sum()), "gross": g["gross"].sum(),
                     "charges": g["charges"].sum(), "net": g["net"].sum(), "r": g["r"].sum(min_count=1),
                     "avg_r": g["r"].mean()})
    return sorted(rows, key=lambda x: -x["net"])


def max_drawdown(net_values):
    """Largest fall of cumulative net P&L from its highest point (starting from zero)."""
    peak = running = worst = 0.0
    for v in net_values:
        running += v
        peak = max(peak, running)
        worst = min(worst, running - peak)
    return worst


def _breakdown_panel(title, frame, key, label):
    rows = [[b["name"], str(b["trades"]), f"{b['wins']}/{b['trades']}", (_money(b["gross"]), _tone(b["gross"])),
             _money(b["charges"], signed=False), (_money(b["net"]), _tone(b["net"])),
             (_val(b["r"], "{:+.2f}"), _tone(b["r"])), (_val(b["avg_r"], "{:+.2f}"), _tone(b["avg_r"]))]
            for b in breakdown(frame, key)]
    _term_html(term_panel(title, term_table([label, ">Trades", ">Net wins", ">Gross", ">Charges", ">Net", ">Net R", ">Avg R"], rows,
                                       "No closed trades in this period.")))


def filter_lab_rows(frame):
    """Record-only measurements split into buckets, to see (later, with enough trades) which ones matter."""
    if frame is None or not len(frame):
        return []
    f = frame.copy()
    direction = np.where(f["action"] == "BUY", 1.0, -1.0)
    rs = pd.to_numeric(f["rel_strength"], errors="coerce") * direction
    num = {k: pd.to_numeric(f[k], errors="coerce") for k in ("tod_volume", "cost_risk_pct", "india_vix")}

    def cut(values, edges, labels):
        return pd.cut(values, [-np.inf] + edges + [np.inf], labels=labels, right=False).astype(object)

    zone = f["prev_day_zone"].where(f["prev_day_zone"].isna(), f["action"].astype(str) + " " + f["prev_day_zone"].astype(str))
    groups = [
        ("Strength vs Nifty (in trade direction)", cut(rs, [-0.5, 0.5], ["against by 0.5%+", "within 0.5%", "with by 0.5%+"])),
        ("Previous day's levels", zone),
        ("Volume vs same time of day", cut(num["tod_volume"], [1.0, 2.0], ["below 1x", "1x to 2x", "2x or more"])),
        ("Charges as share of risk", cut(num["cost_risk_pct"], [10, 15], ["under 10%", "10% to 15%", "15% or more"])),
        ("India VIX", cut(num["india_vix"], [12, 16], ["under 12", "12 to 16", "16 or more"])),
    ]
    out = []
    for title, bucket in groups:
        for name, g in f.assign(bucket=bucket).dropna(subset=["bucket"]).groupby("bucket"):
            out.append({"measure": title, "bucket": name, "trades": len(g), "win": (g["net"] > 0).mean(),
                        "net": g["net"].sum(), "avg_r": g["r"].mean()})
    return out


def render_status_strip(trader):
    dm = trader.data_manager
    now = now_indian()
    items = []
    for label, symbol in (("NIFTY 50", "^NSEI"), ("BANK NIFTY", "^NSEBANK"), ("INDIA VIX", "^INDIAVIX")):
        snap = dm.get_index_snapshot(symbol)
        if snap:
            chg = snap["change_pct"]
            old = "" if snap["date"] == now.date() else f" ({snap['date']:%d %b})"
            value = f"{snap['last']:,.2f}"
            extra = "" if chg is None else f" <span class='{_tone(chg)}'>{chg:+.2f}%</span>"
            items.append((label + old, value + extra))
        else:
            items.append((label, "<span class='mute'>no data</span>"))
    is_open = market_open() and now.weekday() < 5
    items.append(("Market", "<span class='up'>OPEN</span>" if is_open else "<span class='mute'>CLOSED</span>"))
    why = trader.entry_block_reason()
    if not trader.auto_execution:
        items.append(("Auto entries", "<span class='mute'>OFF</span>"))
    elif why:
        items.append(("Auto entries", f"<span class='warn'>PAUSED: {_esc(why)}</span>"))
    else:
        items.append(("Auto entries", "<span class='up'>READY</span>"))
    km = dm.kite_manager
    mode = dm._data_mode()
    if km.is_authenticated and mode != "yahoo":
        feed = "<span class='up'>KITE</span>"
    elif mode == "kite":
        feed = "<span class='dn'>KITE NOT LOGGED IN</span>"
    else:
        feed = "<span class='warn'>YAHOO</span>"
    items.append(("Feed", feed))
    items.append(("Regime", _esc(dm.get_market_regime())))
    items.append(("IST", now.strftime("%d %b %H:%M:%S")))
    cells = "".join(f"<div><div class='t-k'>{_esc(k)}</div><div class='t-v'>{v}</div></div>" for k, v in items)
    _term_html(f"<div class='term'><div class='t-strip'><div class='brand'>RANTV TERMINAL · PAPER</div>{cells}</div></div>")


def _alert(text_, bad=False):
    _term_html(f"<div class='term'><div class='t-alert{' bad' if bad else ''}'>{_esc(text_)}</div></div>")


def render_terminal_dashboard(trader):
    stats = trader.day_stats()
    open_pos = trader.open_positions()
    db = trader.data_manager.database
    now = now_indian()
    today = now.strftime("%Y-%m-%d")

    # ---------------- alerts
    if trader.loss_limit_reason():
        _alert(f"DAILY LOSS LIMIT REACHED ({_money(-trader.daily_loss_limit)}). No new trades today; open positions keep their stops.", True)
    elif open_pos and stats["day_if_stopped"] <= -trader.daily_loss_limit:
        _alert(f"If every open stop is hit, today's result would be {_money(stats['day_if_stopped'])}, past the daily loss limit.")
    if trader.unpriced:
        _alert("Could not square off (no real price): " +
               "; ".join(f"{s.replace('.NS', '')}: {why}" for s, why in trader.unpriced.items()) +
               ". These stay open until data is available, or enter the exit price below.", True)
        for symbol in list(trader.unpriced):
            if symbol not in trader.positions:
                trader.unpriced.pop(symbol, None)
                continue
            c1, c2 = st.columns([3, 1])
            price = c1.number_input(f"Exit price for {symbol.replace('.NS', '')} (from your broker chart)", min_value=0.0,
                                    value=0.0, step=0.05, key=f"unpriced_{symbol}")
            if c2.button("Close at this price", key=f"unpriced_btn_{symbol}") and price > 0:
                opened = trader.positions[symbol]["timestamp"]
                when = IND_TZ.localize(datetime.combine(opened.date(), SQUARE_OFF_TIME))
                trader.close_position(symbol, exit_price=price, reason="MANUAL_PRICE", exit_time=max(opened, when))
                st.rerun()

    # ---------------- today's numbers
    n = stats["closed"]
    tiles = [
        ("Day net (incl. open)", _money(stats["day_net"]), "after estimated charges", _tone(stats["day_net"])),
        ("Realised net", _money(stats["net"]), f"{n} closed", _tone(stats["net"])),
        ("Gross", _money(stats["gross"]), "before charges", _tone(stats["gross"])),
        ("Charges (est.)", _money(stats["charges"], signed=False), f"{_money(stats['charges'] / n if n else 0, False)} per trade", ""),
        ("Result in R (net)", f"{stats['r']:+.2f}R", f"{stats['r'] / n:+.2f}R per trade" if n else "no closed trades", _tone(stats["r"])),
        ("Net wins", f"{stats['wins']}/{n}", f"{stats['wins'] / n:.0%}" if n else "-", ""),
        ("Trades today", f"{trader.daily_trades}/{MAX_DAILY_TRADES}", f"{trader.auto_trades_count} automatic", ""),
        ("Open now", f"{len(open_pos)}/{MAX_OPEN_POSITIONS}", f"open net {_money(stats['open_net'])}", _tone(stats["open_net"])),
    ]
    _term_html("<div class='term'><div class='t-tiles'>" + "".join(
        f"<div class='t-tile'><div class='t-k'>{_esc(k)}</div><div class='big {tone}'>{_esc(v)}</div>"
        f"<div class='sub'>{_esc(s)}</div></div>" for k, v, s, tone in tiles) + "</div></div>")

    # ---------------- risk and data health
    left, right = st.columns(2)
    with left:
        used = stats["loss_used"] / trader.daily_loss_limit if trader.daily_loss_limit else 0.0
        colour = "#dc3c3d" if used >= 0.8 else "#fbb315" if used >= 0.5 else "#338ced"
        buys = sum(1 for p in open_pos if p["action"] == "BUY")
        equity = trader.equity()
        charges_all = sum(trade_economics(t)["charges"] for t in trader.trade_log if t.get("status") == "CLOSED")
        rows = [
            ["Daily loss limit used", f"{_money(stats['loss_used'], False)} of {_money(trader.daily_loss_limit, False)} ({used:.0%})"],
            ["Risk per trade (1R)", _money(trader.risk_per_trade, False)],
            ["Open risk if every stop is hit", (_money(stats["open_risk"], False), "warn" if stats["open_risk"] else "")],
            ["Day result if every stop is hit now", (_money(stats["day_if_stopped"]), _tone(stats["day_if_stopped"]))],
            ["Open positions BUY / SELL", f"{buys}/{MAX_OPEN_PER_SIDE}  ·  {len(open_pos) - buys}/{MAX_OPEN_PER_SIDE}"],
            ["Gross exposure", f"{_money(trader.gross_exposure(), False)} of {_money(MAX_GROSS_EXPOSURE * trader.initial_capital, False)}"],
            ["Account value, net of est. charges", _money(equity - charges_all, False)],
            ["Available cash (before charges)", _money(trader.cash, False)],
        ]
        meter = f"<div class='t-meter'><i style='width:{min(100.0, used * 100):.1f}%;background:{colour}'></i></div>"
        _term_html(term_panel("Risk", term_table(["Measure", ">Now"], rows, wrap=True) + meter))
    with right:
        ls = st.session_state.get("last_scan") or {}
        diag = ls.get("diag") or {}
        funnel = diag.get("funnel", {})
        scanned = funnel.get("symbols scanned", 0)
        no_data, stale = funnel.get("skipped: no live data", 0), funnel.get("skipped: stale candles", 0)
        sources = ", ".join(f"{k.split(': ', 1)[1]} {v}" for k, v in funnel.items() if k.startswith("data source: ")) or "-"
        if st.session_state.get("scan_active"):
            progress = f"running: {st.session_state.get('scan_cursor', 0)}/{getattr(trader, 'scan_total', 0)} stocks"
        else:
            progress = "idle"
        errors = funnel.get("errors while scanning", 0)
        km = trader.data_manager.kite_manager
        rows = [
            ["Last full scan (IST)", f"{ls['time']} · {ls.get('universe', '')}" if ls else "none in this session"],
            ["Scanner", progress],
            ["Stocks read / source", f"{scanned} · {sources}" if ls else "-"],
            ["Skipped: no data / stale", (f"{no_data} / {stale}", "warn" if no_data or stale else "") if ls else "-"],
            ["Errors while scanning", (str(errors), "dn" if errors else "") if ls else "-"],
            ["Signals use", "closed 15m candles"],
            ["Newest closed candle used", diag.get("latest_candle") or "-"],
            ["Kite", ("connected", "up") if km.is_authenticated else ("not connected", "warn")],
            ["Journal", ("saving", "up") if db.connected else ("NOT saving", "dn")],
        ]
        _term_html(term_panel("Data health", term_table(["Check", ">Status"], rows, wrap=True),
                         ("failed: " + ", ".join(s.replace(".NS", "") for s in diag.get("failed_symbols", [])[:5]))
                         if diag.get("failed_symbols") else ""))

    # ---------------- open positions
    rows = []
    for p in open_pos:
        last = p.get("current_price") or p["entry_price"]
        e = trade_economics(p, exit_price=last)
        age = (now - p["timestamp"]).total_seconds() / 60 if p.get("timestamp") else None
        stop = p.get("stop_loss")
        locked = trade_economics(p, exit_price=stop)["net"] if stop else None
        rows.append([
            p["symbol"].replace(".NS", ""), (p["action"], "up" if p["action"] == "BUY" else "dn"), str(p["quantity"]),
            _val(p["entry_price"]), _val(last), _val(stop), _val(p.get("target")),
            (_money(e["net"]), _tone(e["net"])), (_val(e["r"], "{:+.2f}"), _tone(e["r"])),
            (_money(locked), _tone(locked)),
            "-" if age is None else f"{max(0, MAX_HOLD_MINUTES - age):.0f}m", p.get("strategy") or "Manual",
        ])
    _term_html(term_panel("Open positions", term_table(
        ["Symbol", "Side", ">Qty", ">Entry", ">Last", ">Stop now", ">Target", ">Net now", ">R now", ">Net if stopped",
         ">Time stop in", "Strategy"], rows, "No open positions."), "net values include estimated round-trip charges"))

    # ---------------- today's blotter
    all_closed = closed_trades_frame(trader.trade_log)
    todays = all_closed[all_closed["date"] == now.date()] if len(all_closed) else all_closed
    rows = []
    for t in (todays.iloc[::-1].to_dict("records") if len(todays) else []):
        rows.append([
            "-" if pd.isna(t["entry_time"]) else f"{t['entry_time']:%H:%M}",
            "-" if pd.isna(t["exit_time"]) else f"{t['exit_time']:%H:%M}", t["symbol"],
            (t["action"], "up" if t["action"] == "BUY" else "dn"), str(t["qty"]), _val(t["entry"]), _val(t["exit"]),
            t["exit_reason"], (_money(t["gross"]), _tone(t["gross"])), _money(t["charges"], False),
            (_money(t["net"]), _tone(t["net"])), (_val(t["r"], "{:+.2f}"), _tone(t["r"])), t["strategy"],
        ])
    _term_html(term_panel("Today's closed trades", term_table(
        ["In", "Out", "Symbol", "Side", ">Qty", ">Entry", ">Exit", "Exit reason", ">Gross", ">Charges", ">Net", ">Net R",
         "Strategy"], rows, "No trades closed today."), "times in IST"))

    # ---------------- signal log: the details live in the CSV, only the download button is shown
    sig = db.load_signals(today)
    st.download_button("⬇️ Download today's signal log (CSV)", sig.to_csv(index=False).encode("utf-8"),
                       file_name=f"signal_log_{today}.csv", mime="text/csv", key="signal_log_dl", disabled=not len(sig))

    # ---------------- performance
    period = st.radio("Performance period", ["Today", "Last 5 trading days", "All history"], horizontal=True, key="term_period")
    frame = all_closed
    if len(frame):
        if period == "Today":
            frame = todays
        elif period == "Last 5 trading days":
            days = sorted(d for d in frame["date"].dropna().unique())[-5:]
            frame = frame[frame["date"].isin(days)]
    if len(frame):
        wins, losses = frame[frame["net"] > 0], frame[frame["net"] <= 0]
        gain, loss = wins["net"].sum(), -losses["net"].sum()
        pf = f"{gain / loss:.2f}" if loss > 0 else "no losses"
        note = (f"{len(frame)} trades · net {_money(frame['net'].sum())} · max drawdown {_money(max_drawdown(frame['net']))} · "
                f"profit factor {pf} · avg win {_money(wins['net'].mean() if len(wins) else 0)} · "
                f"avg loss {_money(losses['net'].mean() if len(losses) else 0)}")
        _term_html(term_panel("Cumulative net P&L", f"<div class='t-empty'>{_esc(note)}</div>"))
        labels = ["start"] + [f"{r.symbol} {r.exit_time:%d %b %H:%M}" if not pd.isna(r.exit_time) else r.symbol
                              for r in frame.itertuples()]
        values = [0.0] + list(frame["net"].cumsum())
        steps = [0.0] + list(frame["net"])
        fig = go.Figure(go.Scatter(
            x=list(range(len(values))), y=values, mode="lines+markers", line=dict(color="#338ced", width=2),
            marker=dict(size=8), customdata=list(zip(labels, steps)),
            hovertemplate="%{customdata[0]}<br>trade ₹%{customdata[1]:+,.0f}<br>total ₹%{y:+,.0f}<extra></extra>"))
        fig.add_hline(y=0, line_color="#556070", line_width=1)
        fig.update_layout(height=280, margin=dict(l=70, r=20, t=10, b=50), paper_bgcolor="#10141b", plot_bgcolor="#10141b",
                          font=dict(color="#93a0b4", family="ui-monospace, Menlo, Consolas, monospace", size=11),
                          showlegend=False,
                          xaxis=dict(title="closed trades, in order", showgrid=False, zeroline=False, automargin=True),
                          yaxis=dict(title="₹ net", gridcolor="#222a36", zeroline=False, tickformat=",.0f", automargin=True))
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key="term_equity")
    views = [("By exit reason", "exit_reason", "Exit"), ("By strategy", "strategy", "Strategy"),
             ("By entry hour (IST)", "hour", "Hour"), ("By side", "action", "Side")]
    for tab, (title, key, label) in zip(st.tabs([v[0] for v in views]), views):
        with tab:
            _breakdown_panel(title, frame, key, label)


def render_manual_execution(trader, signals):
    if not signals:
        return
    st.subheader("Manual Execution")
    st.caption("The price is checked again when you click. Quantity follows your risk per trade and position limits.")
    for idx, s in enumerate(signals):
        quality = s.get("quality_score", 0)
        css = "high-quality-signal" if quality >= 80 else "medium-quality-signal" if quality >= 60 else "low-quality-signal"
        col_a, col_b, col_c = st.columns([3, 1, 1])
        with col_a:
            name = s.get("strategy_name", s.get("strategy"))
            st.markdown(f"<div class='{css}'><strong>{_esc(s['symbol'].replace('.NS', ''))}</strong> - {s['action']} @ "
                        f"₹{s['entry']:.2f}<br>Strategy: {_esc(name)} | Quality: {quality}/100<br>"
                        f"SL ₹{s['stop_loss']:.2f} | Target ₹{s['target']:.2f} | R:R {s.get('risk_reward', 0):.2f}<br>"
                        f"60-day backtest: {s.get('bt_trades', '-')} trades · win {s.get('bt_win_pct', '-')}% · "
                        f"expectancy {s.get('bt_expectancy_r', '-')}R · PF {s.get('bt_pf', '-')}</div>",
                        unsafe_allow_html=True)
        with col_b:
            st.write(f"Qty: {trader.max_quantity(s['action'], s['entry'], s['stop_loss'])[0]}")
            if s.get("is_demo"):
                st.caption("⛔ Synthetic/demo data: execution blocked")
        with col_c:
            if st.button("Execute", key=f"exec_{s['symbol']}_{s.get('strategy')}_{idx}"):
                success, msg = trader.execute_signal(s)
                (st.success if success else st.error)(msg)


# ======================================================================================================
# Backtest Gate tab
# ======================================================================================================
GATE_STRATEGIES = [k for k in list(TRADING_STRATEGIES) + [k for k in HIGH_ACCURACY_STRATEGIES if k not in TRADING_STRATEGIES]
                   if k not in NO_LIVE_RULE]
UNIVERSES = {"Nifty 50": lambda: NIFTY_50, "Nifty 100": lambda: NIFTY_100, "Midcap 150": lambda: NIFTY_MIDCAP_150,
             "F&O Stocks": lambda: FNO_STOCKS, "All Stocks": lambda: ALL_STOCKS}


def _gate_rows(frame):
    out = []
    for r in frame.to_dict("records"):
        pf = r.get("profit_factor")
        out.append({
            "Stock": str(r["symbol"]).replace(".NS", ""), "Strategy": r["strategy"],
            "Gate": "PASS" if r["passed"] else "INSUFFICIENT" if r.get("insufficient") else "BLOCKED", "Trades": int(r["trades"]),
            "Win %": round(r["win_rate"] * 100), "Expectancy (R)": round(r["expectancy_r"], 2),
            "Profit factor": None if pf is None else round(min(pf, 99.0), 2),
            "Max DD (R)": round(r["max_drawdown_r"], 1), "Recent third (R)": round(r["oos_expectancy_r"], 2),
            "Reason": r["reason"], "Checked": r["checked"]})
    return pd.DataFrame(out)


def render_backtest_gate_tab(trader):
    eng = trader.data_manager.backtest_engine
    st.subheader("Pre-trade backtest gate")
    st.caption(
        f"Before a signal can become a paper trade, its strategy is replayed on that stock's last {bg.BT_LOOKBACK_DAYS} days of "
        f"15-minute Kite candles using the live entry window, stop/target/trailing exits, estimated charges and "
        f"{BT_SLIPPAGE_PCT:.2%} slippage per fill. If both stop and target fall in one candle, the stop counts first. "
        f"No history, too few trades or a weak edge means no trade.")
    c = st.columns(5)
    c[0].metric("Min trades", bg.BT_MIN_TRADES)
    c[1].metric("Min expectancy", f"{bg.BT_MIN_EXPECTANCY_R:+.2f} R")
    c[2].metric("Min profit factor", f"{bg.BT_MIN_PROFIT_FACTOR:.2f}")
    c[3].metric("Min win rate", f"{bg.BT_MIN_WIN_RATE:.0%}")
    c[4].metric("Recent-third check", "must not lose")

    # ---- run the backtest ahead of time, in short passes so the 30-second page refresh never interrupts it
    ss = st.session_state
    with st.expander("Run the backtest before trading hours", expanded=not len(eng.gate_log)):
        k1, k2, k3 = st.columns([2, 1, 1])
        uni = k1.selectbox("Universe", list(UNIVERSES), key="bt_universe")
        cap = k2.number_input("Max stocks", 5, 500, 25, 5, key="bt_cap")
        go_btn = k3.button("Run backtest", type="primary", key="bt_run_btn", width="stretch")
        if go_btn:
            ss["bt_queue"] = [s for s in UNIVERSES[uni]()][: int(cap)]
            ss["bt_total"] = len(ss["bt_queue"])
        queue = ss.get("bt_queue") or []
        if queue:
            t0, prog = time.time(), st.progress(0.0, text="Backtesting...")
            while queue and time.time() - t0 < 20:
                sym = queue.pop(0)
                for strat in GATE_STRATEGIES:
                    trader.data_manager.get_backtest_gate(sym, strat)
                prog.progress(1 - len(queue) / max(ss.get("bt_total", 1), 1), text=f"{sym} done, {len(queue)} left")
            ss["bt_queue"] = queue
            if queue:
                st.rerun()
            st.success("Backtest finished.")

    frame = eng.gate_table()
    if not len(frame):
        st.info("No results yet. Run the backtest above, or start a scan: every signal is checked automatically.")
        return
    table = _gate_rows(frame)
    passed = int((table["Gate"] == "PASS").sum())
    m = st.columns(4)
    insufficient = int((table["Gate"] == "INSUFFICIENT").sum())
    m[0].metric("Stock + strategy pairs tested", len(table))
    m[1].metric("Passed", passed)
    m[2].metric("Not enough trades to judge", insufficient)
    m[3].metric("Blocked (judged, weak edge)", len(table) - passed - insufficient)

    pool = []
    for strat, per in eng.pool_by.items():
        n = sum(v[0] for v in per.values())
        tot = sum(v[1] for v in per.values())
        sub = table[table["Strategy"] == strat]
        pool.append({"Strategy": strat, "Stocks tested": len(per), "Passed": int((sub["Gate"] == "PASS").sum()),
                     "Simulated trades": n, "Expectancy (R)": round(tot / n, 2) if n else None})
    if pool:
        st.markdown("**By strategy (all tested stocks together)**")
        st.dataframe(pd.DataFrame(pool).sort_values("Expectancy (R)", ascending=False, na_position="last"),
                     hide_index=True, width="stretch")
        st.caption(f"A strategy with {bg.POOL_MIN_TRADES}+ trades across stocks and zero or negative expectancy is blocked everywhere.")

    st.markdown("**By stock and strategy**")
    show = st.radio("Show", ["All", "PASS", "INSUFFICIENT", "BLOCKED"], horizontal=True, key="bt_show")
    view = table if show == "All" else table[table["Gate"] == show]
    st.dataframe(view.sort_values(["Gate", "Expectancy (R)"], ascending=[False, False]), hide_index=True, width="stretch")
    st.download_button("Download backtest results (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name=f"backtest_gate_{now_indian():%Y%m%d}.csv", mime="text/csv", key="bt_dl")
    st.caption("Results describe the past 60 days only. A pass is permission to paper-trade, not a forecast. INSUFFICIENT means fewer than "
               f"{bg.BT_MIN_TRADES} simulated trades: the setup is listed on the scanner's watchlist but is not traded.")


# ======================================================================================================
# Option chain tab (NIFTY / SENSEX / BANKNIFTY, from Kite Connect): clean, colourful, momentum calls
# ======================================================================================================
_BUILD_TONE = {"Long Build-up": "#22c55e", "Short Covering": "#a3e635", "Short Build-up": "#f87171",
               "Long Unwinding": "#fb923c"}

OC_CSS = """
<style>
.oc-banner{border-radius:14px;padding:16px 20px;margin:4px 0 10px;color:#fff;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
.oc-bull{background:linear-gradient(135deg,#065f46,#16a34a)} .oc-bear{background:linear-gradient(135deg,#7f1d1d,#dc2626)}
.oc-flat{background:linear-gradient(135deg,#334155,#64748b)}
.oc-dir{font-size:28px;font-weight:800;letter-spacing:.04em;line-height:1.1}
.oc-sub{font-size:13px;opacity:.92;margin-top:4px}
.oc-cards{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:8px;margin-bottom:12px}
@media (max-width:900px){.oc-cards{grid-template-columns:repeat(3,minmax(0,1fr))}}
.oc-card{border-radius:12px;padding:10px 12px;color:#fff}
.oc-card .k{font-size:11px;letter-spacing:.08em;text-transform:uppercase;opacity:.85}
.oc-card .v{font-size:21px;font-weight:700;line-height:1.3} .oc-card .s{font-size:11px;opacity:.88}
.c-blue{background:linear-gradient(135deg,#1e3a8a,#2563eb)} .c-purple{background:linear-gradient(135deg,#581c87,#9333ea)}
.c-green{background:linear-gradient(135deg,#14532d,#16a34a)} .c-red{background:linear-gradient(135deg,#7f1d1d,#dc2626)}
.c-amber{background:linear-gradient(135deg,#78350f,#d97706)} .c-teal{background:linear-gradient(135deg,#134e4a,#0d9488)}
table.oc-chain{width:100%;border-collapse:separate;border-spacing:0 3px;font-size:14px;text-align:center}
.oc-chain th{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#93a0b4;padding:4px 8px;font-weight:600}
.oc-chain td{padding:7px 8px;color:#e6e9ee}
.oc-chain td.ce{background:rgba(34,197,94,.10)} .oc-chain td.pe{background:rgba(248,113,113,.10)}
.oc-chain td.itm.ce{background:rgba(34,197,94,.22)} .oc-chain td.itm.pe{background:rgba(248,113,113,.22)}
.oc-chain td.k{background:#1d2a3d;font-weight:800;font-size:15px}
.oc-chain tr.atm td.k{background:linear-gradient(135deg,#1e3a8a,#2563eb);color:#fff}
.oc-chain td.l{font-weight:700} .oc-chain .bu{font-size:12px;font-weight:600} .oc-chain .none{color:#64748b}
.oc-chain .tag{font-size:10px;margin-left:6px;opacity:.9}
.oc-pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600;margin:2px 4px 2px 0}
.oc-pill.ok{background:#14532d;color:#86efac} .oc-pill.no{background:#7f1d1d;color:#fecaca} .oc-pill.na{background:#334155;color:#cbd5e1}
.oc-box{border-radius:12px;padding:12px 16px;background:#161c26;border-left:5px solid #64748b;margin:6px 0}
.oc-box.up{border-left-color:#22c55e;background:linear-gradient(90deg,rgba(34,197,94,.14),#161c26 55%)}
.oc-box.dn{border-left-color:#ef4444;background:linear-gradient(90deg,rgba(239,68,68,.14),#161c26 55%)}
.oc-box.teal{border-left-color:#14b8a6;background:linear-gradient(90deg,rgba(20,184,166,.16),#161c26 55%)}
.oc-box.blue{border-left-color:#3b82f6;background:linear-gradient(90deg,rgba(59,130,246,.16),#161c26 55%)}
.oc-box .t{font-size:12px;color:#93a0b4;letter-spacing:.06em;text-transform:uppercase}
.oc-box .h{font-size:19px;font-weight:700;margin:2px 0 6px}
.oc-box .m{color:#93a0b4;font-size:13px}
</style>
"""


def _oc_state():
    ss = st.session_state
    return ss.setdefault("oc", {"contracts": {}, "prev_oi": {}, "snap": oc.SnapshotStore(), "window": {}, "last": {}})


OC_SIGNAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "option_call_history.json")


def _oc_quote_gap(state, gap=1.1):
    """Kite allows about one quote call per second. Every quote call in this tab waits for the gap first."""
    wait = gap - (time.time() - state.get("last_q", 0.0))
    if wait > 0:
        time.sleep(wait)
    state["last_q"] = time.time()


SEED_STRIKES = 6          # option contracts within ATM +/- this many strikes get their intraday OI history from Kite


def _oc_seed_oi(kite, state, index, wdf, atm, step, now_ist):
    """Fill the snapshot store with today's 5-minute premium/OI history of ATM +/- SEED_STRIKES (nearest strikes first), so
    "OI vs 10 / 30 minutes ago" works from the first refresh and after a restart. Time-boxed per refresh; the rest follows on
    the next refreshes. Never raises: on failure the live snapshots simply start from zero as before."""
    try:
        near = wdf[(wdf["strike"] - atm).abs() <= SEED_STRIKES * step + 1e-9].copy()
        near["_d"] = (near["strike"] - atm).abs()
        toks = [int(t) for t in near.sort_values("_d")["instrument_token"]]
        stat = oc.seed_intraday_oi(kite, toks, state["snap"], state.setdefault("seed_cache", {}), now_ist)
        state.setdefault("seed_stat", {})[index] = dict(stat, total=len(toks))
        state.setdefault("seed_err", {}).pop(index, None)
    except Exception as e:
        state.setdefault("seed_err", {})[index] = f"{type(e).__name__}: {str(e)[:100]}"


def _oc_futures(kite, index, state, spot, now_ist):
    """Index-futures build-up (price + OI + basis). Cached FUT_CACHE_S seconds per index; one quote call, the previous-day OI
    once a day and the 5-minute OI candles once a minute. On failure the last good read is kept. Analysis only."""
    cache = state.setdefault("fut", {})
    hit = cache.get(index)
    if hit and time.time() - hit[0] < oc.FUT_CACHE_S:
        return hit[1]
    cfg = oc.INDEX_CONFIG[index]
    day = now_ist.date()
    try:
        fc = state.setdefault("fut_contracts", {})
        if index not in fc or fc[index][0] != day:
            fc[index] = (day, oc.load_futures(kite, index))
        futs = oc.pick_futures(fc[index][1], day, 2)
        if not futs:
            raise RuntimeError("no upcoming futures contract")
        _oc_quote_gap(state)
        quotes = oc.fetch_quotes(kite, cfg["exchange"], [f["symbol"] for f in futs])
        toks = [f["token"] for f in futs]
        missing = [t for t in toks if (day, t) not in state["prev_oi"]]
        if missing:
            oc.fetch_prev_oi(kite, missing, state["prev_oi"], day)
        prev = {t: state["prev_oi"].get((day, t)) for t in toks}
        bars = state.setdefault("fut_bars", {})
        candles = {}
        for f in futs:
            b = bars.get(f["token"])
            if not b or time.time() - b[0] > oc.MOM_CACHE_S:
                try:
                    b = (time.time(), oc.fetch_intraday_oi(kite, f["token"], now_ist))
                except Exception:
                    b = (time.time(), (b[1] if b else []))
                bars[f["token"]] = b
            candles[f["token"]] = b[1]
        fv = oc.futures_view(spot, futs, quotes, cfg["exchange"], prev, candles, now_ist)
        state.setdefault("fut_err", {}).pop(index, None)
    except Exception as e:
        state.setdefault("fut_err", {})[index] = f"{type(e).__name__}: {str(e)[:120]}"
        return hit[1] if hit else None
    cache[index] = (time.time(), fv)
    return fv


FULL_CHAIN_S = 60


def _oc_full_chain(kite, index, expiry, contracts, state, atm, now_ist):
    """Quotes for EVERY strike of the expiry: PCR, Max Pain and OI walls are only correct on the whole expiry.
    Cached for FULL_CHAIN_S seconds and shared by the call scan and the tab. Returns a DataFrame or None on failure."""
    key = (index, expiry)
    cache = state.setdefault("full", {})
    hit = cache.get(key)
    if hit and time.time() - hit[0] < FULL_CHAIN_S:
        return hit[1]
    cfg = oc.INDEX_CONFIG[index]
    fdf = contracts[contracts["expiry"] == expiry]
    try:
        _oc_quote_gap(state)
        quotes = oc.fetch_quotes(kite, cfg["exchange"], fdf["tradingsymbol"].tolist())
        day = now_ist.date()
        prev = {int(t): state["prev_oi"].get((day, int(t))) for t in fdf["instrument_token"]}
        full = oc.build_chain(fdf, quotes, cfg["exchange"], prev, state["snap"], atm, sorted(fdf["strike"].unique()))
        state.setdefault("full_err", {}).pop(key, None)
    except Exception as e:
        state.setdefault("full_err", {})[key] = f"{type(e).__name__}: {str(e)[:120]}"
        return hit[1] if hit else None            # keep the last good chain rather than none
    cache[key] = (time.time(), full)
    return full


def _merge_chain(window, full):
    """Fresh window rows win; the rest of the expiry comes from the full chain (walls can sit outside the window)."""
    if full is None or full.empty:
        return window
    return pd.concat([window, full[~full["symbol"].isin(window["symbol"])]], ignore_index=True)


def _oc_momentum(kite, index, token, state, now_ist):
    """Index momentum from 5-minute candles (one Kite historical call per index per minute, cached)."""
    if not token:
        return {"direction": "NONE", "reason": "Kite sent no instrument token for the index"}
    cache = state.setdefault("mom_cache", {})
    hit = cache.get(index)
    if not hit or time.time() - hit[0] > oc.MOM_CACHE_S:
        try:
            hit = (time.time(), oc.fetch_index_candles(kite, token, now_ist), None)
        except Exception as e:
            hit = (time.time(), [], f"{type(e).__name__}: {str(e)[:100]}")
        cache[index] = hit
    mom = oc.momentum_view(hit[1], now_ist)
    if hit[2]:
        mom["reason"] = f"could not get candles from Kite ({hit[2]})"
    return mom


def _oc_scan_index(kite, index, state, now_ist):
    """Light scan of one index on its NEAREST expiry (used for trade calls, independent of what the tab displays).
    Returns {'chain', 'view', 'mom', 'spot', 'atm', 'expiry'} or None. At most one scan per index every 15 seconds."""
    cfg = oc.INDEX_CONFIG[index]
    scans = state.setdefault("scan", {})
    last = state.setdefault("scan_ts", {}).get(index, 0.0)
    if time.time() - last < 15 and index in scans:
        return None
    cached = state["contracts"].get(index)
    if not cached or cached[0] != now_ist.date():
        _oc_quote_gap(state)
        state["contracts"][index] = (now_ist.date(), oc.load_contracts(kite, index))
    contracts = state["contracts"][index][1]
    expiries = oc.list_expiries(contracts, now_ist.date(), 1)
    if not expiries:
        return None
    expiry = expiries[0]
    key = (index, expiry)
    saved = state.setdefault("scan_win", {}).get(key)
    spot_q = None
    if saved:
        _oc_quote_gap(state)
        quotes = oc.fetch_quotes(kite, cfg["exchange"], saved["df"]["tradingsymbol"].tolist(), [cfg["spot_key"], oc.VIX_KEY])
        spot_q = oc.parse_spot(quotes, index)
    if not saved or not spot_q or not spot_q["ltp"] or abs(spot_q["ltp"] - saved["atm"]) > 3 * cfg["step"]:
        _oc_quote_gap(state)
        spot_q = oc.fetch_spot(kite, index)
        if not spot_q["ltp"]:
            return None
        wdf, atm = oc.select_window(contracts, expiry, spot_q["ltp"], 12)
        saved = {"df": wdf, "atm": atm}
        state["scan_win"][key] = saved
        _oc_quote_gap(state)
        quotes = oc.fetch_quotes(kite, cfg["exchange"], wdf["tradingsymbol"].tolist(), [cfg["spot_key"], oc.VIX_KEY])
        spot_q = oc.parse_spot(quotes, index)
    wdf, atm, spot = saved["df"], saved["atm"], spot_q["ltp"]
    state["vix"] = oc.parse_vix(quotes)
    # previous-day OI only for the strikes the bias score uses (ATM +/- BIAS_STRIKES); cached for the day
    lo, hi = atm - oc.BIAS_STRIKES * cfg["step"], atm + oc.BIAS_STRIKES * cfg["step"]
    toks = [int(t) for t in wdf[(wdf["strike"] >= lo) & (wdf["strike"] <= hi)]["instrument_token"]]
    day = now_ist.date()
    missing = [t for t in toks if (day, t) not in state["prev_oi"]]
    if missing:
        oc.fetch_prev_oi(kite, missing, state["prev_oi"], day)
    prev_oi = {t: state["prev_oi"].get((day, t)) for t in toks}
    all_strikes = sorted(contracts[contracts["expiry"] == expiry]["strike"].unique())
    _oc_seed_oi(kite, state, index, wdf, atm, cfg["step"], now_ist)      # today's OI history first: 10 / 30 min references at once
    chain = oc.build_chain(wdf, quotes, cfg["exchange"], prev_oi, state["snap"], atm, all_strikes)
    if not len(chain):
        return None
    full = _oc_full_chain(kite, index, expiry, contracts, state, atm, now_ist)
    view = oc.analyze(chain, spot, spot_q["change_pct"], atm, cfg["step"], full_chain=full)
    mom = _oc_momentum(kite, index, spot_q.get("token"), state, now_ist)
    _oc_apply_levels(kite, state, index, view, spot, now_ist)
    try:
        _oc_greek_update(state, index, chain, spot, atm, cfg["step"], expiry, mom, now_ist)
    except Exception as e:
        state.setdefault("greek_err", {})[index] = f"{type(e).__name__}: {str(e)[:100]}"
    chain = _merge_chain(chain, full)                 # research and exits see the window AND the walls outside it
    fut = _oc_futures(kite, index, state, spot, now_ist)
    res = {"chain": chain, "view": view, "mom": mom, "spot": spot, "atm": atm, "expiry": expiry, "time": now_ist, "fut": fut}
    state["scan"][index] = res
    state["scan_ts"][index] = time.time()
    return res


def _oc_run_calls(kite_mgr, state, book, now_ist):
    """Scan NIFTY and SENSEX, update open calls, issue new momentum calls. Runs on every refresh while the app is open."""
    errs = state.setdefault("scan_err", {})
    if not (kite_mgr.is_authenticated and kite_mgr.kite is not None):
        return
    if now_ist.weekday() >= 5 or not market_open():
        return
    fresh = {}
    for index in oc.CALL_INDICES:
        try:
            res = _oc_scan_index(kite_mgr.kite, index, state, now_ist)
            errs.pop(index, None)
        except Exception as e:
            errs[index] = f"{type(e).__name__}: {str(e)[:120]}"
            continue
        if res:
            fresh[index] = res
    for index, res in fresh.items():
        peer = next(((r.get("mom") or {}).get("direction") for i, r in state.get("scan", {}).items()
                     if i != index and r.get("mom")), None)
        book.update(index, res["chain"], res["spot"], res["view"], now_ist, res.get("mom"))
        book.maybe_issue(index, res["expiry"], res["view"], res["chain"], res["spot"], res["atm"],
                         oc.INDEX_CONFIG[index]["step"], now_ist, res.get("mom"), peer, fut=res.get("fut"), vix=state.get("vix"))


# ----------------------------------------------------------------------------------------------- Greek alerts, Fibonacci 0.50, notifications
def _oc_index_candles(kite, index, state, now_ist):
    """5-minute candles of an index (NIFTY / SENSEX / BANKNIFTY), cached for MOM_CACHE_S seconds and shared with the momentum
    scan. Returns (candles, error_text_or_None). The index token is looked up once."""
    cache = state.setdefault("mom_cache", {})
    hit = cache.get(index)
    if hit and time.time() - hit[0] <= oc.MOM_CACHE_S:
        return hit[1], hit[2]
    try:
        tokens = state.setdefault("idx_token", {})
        if not tokens.get(index):
            _oc_quote_gap(state)
            tokens[index] = oc.fetch_spot(kite, index).get("token")
        if not tokens.get(index):
            raise RuntimeError("Kite sent no instrument token for the index")
        hit = (time.time(), oc.fetch_index_candles(kite, tokens[index], now_ist), None)
    except Exception as e:
        hit = (time.time(), [], f"{type(e).__name__}: {str(e)[:100]}")
    cache[index] = hit
    return hit[1], hit[2]


def _oc_apply_levels(kite, state, index, view, spot, now_ist):
    """Add the intraday support / resistance zones (swings, day / previous-day high-low and the +/-1% OI wall) to `view`.
    Uses the cached 5-minute candles; with none, the OI walls alone are used."""
    try:
        candles, _err = _oc_index_candles(kite, index, state, now_ist)
    except Exception:
        candles = []
    return oc.apply_levels(view, oc.intraday_levels(candles, spot, now_ist, view.get("support"), view.get("resistance")))


def _level_sub(view, side):
    """Small text under the Support / Resistance card: what the level is, how far, and the positional wall for context."""
    z = view.get(f"{side}_zone")
    word = "below" if side == "support" else "above"
    if z:
        txt = f"{' + '.join(z['sources'])} · {z['gap_pct']:.2f}% {word}"
    else:
        txt = f"top {'PE' if side == 'support' else 'CE'} OI within {oc.WALL_RANGE_PCT:.0f}% of spot"
    shown, major = (z["price"] if z else view.get(side)), view.get(f"major_{side}")
    if major and shown and abs(major - shown) >= 1:
        txt += f" · major {major:,.0f}"
    return txt


def _oc_greek_update(state, index, chain, spot, atm, step, expiry, mom, now_ist):
    """Record the Greeks of ATM +/- GREEK_STRIKES and look for strikes whose |delta| and gamma are both rising.
    New alerts are queued for a toast; the full list is kept in state['greek'][index] for the table."""
    tracker = state.setdefault("greek_tracker", oc.GreekAlertTracker())
    core = chain[(chain["strike"] - atm).abs() <= oc.GREEK_STRIKES * step + 1e-9]
    if core.empty:
        return
    met = oc.add_option_metrics(core, spot, expiry, now_ist)
    ts = time.time()
    tracker.record(met, spot, ts)
    alerts = tracker.scan(met, spot, ts, index, atm, step, expiry, mom)
    state.setdefault("greek", {})[index] = {"alerts": alerts, "time": now_ist, "expiry": expiry}
    state.setdefault("greek_err", {}).pop(index, None)
    for a in alerts:
        if a["is_new"]:
            state.setdefault("notify", []).append(("⚡", a["why"]))


def _oc_fib_refresh(kite, state, now_ist, force=False):
    """Fibonacci 0.50 status of all three indices from their closed 5-minute candles. Runs in market hours (candles are cached
    60 s, so about one Kite historical call per index per minute); outside market hours only when `force` (the panel is open)."""
    fib = state.setdefault("fib", {})
    if not (force or (now_ist.weekday() < 5 and market_open())):
        return fib
    errs, seen = state.setdefault("fib_err", {}), state.setdefault("fib_seen", set())
    for index in oc.INDEX_CONFIG:
        try:
            candles, err = _oc_index_candles(kite, index, state, now_ist)
        except Exception as e:
            errs[index] = f"{type(e).__name__}: {str(e)[:100]}"
            continue
        errs.pop(index, None)
        if err:
            errs[index] = err
        levels = {}
        sv = (state.get("scan", {}).get(index) or {}).get("view") or {}
        if sv.get("support"):
            levels["OI support"] = sv["support"]
        if sv.get("resistance"):
            levels["OI resistance"] = sv["resistance"]
        if sv.get("support_level"):
            levels["Support zone"] = sv["support_level"]
        if sv.get("resistance_level"):
            levels["Resistance zone"] = sv["resistance_level"]
        view = oc.fib_reversal_view(candles, now_ist, levels or None)
        fib[index] = view
        if view["status"] == "REVERSAL":
            key = (str(now_ist.date()), index, view["reversal_time"])
            if key not in seen:
                seen.add(key)
                arrow = "▲" if view["signal"] == "BULLISH" else "▼"
                state.setdefault("notify", []).append(
                    ("🧭", f"{index} Fib 0.50 {arrow} {view['signal']} reversal ({view['trend']} leg, 0.50 = {view['fib_50']:,.1f}): "
                           f"consider {view['option_type']} side, 1 lot"))
    return fib


def _flush_notifications(state, limit=3):
    queue = state.get("notify") or []
    state["notify"] = []
    for icon, msg in queue[:limit]:
        st.toast(msg, icon=icon)
    if len(queue) > limit:
        st.toast(f"{len(queue) - limit} more alert(s): see the Option Chain tab", icon="🔔")


def _render_greek_alerts(state, now_ist):
    st.markdown("### ⚡ Delta / Gamma rising strikes")
    rows = []
    for index, g in (state.get("greek") or {}).items():
        if (now_ist - g["time"]).total_seconds() > 120:
            continue
        for a in g["alerts"]:
            p = a["plan"]
            rows.append({"": "NEW" if a["is_new"] else "", "Index": index, "Strike": a["strike"], "Side": a["type"],
                         "Zone": a["moneyness"], "|Δ| now": abs(a["delta"]), "Δ chg": a["delta_change"],
                         "Γ chg %": a["gamma_change_pct"], "Premium": a["ltp"], "Prem chg %": a["premium_change_pct"],
                         "Mins": a["minutes"], "Momentum": {True: "agrees", False: "against", None: "-"}[a["momentum_agrees"]],
                         "SL": p["sl"], "T1": p["t1"], "T2": p["t2"], "1 lot cost": p["cost_1lot"], "1 lot risk": p["risk_1lot"]})
    errs = state.get("greek_err") or {}
    if errs:
        st.caption("Greek scan error: " + "; ".join(f"{i}: {m}" for i, m in errs.items()))
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df.style.format({"Strike": "{:,.0f}", "|Δ| now": "{:.2f}", "Δ chg": "{:+.2f}", "Γ chg %": "{:+.0f}",
                                      "Premium": "{:,.2f}", "Prem chg %": "{:+.1f}", "Mins": "{:.0f}", "SL": "{:,.2f}",
                                      "T1": "{:,.2f}", "T2": "{:,.2f}", "1 lot cost": "{:,.0f}", "1 lot risk": "{:,.0f}"}, na_rep="-"),
                     hide_index=True, width="stretch")
        st.caption("CE rising = bullish side, PE rising = bearish side. Every figure is for ONE lot: cost = premium x lot size, risk = "
                   f"{oc.SL_PCT:.0%} stop on the premium. Analysis only, no order is placed.")
        return
    tracker = state.get("greek_tracker")
    warm = max((time.time() - s[0][0] for s in tracker.snaps.values() if s), default=0.0) if tracker else 0.0
    if not (now_ist.weekday() < 5 and market_open()):
        st.caption("Greek alerts are computed in market hours only.")
    elif warm < oc.GREEK_REF_MIN_AGE_S:
        st.caption(f"Collecting Greek snapshots: alerts start after about {oc.GREEK_REF_MIN_AGE_S // 60} minutes (so far {warm / 60:.0f}).")
    else:
        st.caption(f"No strike has |delta| up by {oc.GREEK_DELTA_RISE:.2f} and gamma up by {oc.GREEK_GAMMA_RISE_PCT:.0f}% over the last "
                   f"{oc.GREEK_REF_MIN_AGE_S // 60}+ minutes (NIFTY and SENSEX nearest expiry, ATM ±{oc.GREEK_STRIKES} strikes).")


def _render_fib_panel(state, kite, now_ist, disp_index, chain_all, atm):
    st.markdown("### 🧭 Fibonacci 0.50 reversal · 5-minute closed candles")
    fib = _oc_fib_refresh(kite, state, now_ist, force=True)
    errs = state.get("fib_err") or {}
    cols = st.columns(len(oc.INDEX_CONFIG))
    for col, index in zip(cols, oc.INDEX_CONFIG):
        v = fib.get(index)
        if not v:
            col.markdown(f"<div class='oc-box'><div class='t'>{index}</div><div class='m'>no data yet</div></div>", unsafe_allow_html=True)
            continue
        status = v["status"]
        head = {"REVERSAL": "▲ BULLISH REVERSAL" if v.get("signal") == "BULLISH" else "▼ BEARISH REVERSAL"}.get(status, status)
        cls = ({"BULLISH": "up", "BEARISH": "dn"}.get(v.get("signal"), "") if status == "REVERSAL"
               else "blue" if status in ("TOUCHED", "APPROACHING") else "")
        lines = []
        if "support" in v:
            lines.append(f"{v['trend']} leg · support {v['support']:,.1f} · resistance {v['resistance']:,.1f}")
            lines.append(f"0.382 {v['fib_382']:,.1f} · <b>0.50 {v['fib_50']:,.1f}</b> · 0.618 {v['fib_618']:,.1f}")
        if "last" in v and "dist_to_50_pct" in v:
            lines.append(f"last close {v['last']:,.1f} ({v['dist_to_50_pct']:+.2f}% from 0.50) · candle {v['candle_time']}")
        if v.get("reason"):
            lines.append(html.escape(str(v["reason"])))
        if v.get("confluence"):
            lines.append("confluence: " + ", ".join(f"{c['name']} ({c['near']})" for c in v["confluence"]))
        if errs.get(index):
            lines.append("<span style='color:#f87171'>" + html.escape(errs[index]) + "</span>")
        plan_html = ""
        if status == "REVERSAL":
            scan = state.get("scan", {}).get(index)
            chain, p_atm = (scan["chain"], scan["atm"]) if scan else (chain_all, atm) if index == disp_index else (None, None)
            plan = oc.fib_call_plan(v, chain, p_atm) if chain is not None else None
            if plan:
                plan_html = (f"<div style='margin-top:6px'><b>BUY {plan['symbol']}</b> · entry {plan['entry']:.2f} · SL {plan['sl']:.2f} · "
                             f"T1 {plan['t1']:.2f} · T2 {plan['t2']:.2f}<br>1 lot ({plan['lot']}): cost ₹{plan['cost_1lot']:,.0f} · "
                             f"risk to SL ₹{plan['risk_1lot']:,.0f}</div>")
            else:
                plan_html = f"<div style='margin-top:6px'>Select {index} in the Index box to see the {v['option_type']} option and its 1-lot plan.</div>"
        col.markdown(f"<div class='oc-box {cls}'><div class='t'>{index}</div><div class='h'>{head}</div>"
                     f"<div class='m'>{'<br>'.join(lines)}</div>{plan_html}</div>", unsafe_allow_html=True)
    st.caption(f"Swing = highest high / lowest low of the last {oc.FIB_WINDOW_BARS} closed 5-min candles (support / resistance). A reversal is a closed "
               f"candle that touches the 0.50 retracement and closes back on the trend side; a pullback past {oc.FIB_MAX_DEPTH} is rejected. "
               f"A reversal stays live for {oc.FIB_ACTIVE_BARS * 5} minutes. Analysis only: nothing is ordered and the call book is not touched.")


# ----------------------------------------------------------------------------------------------- small html helpers
def _pill(text, kind):
    return f"<span class='oc-pill {kind}'>{html.escape(str(text))}</span>"


def _check_pills(checks):
    return "".join(_pill(("✓ " if c["ok"] else "✗ ") + c["label"], "ok" if c["ok"] else "no") for c in checks)


def _card(key, value, sub, cls):
    return f"<div class='oc-card {cls}'><div class='k'>{key}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


def _vix_card(state):
    v = state.get("vix") or {}
    if v.get("ltp") is None:
        return _card("India VIX", "n/a", "no VIX quote", "c-amber")
    chg = "" if v.get("change_pct") is None else f"{v['change_pct']:+.1f}% · "
    return _card("India VIX", f"{v['ltp']:.2f}", chg + v["regime"], "c-red" if v["ltp"] > oc.VIX_HIGH else "c-green" if v["ltp"] < oc.VIX_LOW else "c-amber")


def _render_futures_strip(fut, state, index):
    """Index-futures build-up: the cleaner read of big-player direction. Information only; it is recorded on each call but
    never decides one."""
    if not fut or fut.get("status") != "VALID":
        err = (state.get("fut_err") or {}).get(index) or (fut or {}).get("reason") or "no data"
        st.caption(f"Futures build-up: not available ({err})")
        st.markdown(f"<div class='oc-cards'>{_vix_card(state)}</div>", unsafe_allow_html=True)
        return
    tone = {"BULLISH": "c-green", "BEARISH": "c-red"}.get(fut["direction"], "c-amber")
    arrow = {"BULLISH": "▲ ", "BEARISH": "▼ "}.get(fut["direction"], "◆ ")
    fmtp = lambda v: "n/a" if v is None else f"{v:+.2f}%"
    oi_txt = "n/a" if fut.get("oi") is None else f"{fut['oi'] / 1e5:,.2f} L"
    roll = f" · rollover {fut['rollover_pct']:.0f}% in next month" if fut.get("rollover_pct") is not None and fut["dte"] <= 7 else ""
    comb = " · near + next month OI" if fut.get("combined_expiries") else ""
    cards = [
        _card(f"{index} FUT", f"{fut['ltp']:,.2f}", f"{fmtp(fut.get('price_chg_pct'))} today · {fut['symbol']}", "c-blue"),
        _card("Futures build-up", f"{arrow}{fut['label']}", f"{fut['basis_used']}" + (f" · {fut['i_minutes']:.0f} min" if fut["basis_used"] == "intraday" else ""), tone),
        _card("Futures OI", oi_txt, f"day {fmtp(fut.get('oi_chg_pct'))}" + (f" · {fmtp(fut.get('i_oi_chg_pct'))} in {fut['i_minutes']:.0f} min" if fut.get("i_oi_chg_pct") is not None else "") + comb, "c-purple"),
        _vix_card(state),
        _card("Basis", "n/a" if fut.get("basis") is None else f"{fut['basis']:+,.1f}", ("n/a" if fut.get("basis_pct") is None else f"{fut['basis_pct']:+.2f}% over spot") + roll
              + ("" if fut.get("depth_imb") is None else f" · depth {fut['depth_imb']:+.2f}")
              + ("" if fut.get("vs_vwap_pct") is None else f" · {fut['vs_vwap_pct']:+.2f}% vs VWAP"), "c-teal"),
    ]
    st.markdown(f"<div class='oc-cards'>{''.join(cards)}</div>", unsafe_allow_html=True)


def _mom_text(mom):
    if not mom:
        return "Momentum is scanned for NIFTY and SENSEX only"
    if mom.get("direction") in ("BULLISH", "BEARISH"):
        up = mom["direction"] == "BULLISH"
        return (f"Momentum {'▲' if up else '▼'} {mom['roc_pct']:+.2f}% in 15 min · EMA9 {'above' if up else 'below'} EMA21")
    return f"Momentum flat: {mom.get('reason') or 'no data'}"


def _chain_html(shown, atm, spot, bcol):
    """Compact chain: CE ltp | CE build-up | strike | PE build-up | PE ltp, green CE side, red PE side."""
    ce = shown[shown["type"] == "CE"].set_index("strike")
    pe = shown[shown["type"] == "PE"].set_index("strike")

    def ltp(df, k):
        v = df.at[k, "ltp"] if k in df.index else None
        return "-" if v is None or pd.isna(v) else f"{v:,.2f}"

    def chip(df, k):
        b = df.at[k, bcol] if k in df.index else "n/a"
        col = _BUILD_TONE.get(b)
        if col:
            return f"<span class='bu' style='color:{col}'>{b}</span>"
        return "<span class='bu none'>–</span>"

    rows = []
    for k in sorted(shown["strike"].unique()):
        is_atm = k == atm
        rows.append(
            f"<tr class='{'atm' if is_atm else ''}'>"
            f"<td class='ce l n {'itm' if k < spot else ''}'>{ltp(ce, k)}</td><td class='ce {'itm' if k < spot else ''}'>{chip(ce, k)}</td>"
            f"<td class='k'>{k:,.0f}{'<span class=tag>ATM</span>' if is_atm else ''}</td>"
            f"<td class='pe {'itm' if k > spot else ''}'>{chip(pe, k)}</td><td class='pe l n {'itm' if k > spot else ''}'>{ltp(pe, k)}</td></tr>")
    head = ("<thead><tr><th>CALL price</th><th>CALL build-up</th><th>Strike</th><th>PUT build-up</th><th>PUT price</th></tr></thead>")
    return f"<table class='oc-chain'>{head}<tbody>{''.join(rows)}</tbody></table>"


# ----------------------------------------------------------------------------------------------- momentum calls
def _render_calls(book, state, now_ist):
    """Research status per index (checklist), then the open call cards."""
    st.markdown("### 🎯 Momentum calls")
    if not oc.in_call_window(now_ist):
        st.caption("Outside the 9:30 AM to 3:00 PM IST window: no new calls are issued.")
    cols = st.columns(len(oc.CALL_INDICES))
    for col, index in zip(cols, oc.CALL_INDICES):
        r = state.get("scan", {}).get(index)
        err = state.get("scan_err", {}).get(index)
        res = book.last_research.get(index)
        if err:
            body, cls, pills = f"scan error: {html.escape(err)}", "dn", ""
        elif not r:
            body, cls, pills = "waiting for the first scan (market hours, Kite login needed)", "", ""
        else:
            v, mom = r["view"], r.get("mom") or {}
            blocked = book._blocked(index, r["expiry"], now_ist)
            if book.open_calls(index):
                body = "call open: see below"
            elif blocked:
                body = blocked
            elif res and res["passed"]:
                body = f"all checks passed: the call is issued once they have held {oc.CALL_CONFIRM_S} s"
            else:
                body = "no call yet: " + ((res or {}).get("waiting") or _mom_text(mom))
            cls = "up" if mom.get("direction") == "BULLISH" else "dn" if mom.get("direction") == "BEARISH" else ""
            pills = _check_pills(res["checks"]) if res else ""
            body = f"<b>{index}</b> {r['spot']:,.2f} · {r['expiry']:%d %b} · OI view {v['direction']}<br>{_mom_text(mom)}<br>{html.escape(body)}"
        if err or not r:
            body = f"<b>{index}</b><br>{html.escape(body) if not err else body}"
        col.markdown(f"<div class='oc-box {cls}'><div class='t'>{index} research</div><div class='m'>{body}</div>{pills}</div>",
                     unsafe_allow_html=True)

    for index in oc.CALL_INDICES:                           # which check blocked the scans today (telemetry)
        g = book.gate_stats.get(index)
        if g and g["scans"]:
            top = sorted(g["first"].items(), key=lambda kv: -kv[1])[:4]
            txt = " · ".join(f"{lab} {n}" for lab, n in top) or "none"
            st.caption(f"{index} today: {g['passed']} of {g['scans']} scans passed every check. Blocked first by: {txt}")

    open_calls = book.open_calls()
    for sig in open_calls:
        ltp = sig.get("last_ltp") or sig["entry"]
        pnl = (ltp - sig["entry"]) * sig["lot"]
        cls = "up" if sig["type"] == "CE" else "dn"
        side = "above" if sig["direction"] == "BEARISH" else "below"
        checks = sig.get("checks") or []
        st.markdown(
            f"<div class='oc-box {cls}'><div class='t'>OPEN CALL · {sig['index']} · issued {sig['time']} · {sig['zone']} · expiry {sig['expiry']}</div>"
            f"<div class='h'>BUY {sig['type']} {sig['symbol']} "
            f"<span style='color:{'#4ade80' if pnl >= 0 else '#f87171'}'>{pnl:+,.0f} per lot</span></div>"
            f"<div><b>Entry</b> {sig['entry']:.2f} &nbsp;|&nbsp; <b>SL</b> {sig['sl_now']:.2f}"
            f"{' (moved to cost)' if sig['t1_hit'] else ''} &nbsp;|&nbsp; <b>T1</b> {sig['t1']:.2f} &nbsp;|&nbsp; "
            f"<b>T2</b> {sig['t2']:.2f} &nbsp;|&nbsp; <b>LTP</b> {ltp:.2f}</div>"
            f"<div class='m'>Why: {html.escape(sig.get('why') or '')}</div>{_check_pills(checks)}"
            f"<div class='m'>Exit if: premium hits SL or T2 · {sig['index']} goes {side} {sig['spot_invalid']:,.0f} · "
            f"momentum or build-up turns the other way · 3:00 PM. At T1 take part profit and move the stop to cost.</div></div>",
            unsafe_allow_html=True)
    if not open_calls:
        st.caption("No open call right now.")


def _smap(sty, fn, cols):
    return (sty.map if hasattr(sty, "map") else sty.applymap)(fn, subset=cols)


def _render_call_history(book, now_ist):
    st.markdown("### 📒 Call history")
    f1, f2, f3 = st.columns(3)
    idx_f = f1.selectbox("Index", ["All", *oc.CALL_INDICES], key="oc_hist_index")
    type_f = f2.selectbox("Type", ["All", "CE", "PE"], key="oc_hist_type")
    all_days = f3.checkbox("All days", value=False, key="oc_hist_all")
    day = None if all_days else now_ist.date()
    hist = book.history(day, None if idx_f == "All" else idx_f, None if type_f == "All" else type_f)
    stt = book.stats(day)
    m = st.columns(4)
    m[0].metric("Calls", len(hist))
    m[1].metric("Closed / wins", f"{stt['closed']} / {stt['wins']}")
    m[2].metric("Open", stt["open"])
    m[3].metric("Net per lot (closed)", f"{stt['pnl_per_lot']:+,.0f}")
    bd = book.breakdown(day)
    if bd["Closed"].sum():
        st.dataframe(bd, hide_index=True, width="stretch")
    if len(hist):
        cols = {"date": "Date", "time": "Time", "index": "Index", "type": "Type", "symbol": "Contract", "zone": "Zone",
                "mom_roc": "Momentum %", "entry": "Entry", "sl": "SL", "t1": "T1", "t2": "T2", "spot_entry": "Spot at entry",
                "spot_invalid": "Index SL", "status": "Status", "exit_price": "Exit", "exit_time": "Exit time",
                "pnl_gross_per_lot": "Gross P&L", "charges_per_lot": "Charges", "slippage_per_lot": "Slippage",
                "pnl_per_lot": "P&L per lot"}
        table = hist[[c for c in cols if c in hist.columns]].rename(columns=cols)

        def pnl_c(v):
            return "" if not isinstance(v, (int, float)) or pd.isna(v) else \
                "color:#4ade80;font-weight:700" if v > 0 else "color:#f87171;font-weight:700" if v < 0 else ""

        def type_c(v):
            return "background-color:#14532d;color:#bbf7d0;font-weight:700" if v == "CE" else \
                "background-color:#7f1d1d;color:#fecaca;font-weight:700" if v == "PE" else ""

        def status_c(v):
            v = str(v)
            return ("background-color:#14532d;color:#bbf7d0" if v.startswith("TARGET") else
                    "background-color:#7f1d1d;color:#fecaca" if v.startswith(("SL", "INDEX")) else
                    "background-color:#1e3a5f;color:#bfdbfe" if v.startswith("OPEN") else "background-color:#3b2f0b;color:#fde68a")

        sty = _smap(table.style, type_c, ["Type"])
        if "P&L per lot" in table.columns:
            sty = _smap(sty, pnl_c, ["P&L per lot"])
        sty = _smap(sty, status_c, ["Status"])
        st.dataframe(sty, hide_index=True, width="stretch", height=min(60 + 36 * len(table), 420))
        st.download_button("Download call history (CSV)",
                           pd.DataFrame(book.signals).drop(columns=["checks"], errors="ignore").to_csv(index=False).encode("utf-8"),
                           file_name=f"option_call_history_{now_ist:%Y%m%d}.csv", mime="text/csv", key="oc_hist_dl")
    else:
        st.caption("No calls match this filter.")
    st.caption("P&L per lot is NET: gross minus estimated brokerage and statutory charges (rates from 1 Apr 2026) and "
               f"{oc.DEFAULT_SLIPPAGE_PER_UNIT:.2f} per unit slippage each way. Check the rates against your broker's contract note. "
               f"Saved to option_call_history.json/.csv next to the app. Risk controls: max {oc.MAX_CALLS_PER_INDEX_DAY} calls per index per "
               f"day, pause after {oc.PAUSE_AFTER_LOSSES} losses in a row, no new calls after {oc.EXPIRY_DAY_LAST_CALL:%H:%M} on expiry day. "
               "Stops and targets are checked at each refresh, so a fast spike between refreshes can be missed. Paper analysis, not advice.")


# ----------------------------------------------------------------------------------------------- hedge and calendar panels
_PLAN_COLORS = {"Protection": "#1e3a5f", "Collar": "#4a2c6b", "Debit spread": "#5c4a12", "Credit spread": "#1f5136",
                "Calendar": "#0f4f55"}


def _plan_fmt(v):
    return f"{v:,.0f}" if isinstance(v, (int, float)) and not pd.isna(v) else v


def _style_plan(df):
    """Colour the plan table: type chips, cost red (you pay) / green (you receive), margin hint, amber adjustment column."""
    def kind_c(v):
        return f"background-color:{_PLAN_COLORS.get(v, '#222')};color:#ffffff;font-weight:600"

    def cost_c(v):
        if not isinstance(v, (int, float)):
            return ""
        return "color:#f87171;font-weight:600" if v > 0 else "color:#4ade80;font-weight:600" if v < 0 else ""

    def margin_c(v):
        v = str(v)
        return "color:#4ade80" if v.startswith("None") else "color:#fbbf24" if v.startswith(("Low", "Reduced")) else "color:#f87171"

    def adj_c(v):
        return "background-color:#3b2f0b;color:#fcd34d"

    sty = _smap(df.style, kind_c, ["Type"])
    sty = _smap(sty, cost_c, ["Cost / lot (₹)"])
    sty = _smap(sty, margin_c, ["Margin"])
    sty = _smap(sty, adj_c, ["When to adjust"])
    nums = [c for c in ("Cost / lot (₹)", "Max loss / lot (₹)", "Lots in budget", "Capital at risk (₹)") if c in df.columns]
    return sty.format({c: _plan_fmt for c in nums}, na_rep="-")


def _kite_margin(kite, exchange, legs, lots, lot):
    """Exact margin for a basket from Kite's margin API: (without hedge benefit, with hedge benefit) in rupees."""
    if not hasattr(kite, "basket_order_margins"):
        raise RuntimeError("this kiteconnect version has no margin API: update it with  pip install -U kiteconnect")
    orders = [{"exchange": exchange, "tradingsymbol": l["symbol"], "transaction_type": l["action"], "variety": "regular",
               "product": "NRML", "order_type": "LIMIT", "quantity": int(lots * lot), "price": round(float(l["premium"]), 2)}
              for l in legs]
    res = kite.basket_order_margins(orders, consider_positions=False)
    ini = (res.get("initial") or {}).get("total")
    fin = (res.get("final") or {}).get("total")
    if ini is None:
        ini = sum((o.get("total") or 0) for o in res.get("orders", []))
    return ini, fin


def _render_margin(state, kite, exch, orders_map, lot, default_lots, key, now_ist):
    """Exact margin from Kite for one chosen strategy (a button: Kite is asked only when pressed)."""
    st.markdown("**Exact margin from Kite (hedging lowers it)**")
    m1, m2, m3 = st.columns([2, 1, 1])
    pick = m1.selectbox("Strategy", list(orders_map), key=f"{key}_mg_pick")
    lots_m = m2.number_input("Lots", min_value=1, max_value=500, value=max(1, int(default_lots or 1)), key=f"{key}_mg_lots")
    if m3.button("Get margin from Kite", key=f"{key}_mg_btn"):
        try:
            ini, fin = _kite_margin(kite, exch, orders_map[pick], lots_m, lot)
            state[f"{key}_margin"] = {"name": pick, "lots": lots_m, "ini": ini, "fin": fin, "time": now_ist}
        except Exception as e:
            state[f"{key}_margin"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    mg = state.get(f"{key}_margin")
    if mg and "error" in mg:
        st.warning(f"Could not get the margin from Kite: {mg['error']}")
    elif mg:
        fin_txt = "n/a" if mg["fin"] is None else f"₹{mg['fin']:,.0f}"
        st.success(f"{mg['name']} x {mg['lots']} lot(s): margin with the hedge benefit {fin_txt}; "
                   f"each leg on its own would need ₹{mg['ini']:,.0f} (as of {mg['time']:%H:%M:%S}).")
    st.caption("Plain rule: buying an option needs no margin (only the premium). A sold option needs margin, but when it is "
               "covered by a bought option (spreads, calendar) the exchange asks for far less than for a naked short. "
               "The button asks Kite for the exact figure.")


def _render_hedge_plan(state, kite, index, chain, spot, atm, step, view, expiry, now_ist, exposure, budget, default_lots):
    """ONE colour-coded table of the hedge structures with strikes, expiry, cost, lots in the budget, margin and when to adjust."""
    lot = int(chain["lot"].iloc[0])
    exch = oc.INDEX_CONFIG[index]["exchange"]
    st.markdown("**All hedge structures**")
    rows, payoffs = hg.build_structures(chain, spot, atm, step, view.get("support"), view.get("resistance"),
                                        view.get("direction"), exposure, budget)
    recs, orders_map = [], {}
    for r in rows:
        kind = hg.kind_of(r["Structure"])
        ml = r["Max loss / lot (alone)"]
        recs.append({"Strategy": r["Structure"], "Type": kind, "Strikes": r["Legs"], "Expiry": f"{expiry:%d %b}",
                     "Cost / lot (₹)": r["Net premium / lot"],
                     "Max loss / lot (₹)": "Limited only with exposure" if ml == "unlimited" else ml,
                     "Lots in budget": r["Lots in capital"], "Capital at risk (₹)": r["Capital at risk"],
                     "Margin": hg.MARGIN_HINT[kind], "When to adjust": hg.adjustment(r["Structure"], r["_legs"], spot)})
        orders_map[r["Structure"]] = r["_legs"]
    if not recs:
        st.info("Not enough option prices in the window to build the plan.")
        return
    df = pd.DataFrame(recs)
    st.dataframe(_style_plan(df), hide_index=True, width="stretch", height=min(60 + 38 * len(df), 520))
    st.caption("Colours: blue = protection, purple = collar, amber = debit spread, green = credit spread. "
               "Cost: red = you pay, green = you receive. Lots in budget = how many lots fit inside your hedge budget by the "
               "worst-case loss. The amber column says when to adjust, with index levels. Rules of thumb, paper analysis, not advice.")
    with st.expander("P&L at expiry if the index moves (per lot)", expanded=False):
        st.dataframe(hg.scenario_table(payoffs, spot, exposure, lot), hide_index=True, width="stretch")
        st.caption("Hedge rows include 1 lot of your exposure.")
    _render_margin(state, kite, exch, orders_map, lot, default_lots, "hg", now_ist)


def _render_hedge(state, kite, index, chain, spot, atm, step, view, expiry, contracts, expiries, now_ist):
    """Simple hedge card: your exposure and your budget in, ONE recommendation out. Nothing is ordered."""
    st.markdown("### 🛡️ Hedge your index exposure")
    lot = int(chain["lot"].iloc[0])
    notional = spot * lot
    c1, c2, c3 = st.columns(3)
    side = c1.radio("Your exposure", ["Long (I lose if the market falls)", "Short (I lose if the market rises)"], key="hg_side")
    exposure = "long" if side.startswith("Long") else "short"
    amount = c2.number_input("Exposure to protect (₹)", min_value=10_000, max_value=100_000_000,
                             value=int(round(notional, -4)), step=50_000, key="hg_amt")
    budget = c3.number_input("Hedge budget (₹): the most you will spend", min_value=1_000, max_value=10_000_000,
                             value=500_000, step=50_000, key="hg_cap5")
    rows, payoffs = hg.build_structures(chain, spot, atm, step, view.get("support"), view.get("resistance"),
                                        view.get("direction"), exposure, budget)
    rec = hg.recommend(rows, payoffs, spot, lot, exposure, amount, budget)
    days_left = (expiry - now_ist.date()).days
    st.caption(f"1 lot of {index} = {lot} x {spot:,.0f} = ₹{notional:,.0f}. Your exposure is {rec['lots_needed']:.2f} lots.")

    if rec["status"] == "too_small":
        cost = rec.get("one_lot_cost")
        st.warning(f"Your exposure of ₹{amount:,.0f} is smaller than one {index} lot (₹{notional:,.0f}). The smallest hedge, 1 lot, "
                   f"would cover {rec['coverage']:.1f} times your exposure"
                   + (f" and cost about ₹{cost:,.0f}" if cost else "")
                   + ". That is not a hedge any more: if the market moves your way you would lose the premium, and if it moves "
                     "against you the hedge would earn far more than you lose. Index options only hedge exposures of roughly one lot "
                     "or more. Raise the exposure amount if you really hold that much, or hedge the position another way "
                     "(smaller size, a stop-loss).")
    elif rec["status"] == "over_budget":
        st.warning(f"Even the cheapest hedge costs about ₹{rec['cheapest_cost']:,.0f}, above your budget of ₹{budget:,.0f}. Raise the budget.")
    elif rec["status"] != "ok":
        st.info("Not enough option prices in the window to recommend a hedge right now.")
    else:
        lots = rec["hedge_lots"]
        why = {"protective": "Works like insurance: if the market moves against you, this option gains and cancels most of your loss. "
                             "The cost is the most you can lose on the hedge.",
               "collar": "Almost free: the option you sell pays for the one you buy. The price of that is that your gains stop beyond "
                         "the strike you sold.",
               "spread": "Cheaper insurance, but it stops protecting beyond the second strike."}[rec["kind"]]
        cheaper = ""
        if rec["alt"]:
            a = rec["alt"]
            cheaper = (f"<div class='m'>Cheaper option: {a['name']} ({a['legs']}), cost ₹{a['cost']:,.0f}, "
                       f"worst case ₹{a['worst']:,.0f} for {lots} lot(s).</div>")
        roll_by = hg.calendar_exit_by(expiry, now_ist.date())
        st.markdown(
            f"<div class='oc-box blue'><div class='t'>RECOMMENDATION · expiry {expiry:%d %b} · roll or exit by {roll_by:%a %d %b}</div>"
            f"<div class='h'>{rec['name']} x {lots} lot(s)</div>"
            f"<div><b>Trade:</b> {rec['legs']}, {lots} lot(s) = {lots * lot} units</div>"
            f"<div><b>Cost:</b> ₹{rec['cost']:,.0f} ({rec['cost_pct']:.2f}% of your exposure)"
            f"{' (you receive money)' if rec['cost'] < 0 else ''}</div>"
            f"<div><b>Worst case with the hedge:</b> about ₹{rec['worst_hedged']:,.0f} loss, even if {index} moves 10% against you "
            f"(without the hedge: ₹{rec['worst_unhedged']:,.0f})</div>"
            f"<div class='m'>{why}</div>{cheaper}</div>", unsafe_allow_html=True)
        st.markdown("**Your P&L at expiry if the index moves**")
        st.dataframe(rec["scenarios"].rename_axis("Index move"), width="stretch")
        if days_left <= 1:
            st.warning(f"This expiry is {'today' if days_left <= 0 else 'tomorrow'}: the hedge ends very soon. For longer "
                       "protection choose a later expiry in the Expiry box above.")
        st.caption("Recommendation rule: size = exposure / lot value; among hedges that fit the budget, the one with the smallest "
                   "worst case (index +/-10%). Sold options (collar) need margin. Prices are LTP; real fills are "
                   "a little worse. Paper analysis, not advice.")
    _render_hedge_plan(state, kite, index, chain, spot, atm, step, view, expiry, now_ist,
                       exposure, budget, rec.get("hedge_lots") if rec.get("status") == "ok" else 1)


def _render_calendar(state, kite, index, chain, spot, atm, step, view, expiry, contracts, expiries, now_ist):
    """Calendar spread panel: ONE recommended trade with both expiries and the date to cut it, plus the full table."""
    st.markdown("### 📅 Calendar spread")
    lot = int(chain["lot"].iloc[0])
    exch = oc.INDEX_CONFIG[index]["exchange"]
    budget = st.number_input("Calendar budget (₹): the most you will spend", min_value=1_000, max_value=10_000_000,
                             value=100_000, step=10_000, key="cal_budget")
    later = [e for e in expiries if e > expiry][:2]
    if not later:
        st.info("No later expiry is listed for this index, so a calendar spread cannot be built.")
        return
    dn, up = hg.wall_strikes(chain, spot, atm, step, view.get("support"), view.get("resistance"))
    specs, seen = [], set()
    for far in later:
        for ty, k, tag in (("PE", atm, "ATM"), ("CE", atm, "ATM"), ("PE", dn, "support"), ("CE", up, "resistance")):
            near_row = chain[(chain["type"] == ty) & (chain["strike"] == k)]
            far_c = contracts[(contracts["expiry"] == far) & (contracts["strike"] == k) & (contracts["instrument_type"] == ty)]
            if near_row.empty or far_c.empty or (far, ty, k) in seen:
                continue
            seen.add((far, ty, k))
            specs.append((far, ty, float(k), tag, near_row.iloc[0], far_c.iloc[0]["tradingsymbol"]))
    syms = tuple(sorted({x[5] for x in specs}))
    cache = state.setdefault("cal_cache", {})
    hit = cache.get(syms)
    far_prices = {}
    try:
        if specs:      # ONE Kite quote call for every far leg
            if not hit or time.time() - hit[0] > 30:
                _oc_quote_gap(state)
                q = kite.quote([f"{exch}:{x}" for x in syms])
                cache[syms] = hit = (time.time(), {x: (q.get(f"{exch}:{x}") or {}).get("last_price") for x in syms})
            far_prices = hit[1]
    except Exception as e:
        st.warning(f"Could not price the calendar spreads: {type(e).__name__}: {str(e)[:150]}")
        return
    cands, recs, orders_map = [], [], {}
    for far, ty, k, tag, near_row, far_sym in specs:
        near_p, far_p = float(near_row["ltp"] or 0), far_prices.get(far_sym)
        cal = hg.calendar_spread(ty, k, near_p, far_p, spot, hg.years_to(expiry, now_ist), hg.years_to(far, now_ist), lot, budget)
        if not cal:
            continue
        name = f"Calendar {ty} {k:,.0f} ({tag}) {expiry:%d %b}/{far:%d %b}"
        exit_by = hg.calendar_exit_by(expiry, now_ist.date())
        cands.append({"name": name, "type": ty, "strike": k, "tag": tag, "near_expiry": expiry, "far_expiry": far, "cal": cal,
                      "exit_by": exit_by, "near_sym": near_row["symbol"], "far_sym": far_sym, "near_p": near_p, "far_p": far_p})
        recs.append({"Strategy": name, "Type": "Calendar",
                     "Strikes": f"SELL {k:,.0f} {ty} {expiry:%d %b} + BUY {k:,.0f} {ty} {far:%d %b}",
                     "Expiry": f"{expiry:%d %b} / {far:%d %b}", "Cost / lot (₹)": cal["debit_per_lot"],
                     "Max loss / lot (₹)": cal["max_loss_per_lot"], "Lots in budget": cal["lots"],
                     "Capital at risk (₹)": cal["lots"] * cal["max_loss_per_lot"], "Exit by": f"{exit_by:%a %d %b}",
                     "Margin": hg.MARGIN_HINT["Calendar"],
                     "When to adjust": hg.adjustment("Calendar", [{"strike": k}], spot, k)})
        orders_map[name] = [{"action": "SELL", "symbol": near_row["symbol"], "premium": near_p},
                            {"action": "BUY", "symbol": far_sym, "premium": far_p}]
    if not cands:
        st.info("Could not price any calendar spread right now (far-expiry quotes missing).")
        return
    rec = hg.recommend_calendar([c for c in cands if c["tag"] == "ATM"], budget)   # a calendar is a pin / range trade: recommend ATM only
    if rec["status"] == "over_budget":
        st.warning(f"Even the cheapest calendar spread risks about ₹{rec['cheapest']:,.0f} per lot, above your budget of ₹{budget:,.0f}.")
    elif rec["status"] == "ok":
        b = rec["best"]
        cal = b["cal"]
        sc = cal["scenarios"]
        m = lambda v: f"{'−' if v < 0 else ''}₹{abs(v):,.0f}"
        days_near = (b["near_expiry"] - now_ist.date()).days
        k = b["strike"]
        note = ""
        if view.get("direction") in ("BULLISH", "BEARISH"):
            note = (f"<div class='m'>Note: the OI view is {view['direction']}. A calendar earns when the index stays near the strike, "
                    "so it suits range days better than strong trend days.</div>")
        st.markdown(
            f"<div class='oc-box teal'><div class='t'>RECOMMENDED CALENDAR · near expiry {b['near_expiry']:%d %b} · far expiry {b['far_expiry']:%d %b}</div>"
            f"<div class='h'>SELL {k:,.0f} {b['type']} {b['near_expiry']:%d %b} &nbsp;+&nbsp; BUY {k:,.0f} {b['type']} {b['far_expiry']:%d %b}</div>"
            f"<div><b>Debit:</b> ₹{cal['debit_per_lot']:,.0f} per lot (this is also the most you can lose) · "
            f"<b>Lots in budget:</b> {cal['lots']}</div>"
            f"<div><b>Estimated P&L at the near expiry:</b> index flat {m(sc['0%'])} · -1% / +1%: {m(sc['-1%'])} / {m(sc['+1%'])} · "
            f"-3% / +3%: {m(sc['-3%'])} / {m(sc['+3%'])}</div>"
            f"<div style='margin-top:6px'><b>Cut the trade:</b> by <b>{b['exit_by']:%A %d %b}</b> "
            f"(near expiry is in {days_near} day{'s' if days_near != 1 else ''}), "
            f"or earlier if {index} closes outside <b>{k * 0.99:,.0f} to {k * 1.01:,.0f}</b>.</div>"
            f"<div class='m'>Why this one: best estimated reward per rupee at risk among the ATM calendars tested (puts and calls, two far expiries). "
            f"Black-Scholes estimate, real P&L will differ.</div>{note}</div>", unsafe_allow_html=True)
    df = pd.DataFrame(recs)
    st.dataframe(_style_plan(df), hide_index=True, width="stretch", height=min(60 + 38 * len(df), 520))
    st.caption("All calendar spreads tested (ATM and the OI walls, two far expiries; only ATM ones are recommended). Cost: red = you pay. "
               "Exit by = the weekday before the near expiry (exchange holidays not considered). Paper analysis, not advice.")
    with st.expander("Estimated P&L at the near expiry if the index moves (per lot)", expanded=False):
        st.dataframe(pd.DataFrame([{"Structure": c["name"], **c["cal"]["scenarios"]} for c in cands]), hide_index=True, width="stretch")
    best_lots = rec["best"]["cal"]["lots"] if rec["status"] == "ok" else 1
    _render_margin(state, kite, exch, orders_map, lot, best_lots, "cal", now_ist)


def _render_more_analytics(window, full, view, spot, atm, step, expiry, now_ist, state, index):
    """Data quality, top-5 OI walls and model-derived IV / Greeks / spread: everything the compact view hides."""
    st.markdown("**Data quality**")
    q = view["data_quality"]
    q_all = oc.data_quality_report(window)
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Status", q["status"], help=f"Judged on {q.get('scope', '')}: this is what the call gate uses.")
    d2.metric("Valid quotes", f"{q['coverage_pct']:.0f}%", f"{q['valid_quotes']}/{q['rows']} (core)")
    d3.metric("Stale / no timestamp", f"{q['stale_quotes']} / {q['unknown_timestamps']}", help=f"Stale = older than {oc.QUOTE_STALE_S} s")
    d4.metric("Whole window valid", f"{q_all['coverage_pct']:.0f}%", help="Far strikes are often illiquid; they do not block calls.")
    err = state.get("full_err", {}).get((index, expiry))
    if full is None:
        st.warning(f"Full-expiry chain not available ({err or 'not loaded yet'}): PCR, Max Pain and walls use the ATM window only.")
    else:
        st.caption(f"PCR, Max Pain and OI walls use all {len(full) // 2} strikes of this expiry (refreshed about every {FULL_CHAIN_S} s).")
    st.markdown("**Top 5 OI strikes (whole expiry)**")
    conc = view.get("oi_concentration") or {"CE": [], "PE": []}
    w1, w2 = st.columns(2)
    for col, side, title in ((w1, "CE", "Call OI (resistance side)"), (w2, "PE", "Put OI (support side)")):
        rows = conc.get(side) or []
        if rows:
            t = pd.DataFrame(rows).rename(columns={"strike": "Strike", "oi": "OI", "oi_change": "OI change",
                                                   "oi_change_pct": "OI chg %", "distance_pct": "From spot %"})
            col.caption(title)
            col.dataframe(t.style.format({"Strike": "{:,.0f}", "OI": "{:,.0f}", "OI change": "{:,.0f}", "OI chg %": "{:+.1f}",
                                          "From spot %": "{:+.2f}"}, na_rep="-"), hide_index=True, width="stretch")
    st.markdown("**IV, Greeks and bid-ask (ATM ±3 strikes, model-derived)**")
    core = window[(window["strike"] - atm).abs() <= 3 * step]
    try:
        met = oc.add_option_metrics(core, spot, expiry, now_ist)
        wide = oc.wide_view(met)
        want = ["Strike"]
        for side in ("CE", "PE"):
            want += [f"{side} {c}" for c in ("bid", "ask", "spread_pct", "iv_pct", "delta", "gamma", "theta_per_day", "vega_per_iv_point")]
        t = wide[[c for c in want if c in wide.columns]]
        fmt = {c: "{:.2f}" for c in t.columns if c != "Strike"} | {"Strike": "{:,.0f}"}
        st.dataframe(t.style.format(fmt, na_rep="-"), hide_index=True, width="stretch")
        st.caption("IV and Greeks are Black-Scholes estimates solved from the bid-ask midpoint (or LTP), 6% rate, no dividends, expiry 15:30 IST: "
                   "they are not exchange figures. theta is per day, vega per 1 IV point. spread_pct = bid-ask spread as % of mid.")
    except Exception as e:
        st.caption(f"IV / Greeks unavailable: {type(e).__name__}: {str(e)[:100]}")


def _bt_worker(kite, box, params):
    """Runs the replay in a background thread so the 30 s auto-refresh cannot interrupt it. Touches only `box` (a plain dict)."""
    try:
        box["result"] = bt.run_backtest(kite, tuple(oc.CALL_INDICES), params["days"], params["max_dte"], 0, params["confirm"],
                                        True, progress=lambda t: box.__setitem__("progress", t), stop=lambda: box.get("cancel", False))
        box["status"] = "done"
    except Exception as e:
        box["status"], box["error"] = "error", f"{type(e).__name__}: {str(e)[:200]}"


def _render_backtest_panel(state, kite):
    """Replay of the live strategy on Kite history: trades, wins, losses and CSV downloads. Paper only."""
    import threading
    box = state.setdefault("bt", {"status": "idle"})
    st.caption("Replays the live rules (momentum + option chain checks, 25% stop, T1/T2, reversals, 3:00 PM exit, costs) on Kite's "
               "5-minute history. Kite lists only live contracts, so past days use the nearest still-listed expiry and the sample "
               "is short: read it as indicative, not proof. No orders are placed.")
    c1, c2, c3 = st.columns(3)
    days = c1.number_input("Trading days", 3, 30, 10, key="bt_days")
    max_dte = c2.number_input("Max days to expiry", 1, 30, 7, key="bt_dte", help="Days further from expiry than this are skipped.")
    confirm = c3.radio("Entry confirmation", ["next-bar", "immediate"], horizontal=True, key="bt_conf",
                       help="next-bar waits one more 5-minute bar after the checks pass (closest to the live 60 s rule).")
    running = box.get("status") == "running"
    if st.button("Cancel" if running else "▶ Run backtest", key="bt_run", type="primary"):
        if running:
            box["cancel"] = True
        else:
            box.clear()
            box.update(status="running", progress="starting", started=time.time())
            threading.Thread(target=_bt_worker, args=(kite, box, {"days": int(days), "max_dte": int(max_dte), "confirm": confirm}),
                             daemon=True).start()
            running = True
    if running:
        st.info(f"Running: {box.get('progress')} · {time.time() - box.get('started', time.time()):.0f}s (keeps going in the background; the page refreshes itself)")
        return
    if box.get("status") == "error":
        st.error(f"Backtest failed: {box.get('error')}")
        return
    res = box.get("result")
    if not res:
        return
    st.success(bt.summary_text(res))
    s = res["summary"]
    if s.get("trades"):
        m = st.columns(5)
        m[0].metric("Trades", s["trades"]); m[1].metric("Wins", s["wins"]); m[2].metric("Losses", s["losses"])
        m[3].metric("Win rate", f"{s['win_rate_pct']:.1f}%"); m[4].metric("Net P&L / lot", f"{s['net_pnl_per_lot']:+,.0f}")
    for title, key in (("By index", "by_index"), ("By exit reason", "by_exit"), ("By day", "by_day"), ("Data coverage", "coverage")):
        if not res[key].empty:
            st.markdown(f"**{title}**")
            st.dataframe(res[key], hide_index=True, width="stretch")
    for n in res["notes"]:
        st.caption(n)
    if not res["trades"].empty:
        st.download_button("⬇ Trades CSV", res["trades"].to_csv(index=False).encode("utf-8"), "backtest_trades.csv", "text/csv", key="bt_dl1")
        summ = pd.DataFrame([(k, v) for k, v in s.items()] + [(f"param.{k}", v) for k, v in res["params"].items()], columns=["metric", "value"])
        st.download_button("⬇ Summary CSV", summ.to_csv(index=False).encode("utf-8"), "backtest_summary.csv", "text/csv", key="bt_dl2")


def _render_chain_panel(chain_all, shown, atm, spot, bcol, intraday, n_prev, step, index, full_chain, view, expiry, now_ist, state):
    """Compact chain plus the full table, OI chart and analytics. Shown only after the Option Chain button is clicked."""
    st.markdown(_chain_html(shown, atm, spot, bcol), unsafe_allow_html=True)
    st.caption("Green side = calls, red side = puts, brighter = in the money. Build-up: Long Build-up and Short Covering are "
               "buying pressure on that option, Short Build-up and Long Unwinding are selling pressure. "
               f"Updated {now_ist:%H:%M:%S} IST.")

    with st.expander("More: full chain, open interest and build-up counts"):
        full = chain_all[(chain_all["strike"] >= atm - n_prev * step) & (chain_all["strike"] <= atm + n_prev * step)]
        wide = oc.wide_view(full)
        pick = {"CE LTP": "CE ltp", "CE OI": "CE oi", "CE OI chg": "CE oi_chg", "CE Build-up": f"CE {bcol}",
                "Strike": "Strike", "PE Build-up": f"PE {bcol}", "PE OI chg": "PE oi_chg", "PE OI": "PE oi", "PE LTP": "PE ltp"}
        if intraday:
            wide["CE oi_chg"] = full[full["type"] == "CE"].set_index("strike")["i_oi_chg"].reindex(wide["Strike"]).values
            wide["PE oi_chg"] = full[full["type"] == "PE"].set_index("strike")["i_oi_chg"].reindex(wide["Strike"]).values
        table = pd.DataFrame({k: wide[v] for k, v in pick.items()})
        for col in ("CE OI", "PE OI", "CE OI chg", "PE OI chg"):
            table[col] = pd.to_numeric(table[col], errors="coerce").round(0)
        for side in ("CE", "PE"):
            by = full[full["type"] == side].set_index("strike")
            table[f"{side} OI 30m %"] = by["i30_oi_chg_pct"].reindex(wide["Strike"]).values
            table[f"{side} depth"] = by["depth_imb"].reindex(wide["Strike"]).values
            table[f"{side} vs VWAP %"] = by["vs_vwap_pct"].reindex(wide["Strike"]).values
        table = table[["CE LTP", "CE vs VWAP %", "CE depth", "CE OI 30m %", "CE OI", "CE OI chg", "CE Build-up", "Strike",
                       "PE Build-up", "PE OI chg", "PE OI", "PE OI 30m %", "PE depth", "PE vs VWAP %", "PE LTP"]]

        def paint(row):
            styles = [""] * len(row)
            for i, name in enumerate(table.columns):
                if "Build-up" in name and row[name] in _BUILD_TONE:
                    styles[i] = f"color:{_BUILD_TONE[row[name]]};font-weight:600"
                if name == "Strike":
                    styles[i] = "font-weight:700;background:#1d2a3d" + (";color:#60a5fa" if row[name] == atm else "")
            return styles
        st.dataframe(table.style.apply(paint, axis=1).format(
            {c: "{:,.0f}" for c in ("CE OI", "PE OI", "CE OI chg", "PE OI chg", "Strike")}
            | {"CE LTP": "{:.2f}", "PE LTP": "{:.2f}", "CE OI 30m %": "{:+.1f}", "PE OI 30m %": "{:+.1f}",
               "CE depth": "{:+.2f}", "PE depth": "{:+.2f}", "CE vs VWAP %": "{:+.1f}", "PE vs VWAP %": "{:+.1f}"},
            na_rep="-"), hide_index=True, width="stretch", height=min(60 + 36 * len(table), 560))
        ce = full[full["type"] == "CE"].set_index("strike")["oi"].fillna(0)
        pe = full[full["type"] == "PE"].set_index("strike")["oi"].fillna(0)
        fig = go.Figure([go.Bar(x=pe.index, y=pe.values, name="PE OI", marker_color="#22c55e"),
                         go.Bar(x=ce.index, y=ce.values, name="CE OI", marker_color="#ef4444")])
        fig.update_layout(barmode="group", height=260, margin=dict(l=40, r=10, t=10, b=30), paper_bgcolor="#10141b",
                          plot_bgcolor="#10141b", font=dict(color="#93a0b4", size=11),
                          legend=dict(orientation="h", y=1.12), yaxis=dict(gridcolor="#222a36"), xaxis=dict(type="category"))
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=f"oc_chart_{index}")
        st.caption(f"OI chg is {'since the earlier snapshot' if intraday else 'vs previous close'}; OI 30m % is vs about 30 minutes ago. "
                   "Depth = buy minus sell quantity over 5 levels (+1 all buyers, -1 all sellers); VWAP % = premium vs the contract's day average. "
                   "BUY ideas risk the premium paid; this app does not place orders.")
        _render_more_analytics(chain_all, full_chain, view, spot, atm, step, expiry, now_ist, state, index)


# ----------------------------------------------------------------------------------------------- the tab
def render_option_chain_tab(kite_mgr):
    st.markdown(OC_CSS, unsafe_allow_html=True)
    if not (kite_mgr.is_authenticated and kite_mgr.kite is not None):
        st.info("Log in to Kite Connect in the sidebar. The option chain uses live Kite quotes and open interest.")
        return
    state = _oc_state()
    state.setdefault("book", oc.SignalBook(OC_SIGNAL_FILE))
    _oc_run_calls(kite_mgr, state, state["book"], now_indian())      # NIFTY and SENSEX, whichever index is displayed
    _oc_fib_refresh(kite_mgr.kite, state, now_indian())                 # Fib 0.50 status of all three indices
    _flush_notifications(state)
    c1, c2, c3 = st.columns([1, 1, 1.4])
    index = c1.selectbox("Index", list(oc.INDEX_CONFIG), key="oc_index")
    basis = c3.radio("Build-up basis", ["Intraday", "Vs previous day"], horizontal=True, key="oc_basis",
                     help="Intraday compares with a snapshot taken 10+ minutes ago. Previous day compares with yesterday's closing OI.")
    kite = kite_mgr.kite
    cfg = oc.INDEX_CONFIG[index]
    n_show, n_prev = 5, 6
    try:
        if index not in state["contracts"]:
            with st.spinner(f"Loading {index} contracts from Kite..."):
                state["contracts"][index] = (now_indian().date(), oc.load_contracts(kite, index))
        loaded_on, contracts = state["contracts"][index]
        if loaded_on != now_indian().date():
            state["contracts"].pop(index)
            st.rerun()
        expiries = oc.list_expiries(contracts, now_indian().date())
        if not expiries:
            st.warning(f"No live {index} option expiries found.")
            return
        expiry = c2.selectbox("Expiry", expiries, format_func=lambda d: d.strftime("%d %b %Y"), key="oc_expiry")

        # ONE quote call per refresh: the index plus the whole window (Kite limit is about 1 quote call per second)
        wide_n = 12
        win_key = (index, expiry, wide_n)
        saved = state["window"].get(win_key)
        spot_q = None
        if saved:
            _oc_quote_gap(state)
            quotes = oc.fetch_quotes(kite, cfg["exchange"], saved["df"]["tradingsymbol"].tolist(), [cfg["spot_key"], oc.VIX_KEY])
            spot_q = oc.parse_spot(quotes, index)
        if not saved or not spot_q or not spot_q["ltp"] or abs(spot_q["ltp"] - saved["center"]) > 3 * cfg["step"]:
            _oc_quote_gap(state)
            spot_q = oc.fetch_spot(kite, index)
            if not spot_q["ltp"]:
                st.warning("Kite returned no index price.")
                return
            wdf, atm = oc.select_window(contracts, expiry, spot_q["ltp"], wide_n)
            saved = {"df": wdf, "atm": atm, "center": atm}
            state["window"][win_key] = saved
            _oc_quote_gap(state)
            quotes = oc.fetch_quotes(kite, cfg["exchange"], wdf["tradingsymbol"].tolist(), [cfg["spot_key"], oc.VIX_KEY])
            spot_q = oc.parse_spot(quotes, index)
        spot, atm, wdf = spot_q["ltp"], saved["atm"], saved["df"]
        state["vix"] = oc.parse_vix(quotes)
        all_strikes = sorted(contracts[contracts["expiry"] == expiry]["strike"].unique())
        near = wdf[(wdf["strike"] >= atm - n_prev * cfg["step"]) & (wdf["strike"] <= atm + n_prev * cfg["step"])]
        toks = [int(t) for t in near["instrument_token"]]
        missing = [t for t in toks if (now_indian().date(), t) not in state["prev_oi"]]
        if missing:
            with st.spinner(f"Loading previous-day open interest for {len(missing)} contracts (once per day)..."):
                oc.fetch_prev_oi(kite, missing, state["prev_oi"], now_indian().date())
        prev_oi = {t: state["prev_oi"].get((now_indian().date(), t)) for t in toks}
        _oc_seed_oi(kite, state, index, wdf, atm, cfg["step"], now_indian())
        chain_all = oc.build_chain(wdf, quotes, cfg["exchange"], prev_oi, state["snap"], atm, all_strikes)
    except Exception as e:
        st.error(f"Could not load the option chain: {type(e).__name__}: {str(e)[:200]}")
        return
    if not len(chain_all):
        st.warning("Kite returned no option quotes (market closed or contracts not yet listed).")
        return

    full_chain = _oc_full_chain(kite, index, expiry, contracts, state, atm, now_indian())
    view = oc.analyze(chain_all, spot, spot_q["change_pct"], atm, cfg["step"], full_chain=full_chain)
    book = state["book"]
    now_ist = now_indian()
    _oc_apply_levels(kite, state, index, view, spot, now_ist)
    have_int = view["intraday_score"] is not None
    intraday = (basis == "Intraday") and have_int
    bcol = "i_buildup" if intraday else "buildup"
    mom = (state.get("scan", {}).get(index) or {}).get("mom")
    fut = _oc_futures(kite, index, state, spot, now_ist)
    if index not in oc.CALL_INDICES and now_ist.weekday() < 5 and market_open():      # BANKNIFTY is not scanned in the background
        try:
            _oc_greek_update(state, index, chain_all, spot, atm, cfg["step"], expiry, mom, now_ist)
            _flush_notifications(state)
        except Exception as e:
            state.setdefault("greek_err", {})[index] = f"{type(e).__name__}: {str(e)[:100]}"
    shown = chain_all[(chain_all["strike"] >= atm - n_show * cfg["step"]) & (chain_all["strike"] <= atm + n_show * cfg["step"])]

    # ---- banner and cards
    cls = {"BULLISH": "oc-bull", "BEARISH": "oc-bear"}.get(view["direction"], "oc-flat")
    arrow = {"BULLISH": "▲ ", "BEARISH": "▼ "}.get(view["direction"], "◆ ")
    score_txt = "n/a" if view["score"] is None else f"{view['score']:+.2f}"
    st.markdown(
        f"<div class='oc-banner {cls}'><div><div class='oc-dir'>{arrow}{view['direction']}</div>"
        f"<div class='oc-sub'>OI strength: <b>{view['strength']}</b> · basis: {view['basis']} · score {score_txt}<br>"
        f"Evidence: <b>{view['evidence_quality']}</b> ({view['score_contracts_used']} contracts scored) · "
        f"quote data: <b>{view['data_quality']['status']}</b> ({view['data_quality'].get('scope', '')})</div></div>"
        f"<div class='oc-sub' style='text-align:right'>{html.escape(_mom_text(mom))}<br>"
        f"{index} · expiry {expiry:%d %b %Y} · lot {int(shown['lot'].iloc[0])}</div></div>", unsafe_allow_html=True)
    chg = spot_q["change_pct"]
    scope_txt = "full expiry" if view.get("pcr_scope") == "FULL_EXPIRY" else "ATM window only"
    fmt = lambda v: "n/a" if v is None else f"{v:,.0f}"
    cards = [
        _card(index, f"{spot:,.2f}", "n/a" if chg is None else f"{chg:+.2f}% today", "c-blue"),
        _card("ATM strike", f"{atm:,.0f}", f"step {cfg['step']}", "c-purple"),
        _card("Support", fmt(view.get("support_level") or view["support"]), _level_sub(view, "support"), "c-green"),
        _card("Resistance", fmt(view.get("resistance_level") or view["resistance"]), _level_sub(view, "resistance"), "c-red"),
        _card("PCR (OI)", "n/a" if view["pcr"] is None else f"{view['pcr']:.2f}", scope_txt, "c-amber"),
        _card("Max pain", fmt(view["max_pain"]), scope_txt + " · theoretical", "c-teal"),
    ]
    st.markdown(f"<div class='oc-cards'>{''.join(cards)}</div>", unsafe_allow_html=True)
    _render_futures_strip(fut, state, index)
    if basis == "Intraday" and not have_int:
        sd = (state.get("seed_stat") or {}).get(index)
        st.caption("Intraday build-up needs a reference snapshot 10+ minutes old. "
                   + (f"Loading today's OI history from Kite: {sd['done']} of {sd['total']} contracts done. " if sd and sd["done"] < sd["total"] else "")
                   + "Showing the previous-day basis until then.")
    lv = view.get("levels") or {}
    nxt = lambda zs: ", ".join(f"{z['price']:,.0f} ({' + '.join(z['sources'])})" for z in zs[1:])
    if nxt(lv.get("supports", [])) or nxt(lv.get("resistances", [])):
        st.caption(f"Next supports: {nxt(lv.get('supports', [])) or '-'}  ·  Next resistances: {nxt(lv.get('resistances', [])) or '-'}")

    # ---- Delta / Gamma alerts and momentum calls (always visible: they are what needs attention)
    _render_greek_alerts(state, now_ist)
    _render_calls(book, state, now_ist)

    # ---- everything else sits behind a button
    st.markdown("---")
    panel = state.get("panel")
    fib_live = sum(1 for v in (state.get("fib") or {}).values() if v.get("status") == "REVERSAL")
    buttons = [("chain", "🔗 Option Chain"), ("fib", "🧭 Fib 0.50" + (f" · {fib_live} live" if fib_live else "")),
               ("hedge", "🛡️ Hedge"), ("calendar", "📅 Calendar"), ("backtest", "📊 Backtest")]
    for col, (key, label) in zip(st.columns(5), buttons):
        if col.button(label, key=f"oc_btn_{key}", type="primary" if panel == key else "secondary", width="stretch"):
            state["panel"] = panel = None if panel == key else key
    st.caption("Click a button to open it, click again to close. Nothing is ordered; Kite is asked for extra prices only while the Hedge or Calendar panel is open.")
    try:
        if panel == "chain":
            _render_chain_panel(chain_all, shown, atm, spot, bcol, intraday, n_prev, cfg["step"], index, full_chain, view, expiry, now_ist, state)
        elif panel == "fib":
            _render_fib_panel(state, kite, now_ist, index, chain_all, atm)
        elif panel == "backtest":
            _render_backtest_panel(state, kite)
        elif panel in ("hedge", "calendar"):
            (_render_hedge if panel == "hedge" else _render_calendar)(state, kite, index, chain_all, spot, atm, cfg["step"], view,
                                                                      expiry, contracts, expiries, now_ist)
    except Exception as e:
        st.warning(f"This panel could not be built: {type(e).__name__}: {str(e)[:150]}")

    # ---- history
    st.markdown("---")
    _render_call_history(book, now_ist)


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

        st.markdown(TERMINAL_CSS, unsafe_allow_html=True)
        strip_slot = st.container()      # filled after the sidebar, once settings and positions are up to date
        if st.sidebar.button("🔄 Refresh now", key="manual_refresh_btn", width='stretch'):
            st.rerun()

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

        st.sidebar.header("⚙️ Trading Configuration")
        trader.selected_market = st.sidebar.selectbox("Market Type", MARKET_OPTIONS, key="market_type_select")
        
        # UPDATED: Universe Selection with All Stocks
        universe = st.sidebar.selectbox("Trading Universe", ["F&O Stocks", "All Stocks", "Nifty 50", "Nifty 100", "Midcap 150"], key="universe_select",
                                        help="F&O Stocks = ~218 liquid NSE derivative stocks (large + mid caps). All Stocks = F&O + Nifty 100 + Midcap 150.")
        
        # NEW: High Accuracy Toggle for All Universes
        enable_high_accuracy = True
        
        trader.auto_execution = st.sidebar.checkbox("Auto Execution", value=True, key="auto_execution_toggle")
        
        # NEW: Enhanced Risk Management Settings
        st.sidebar.subheader("🎯 Risk")
        trader.risk_per_trade = float(st.sidebar.number_input(
            "Risk per trade (₹)", min_value=100.0, max_value=50000.0, step=100.0,
            value=min(max(float(RISK_PER_TRADE), 100.0), 50000.0), key="risk_per_trade_input",
            help="Rupees lost if the original stop is hit, before charges (1R). Quantity is sized from this."))
        trader.daily_loss_limit = float(st.sidebar.number_input(
            "Daily loss limit (₹)", min_value=500.0, max_value=500000.0, step=500.0,
            value=min(max(float(DAILY_LOSS_LIMIT), 500.0), 500000.0), key="daily_loss_input",
            help="Once today's net result (closed + open, after charges) reaches this loss, no new trades today."))
        enable_signal_filtering = True
        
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
    
        trader.update_positions_pnl()     # exits first, so every panel shows the current state
        with strip_slot:
            render_status_strip(trader)

        # Enhanced Tabs with Kite Connect Live Charts
        tabs = st.tabs([
            "📈 Dashboard",
            "🚦 Signals",
            "🧭 Option Chain",
            "💰 Paper Trading",
            "📋 Trade History",
            "🔍 Backtest Gate",
            "📉 RSI Extreme",
        ])
    
        # Tab 1: Dashboard
        try:
            with tabs[0]:
                render_terminal_dashboard(trader)

            # Tab 2: Signals
        except Exception as _tab_e:
            with tabs[0]:
                st.error(f"Error rendering 'Dashboard' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[1]:
                st.subheader("Multi-Strategy BUY/SELL Signals")
                st.caption("Signals are decided on closed 15-minute candles and priced at the latest price. "
                           "A signal is dropped if price has already moved too far from the candle that produced it.")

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
                            if _d.get("watch"):
                                st.write("**Watchlist: the strategy fired, but the stock has too little backtest history to judge it (never traded)**")
                                st.dataframe(pd.DataFrame(_d["watch"]), hide_index=True, width="stretch")
                            st.caption("If 'raw signals from strategies' is 0, no stock currently meets any strategy's entry rule. "
                                       "If 'synthetic demo data' > 0, Yahoo Finance is failing and those stocks are skipped.")
                
                    if signals:
                        # Separate BUY and SELL signals
                        buy_signals = [s for s in signals if s["action"] == "BUY"]
                        sell_signals = [s for s in signals if s["action"] == "SELL"]
                    
                        st.success(f"✅ Found {len(buy_signals)} BUY signals and {len(sell_signals)} SELL signals (After quality filtering)")
                        from collections import Counter as _GradeCounter
                        _g = _GradeCounter(x.get("grade") or "-" for x in signals)
                        _m = st.columns(6)
                        _fn = (_d or {}).get("funnel", {})
                        _m[0].metric("Stocks scanned", _fn.get("symbols scanned", 0))
                        _m[1].metric("Raw signals", _fn.get("raw signals from strategies", 0))
                        _m[2].metric("Grade A", _g.get("A", 0))
                        _m[3].metric("Grade B", _g.get("B", 0))
                        _m[4].metric("Watch grade", _g.get("WATCH", 0))
                        _m[5].metric("Not enough evidence", len((_d or {}).get("watch", [])))
                    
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
                                "Grade": s.get("grade") or "-",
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
                        st.caption(f"Grade A = quality {sr.GRADE_A_MIN}+, B = {sr.GRADE_B_MIN}-{sr.GRADE_A_MIN - 1}, WATCH = {sr.GRADE_WATCH_MIN}-{sr.GRADE_B_MIN - 1}. "
                                   "Only A and B can be auto-executed. Grades rank today's setup; they are not a forecast.")
                    
                        # AUTO-EXECUTION: after a full scan, or on request. Blocked entries are logged with the reason.
                        if trader.auto_execution and (auto_exec_btn or (auto_generate and exec_signals)):
                            executed = trader.auto_execute_signals(signals if auto_exec_btn else exec_signals)
                            if executed:
                                st.success(f"✅ Auto-execution completed: {len(executed)} trades executed")
                                for msg in executed:
                                    st.write(f"✓ {msg}")
                                st.rerun()      # refresh to show new positions
                            else:
                                st.warning("No trades were auto-executed. See the Dashboard's signal panel for the reasons.")
                        elif trader.auto_execution:
                            st.info(f"Auto-execution is active. When a full scan completes, the best signals with quality score "
                                    f"≥ {AUTO_EXEC_MIN_QUALITY} are executed (ranked best-first across all stocks).")

                        if scan_done:
                            render_manual_execution(trader, signals[:5])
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
                            """.format(trader.data_manager.get_market_regime()))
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
                            if auto_exec_btn:
                                _ex = trader.auto_execute_signals(_ls["signals"])
                                if _ex:
                                    st.success(f"✅ Executed {len(_ex)} trades from the last scan")
                                    st.rerun()
                                else:
                                    st.warning("No trades executed from the last scan. See the Dashboard's signal panel for the reasons.")
                            render_manual_execution(trader, _ls["signals"][:5])
                        _ld = _ls.get("diag") or {}
                        with st.expander("🔎 Diagnostics of the last completed scan"):
                            st.write("**Funnel**", _ld.get("funnel", {}))
                            if _ld.get("rejections"):
                                st.write("**Rejected by quality filter**", _ld["rejections"])
                            if _ld.get("watch"):
                                st.write("**Watchlist: too little backtest history to judge (never traded)**")
                                st.dataframe(pd.DataFrame(_ld["watch"]), hide_index=True, width="stretch")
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
            with tabs[3]:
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
                        data = trader.data_manager.get_signal_data(symbol)
                        price = trader._live_close(symbol)
                        if price is None or data is None or bool(data.attrs.get("is_demo", False)):
                            raise ValueError("no real price for this stock right now")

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
                            <div class="{'trade-buy' if pos['Action'] == 'BUY' else 'trade-sell'}">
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
                    st.metric("Net P&L (after est. charges)", f"₹{sum(trade_economics(t)['net'] for t in trader.trade_log if t.get('status') == 'CLOSED'):+,.2f}")
                with col4:
                    st.metric("Open P&L", f"₹{perf['open_pnl']:+.2f}")
    
            # Tab 4: Trade History
        except Exception as _tab_e:
            with tabs[3]:
                st.error(f"Error rendering 'Paper Trading' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[4]:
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
                    _econ = pd.DataFrame([trade_economics(r) for r in _h.to_dict("records")], index=_h.index)
                    _is_closed = _h["status"] == "CLOSED"
                    for _c, _k in (("charges_est", "charges"), ("net_pnl", "net"), ("r_multiple", "r")):
                        _h[_c] = pd.to_numeric(_econ[_k], errors="coerce").where(_is_closed)

                    # ---- download full backup / restore
                    _bc1, _bc2 = st.columns([1, 2])
                    _export = _db.load_trades().merge(_h[["trade_id", "charges_est", "net_pnl", "r_multiple"]], on="trade_id", how="left")
                    _bc1.download_button("⬇️ Download full history (CSV)", _export.to_csv(index=False).encode("utf-8"),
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
                    _wins = _closed[_closed["net_pnl"] > 0]
                    _loss = _closed[_closed["net_pnl"] <= 0]
                    _n = len(_closed)
                    _wr = (len(_wins) / _n) if _n else 0.0
                    _gp, _gl = _wins["net_pnl"].sum(), -_loss["net_pnl"].sum()
                    _pf = (_gp / _gl) if _gl > 0 else (float("inf") if _gp > 0 else 0.0)
                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Closed trades", _n)
                    k2.metric("Win rate", f"{_wr:.1%}")
                    k3.metric("Net P&L (after charges)", f"₹{_closed['net_pnl'].sum():+,.0f}",
                              help=f"Gross ₹{_closed['pnl'].sum():+,.0f}, estimated charges ₹{_closed['charges_est'].sum():,.0f}")
                    k4.metric("Profit factor", "∞" if _pf == float("inf") else f"{_pf:.2f}")
                    k5.metric("Expectancy / trade", f"₹{(_closed['net_pnl'].mean() if _n else 0):+,.0f}")
                    k6, k7, k8, k9, k10 = st.columns(5)
                    k6.metric("Avg win", f"₹{(_wins['net_pnl'].mean() if len(_wins) else 0):+,.0f}")
                    k7.metric("Avg loss", f"₹{(_loss['net_pnl'].mean() if len(_loss) else 0):+,.0f}")
                    k8.metric("Best trade", f"₹{(_closed['net_pnl'].max() if _n else 0):+,.0f}")
                    k9.metric("Worst trade", f"₹{(_closed['net_pnl'].min() if _n else 0):+,.0f}")
                    k10.metric("Open now", int((_v["status"] == "OPEN").sum()))

                    if _n:
                        st.markdown("##### How reliable are the signals? (closed trades)")
                        def _grp(frame, key):
                            g = frame.groupby(key).agg(Trades=("net_pnl", "size"), Wins=("net_pnl", lambda x: int((x > 0).sum())),
                                                       NetPnL=("net_pnl", "sum"), AvgPnL=("net_pnl", "mean"),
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
                        _be = _closed.groupby("exit_reason").agg(Trades=("net_pnl", "size"), NetPnL=("net_pnl", "sum")).reset_index().rename(columns={"exit_reason": "Exit reason"})
                        _cc2.markdown("**By exit reason**")
                        _cc2.dataframe(_be.style.format({"NetPnL": "₹{:+,.0f}"}), width="stretch", hide_index=True)

                        _daily = _closed.assign(Day=_closed["exit_dt"].dt.date.fillna(_closed["date"])).groupby("Day")["net_pnl"].sum()
                        st.markdown("##### Daily net P&L (after charges)")
                        st.bar_chart(_daily)

                    st.markdown("##### All trades")
                    _t = pd.DataFrame({
                        "Date": _v["date"], "Entry time": _v["entry_dt"].dt.strftime("%H:%M:%S"),
                        "Symbol": _v["symbol_short"], "Side": _v["action"], "Qty": _v["quantity"],
                        "Entry": _v["entry_price"], "Exit": _v["exit_price"], "Gross": _v["pnl"].where(_v["status"] == "CLOSED"),
                        "Charges": _v["charges_est"], "Net": _v["net_pnl"], "R": _v["r_multiple"],
                        "P&L %": (_v["pnl"] / (_v["quantity"] * _v["entry_price"]) * 100).where(_v["status"] == "CLOSED"),
                        "Exit time": _v["exit_dt"].dt.strftime("%H:%M:%S"),
                        "Held (min)": ((_v["exit_dt"] - _v["entry_dt"]).dt.total_seconds() / 60).round(0),
                        "Exit reason": _v["exit_reason"], "Status": _v["status"], "Strategy": _v["strategy"],
                        "Auto": _v["auto_trade"].astype(bool).map({True: "Yes", False: "No"}),
                        "Confidence": _v["confidence"], "Win prob": _v["win_probability"], "Quality": _v["quality_score"],
                        "R:R": _v["risk_reward"], "Vol ratio": _v["volume_ratio"], "RSI": _v["rsi"],
                        "Universe": _v["universe"], "Data": _v["data_source"],
                    })
                    st.dataframe(_t.style.format({"Entry": "₹{:,.2f}", "Exit": "₹{:,.2f}", "Gross": "₹{:+,.2f}", "P&L %": "{:+.2f}%",
                                                  "Charges": "₹{:,.2f}", "Net": "₹{:+,.2f}", "R": "{:+.2f}",
                                                  "Confidence": "{:.0%}", "Win prob": "{:.0%}", "Quality": "{:.0f}", "R:R": "{:.2f}",
                                                  "Vol ratio": "{:.1f}x", "RSI": "{:.1f}"}, na_rep="-"),
                                 width="stretch", hide_index=True)

            # Tab 5: RSI Extreme
        except Exception as _tab_e:
            with tabs[4]:
                st.error(f"Error rendering 'Trade History' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[6]:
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
                st.caption("RSI is the RSI(14) of the last closed 15-minute candle at scan time (compare with that candle on your chart); "
                           "price is the latest price when seen. 'Most extreme RSI' is the lowest (oversold) or highest (overbought) value that day.")

            # Tab 6: Backtest
        except Exception as _tab_e:
            with tabs[6]:
                st.error(f"Error rendering 'RSI Extreme' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[5]:
                render_backtest_gate_tab(trader)
        except Exception as _tab_e:
            with tabs[5]:
                st.error(f"Error rendering 'Backtest Gate' tab: {_tab_e}")
                st.code(traceback.format_exc())
        try:
            with tabs[2]:
                render_option_chain_tab(kite_mgr)
        except Exception as _tab_e:
            with tabs[2]:
                st.error(f"Error rendering 'Option Chain' tab: {_tab_e}")
                st.code(traceback.format_exc())
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        st.code(traceback.format_exc())
       
    
    
    
    
    

