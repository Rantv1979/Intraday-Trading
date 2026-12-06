"""
Entry rules and signal grading for the stock scanner. Pure functions: no Streamlit, no Kite, so they can be unit tested.

Why this module exists
  * The live scanner (generate_high_accuracy_signals) and the backtest replay (RealBacktestEngine._entry_condition) used to
    carry their own copies of the same rule. Two copies drift apart, and then the backtest gate judges a rule that is not
    the one being traded. Both now call the functions below, so there is ONE rule.
  * Multi_Confirmation could only ever BUY, and Enhanced_EMA_VWAP could emit a SELL while its fast EMA was ABOVE its slow
    EMA (it required ema8 > ema21 and then chose SELL whenever ema21 <= ema50). Each rule now has a true mirror for SELL.

Grades are ranking labels, not forecasts: A / B / WATCH say how a signal scores today, not how it will end.
"""
import math

# ---- grade bands on the 0-100 quality score (initial bands: calibrate them against paper-trading results) ----
GRADE_A_MIN = 80
GRADE_B_MIN = 65
GRADE_WATCH_MIN = 50
TRADABLE_GRADES = ("A", "B")          # WATCH is never traded, whatever the strategy

# Breakout strategies fire BEFORE the moving averages line up, so they are not forced through the trend filter's hard
# EMA-stack / ADX tests; those facts still lower their quality score (soft), and the backtest gate still has to pass.
BREAKOUT_STRATEGIES = frozenset({"Volume_Breakout", "Support_Resistance_Breakout"})

# ---- Multi_Confirmation ----
MC_MIN_RVOL = 1.5            # volume vs its 20-candle average
MC_MIN_ADX = 25
MC_BUY_RSI = (50, 70)
MC_SELL_RSI = (30, 50)       # mirror of the BUY band around 50

# ---- Enhanced_EMA_VWAP ----
EV_MIN_RVOL = 1.3
EV_MAX_VWAP_DIST = 0.02      # price within 2% of VWAP
EV_BUY_RSI = (45, 65)
EV_SELL_RSI = (35, 55)       # mirror of the BUY band around 50


def _finite(*values):
    for v in values:
        try:
            if v is None or not math.isfinite(float(v)):
                return False
        except (TypeError, ValueError):
            return False
    return True


def multi_confirmation_side(ema8, ema21, ema50, close, vwap, rsi, vol, vol_avg, adx, macd, macd_signal):
    """'BUY', 'SELL' or None.
    BUY : ema8 > ema21 > ema50, close above VWAP, RSI 50-70, MACD above its signal.
    SELL: ema8 < ema21 < ema50, close below VWAP, RSI 30-50, MACD below its signal.
    Both need volume above MC_MIN_RVOL x its average and ADX above MC_MIN_ADX."""
    if not _finite(ema8, ema21, ema50, close, vwap, rsi, vol, vol_avg, adx, macd, macd_signal) or vol_avg <= 0:
        return None
    if vol <= vol_avg * MC_MIN_RVOL or adx <= MC_MIN_ADX:
        return None
    if ema8 > ema21 > ema50 and close > vwap and MC_BUY_RSI[0] < rsi < MC_BUY_RSI[1] and macd > macd_signal:
        return "BUY"
    if ema8 < ema21 < ema50 and close < vwap and MC_SELL_RSI[0] < rsi < MC_SELL_RSI[1] and macd < macd_signal:
        return "SELL"
    return None


def ema_vwap_side(ema8, ema21, ema50, close, vwap, rsi, vol, vol_avg):
    """'BUY', 'SELL' or None: price near VWAP with the EMAs stacked in the trade's direction.
    BUY : ema8 > ema21 > ema50, RSI 45-65.   SELL: ema8 < ema21 < ema50, RSI 35-55.
    Both need price within EV_MAX_VWAP_DIST of VWAP and volume above EV_MIN_RVOL x its average."""
    if not _finite(ema8, ema21, ema50, close, vwap, rsi, vol, vol_avg) or vwap <= 0 or vol_avg <= 0:
        return None
    if abs(close - vwap) / vwap >= EV_MAX_VWAP_DIST or vol <= vol_avg * EV_MIN_RVOL:
        return None
    if ema8 > ema21 > ema50 and EV_BUY_RSI[0] < rsi < EV_BUY_RSI[1]:
        return "BUY"
    if ema8 < ema21 < ema50 and EV_SELL_RSI[0] < rsi < EV_SELL_RSI[1]:
        return "SELL"
    return None


def grade_signal(quality_score):
    """'A' (>= 80), 'B' (65-79), 'WATCH' (50-64) or None (below 50 or no score)."""
    if quality_score is None:
        return None
    try:
        q = float(quality_score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(q):
        return None
    if q >= GRADE_A_MIN:
        return "A"
    if q >= GRADE_B_MIN:
        return "B"
    if q >= GRADE_WATCH_MIN:
        return "WATCH"
    return None


def is_tradable_grade(grade):
    return grade in TRADABLE_GRADES
