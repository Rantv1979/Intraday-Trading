"""
Option-chain analysis for NIFTY and SENSEX from Kite Connect data.

Data used (all from Kite):
  kite.instruments("NFO"/"BFO")        -> contracts, strikes, expiries, lot sizes
  kite.quote([...])                    -> LTP, OI, volume, previous close (ONE call for the whole window)
  kite.historical_data(..., oi=True)   -> previous-day closing OI (cached once per day per contract)
  kite.historical_data(5minute, oi=True) -> today's intraday OI history of options and index futures (seeds the build-up
                                          reference so "OI vs 30 minutes ago" works from the first refresh)
  index futures (FUT)                   -> price / OI build-up and basis (analysis only, recorded on each call, never a gate)

OI build-up (applied to each option contract's premium and OI):
  premium up   + OI up   = Long Build-up      premium down + OI up   = Short Build-up
  premium up   + OI down = Short Covering     premium down + OI down = Long Unwinding

Reading the build-up per side (market convention, call/put writers are the "short" side):
  CE long build-up / CE short covering / PE short build-up / PE long unwinding  -> bullish
  CE short build-up / CE long unwinding / PE long build-up / PE short covering  -> bearish

Trade calls are MOMENTUM based: the index must be moving (5-minute candles from Kite) AND the option chain must agree
(build-up, premium, OI walls, PCR) before a call is issued. See momentum_view() and research().

Everything here is analysis for PAPER trading. Nothing in this module sends an order.
"""
import datetime as dt
import time
import math
import statistics
from zoneinfo import ZoneInfo

import pandas as pd

INDEX_CONFIG = {
    "NIFTY": {"exchange": "NFO", "name": "NIFTY", "spot_key": "NSE:NIFTY 50", "step": 50},
    "SENSEX": {"exchange": "BFO", "name": "SENSEX", "spot_key": "BSE:SENSEX", "step": 100},
    "BANKNIFTY": {"exchange": "NFO", "name": "BANKNIFTY", "spot_key": "NSE:NIFTY BANK", "step": 100},
}
CALL_INDICES = ("NIFTY", "SENSEX")     # trade calls are scanned for these; BANKNIFTY is chain + hedge only

PRICE_BAND_PCT = 0.25      # premium moves smaller than this are treated as flat
OI_BAND_PCT = 0.50         # OI moves smaller than this are treated as unchanged
BIAS_STRIKES = 3           # ATM +/- this many strikes decide the OI bias
BIAS_THRESHOLD = 0.20      # |score| below this = neutral / range

# (option type, build-up) -> +1 bullish, -1 bearish
_DIRECTION = {
    ("CE", "Long Build-up"): +1, ("CE", "Short Covering"): +1,
    ("CE", "Short Build-up"): -1, ("CE", "Long Unwinding"): -1,
    ("PE", "Short Build-up"): +1, ("PE", "Long Unwinding"): +1,
    ("PE", "Long Build-up"): -1, ("PE", "Short Covering"): -1,
}


# ----------------------------------------------------------------------------------------------- settings added in 2.1
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
QUOTE_STALE_S = 180          # a core option quote older than this (exchange timestamp) is stale
CORE_STRIKES = 3             # the data-quality gate looks at ATM +/- this many strikes (far strikes are often illiquid)
MAX_SPREAD_PCT = 1.5         # ATM option bid-ask spread must be at most this % of its mid price
WALL_RANGE_PCT = 1.0         # INTRADAY OI walls are searched within +/- this % of spot (about one day's range; was 4%, too far for intraday)
MAJOR_WALL_RANGE_PCT = 4.0   # the positional wall, shown for context only: never used for room-to-run or the index stop
PREV_OI_RETRY_S = 600        # a failed previous-day OI request is retried after this many seconds, not on every refresh
# Paper-trade costs, NSE/BSE index options, rates in force from 1 April 2026 (check your broker's contract note)
COST_BROKERAGE_PER_ORDER = 20.0
COST_STT_SELL_PCT = 0.15     # % of premium, sell side
COST_TXN_NSE_PCT = 0.03553   # % of premium turnover, both sides (NSE)
COST_TXN_BSE_PCT = 0.0325    # % of premium turnover, both sides (BSE: SENSEX)
COST_SEBI_PER_CRORE = 10.0
COST_STAMP_BUY_PCT = 0.003
COST_GST_PCT = 18.0          # on brokerage + exchange charge + SEBI fee
DEFAULT_SLIPPAGE_PER_UNIT = 0.25   # rupees per option unit, each way (an assumption: set it from your own fills)


def _infer_step(chain):
    ks = sorted(set(pd.to_numeric(chain["strike"], errors="coerce").dropna()))
    gaps = [b - a for a, b in zip(ks, ks[1:]) if b - a > 0]
    return min(gaps) if gaps else None


def trade_charges(entry, exit_price, qty, exchange):
    """Estimated brokerage + statutory charges for ONE option round trip (buy, then sell), in rupees."""
    buy, sell = float(entry) * qty, float(exit_price) * qty
    brokerage = 2 * COST_BROKERAGE_PER_ORDER
    txn = (COST_TXN_NSE_PCT if exchange == "NFO" else COST_TXN_BSE_PCT) / 100 * (buy + sell)
    sebi = COST_SEBI_PER_CRORE / 1e7 * (buy + sell)
    stt = COST_STT_SELL_PCT / 100 * sell
    stamp = COST_STAMP_BUY_PCT / 100 * buy
    gst = COST_GST_PCT / 100 * (brokerage + txn + sebi)
    return round(brokerage + txn + sebi + stt + stamp + gst, 2)


# ----------------------------------------------------------------------------------------------- validation and analytics helpers

def _is_positive_number(value):
    try:
        return value is not None and math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


def _is_nonnegative_number(value):
    try:
        return value is not None and math.isfinite(float(value)) and float(value) >= 0
    except (TypeError, ValueError):
        return False


def _safe_float(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def data_quality_report(chain, stale_after_s=180, atm=None, step=None):
    """Summarise completeness and quote age; unknown timestamps are reported separately.
    With `atm` given, only ATM +/- CORE_STRIKES strikes are judged (the contracts a call is built on)."""
    if chain is None or chain.empty:
        return {"status": "INVALID", "rows": 0, "valid_quotes": 0, "coverage_pct": 0.0,
                "missing_ltp": 0, "missing_oi": 0, "stale_quotes": 0, "unknown_timestamps": 0}
    scope = "whole chain"
    if atm is not None:
        st_ = step or _infer_step(chain)
        if st_:
            core = chain[(pd.to_numeric(chain["strike"], errors="coerce") - atm).abs() <= CORE_STRIKES * st_ + 1e-9]
            if len(core):
                chain, scope = core, f"ATM +/-{CORE_STRIKES} strikes"
    rows = len(chain)
    ltp_ok = chain["ltp"].map(_is_positive_number) if "ltp" in chain else pd.Series(False, index=chain.index)
    oi_ok = chain["oi"].map(_is_nonnegative_number) if "oi" in chain else pd.Series(False, index=chain.index)
    valid = ltp_ok & oi_ok
    coverage = float(valid.mean() * 100)
    ages = pd.to_numeric(chain["quote_age_s"], errors="coerce") if "quote_age_s" in chain else pd.Series(float("nan"), index=chain.index)
    stale = ages > stale_after_s
    stale_count = int(stale.sum())
    unknown = int(ages.isna().sum())
    status = "INVALID" if coverage < 70 else "WARNING" if coverage < 95 or stale_count or unknown else "VALID"
    return {"status": status, "rows": rows, "valid_quotes": int(valid.sum()),
            "coverage_pct": round(coverage, 2), "missing_ltp": int((~ltp_ok).sum()),
            "missing_oi": int((~oi_ok).sum()), "stale_quotes": stale_count,
            "unknown_timestamps": unknown, "stale_after_s": stale_after_s, "scope": scope}


def validate_chain(chain):
    """Return actionable structural validation errors without mutating the input."""
    errors = []
    required = {"strike", "type", "symbol", "ltp", "oi"}
    if chain is None:
        return ["chain is None"]
    missing = sorted(required - set(chain.columns))
    if missing:
        errors.append("missing columns: " + ", ".join(missing))
        return errors
    if chain.empty:
        errors.append("chain contains no contracts")
        return errors
    if not chain["type"].isin(["CE", "PE"]).all():
        errors.append("unexpected option type")
    if chain["strike"].isna().any() or (pd.to_numeric(chain["strike"], errors="coerce") <= 0).any():
        errors.append("invalid strike values")
    if chain["symbol"].duplicated().any():
        errors.append("duplicate contract symbols")
    return errors


def black_scholes_greeks(spot, strike, years, rate, volatility, option_type):
    """European Black-Scholes Greeks (per underlying unit); inputs are decimals and years."""
    if not all(_is_positive_number(x) for x in (spot, strike, years, volatility)):
        return {"delta": None, "gamma": None, "theta": None, "vega": None}
    if option_type not in ("CE", "PE"):
        raise ValueError("option_type must be CE or PE")
    try:
        from statistics import NormalDist
        sqrt_t = math.sqrt(years)
        d1 = (math.log(spot / strike) + (rate + 0.5 * volatility ** 2) * years) / (volatility * sqrt_t)
        d2 = d1 - volatility * sqrt_t
        pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        cdf1, cdf2 = NormalDist().cdf(d1), NormalDist().cdf(d2)
        discount = math.exp(-rate * years)
        gamma = pdf / (spot * volatility * sqrt_t)
        vega = spot * pdf * sqrt_t / 100.0  # per 1 volatility percentage point
        if option_type == "CE":
            delta = cdf1
            theta = (-(spot * pdf * volatility) / (2 * sqrt_t) - rate * strike * discount * cdf2) / 365
        else:
            delta = cdf1 - 1
            theta = (-(spot * pdf * volatility) / (2 * sqrt_t) + rate * strike * discount * NormalDist().cdf(-d2)) / 365
        return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega,
                "model": "Black-Scholes European", "assumption": "continuous rate; no dividends"}
    except (ValueError, OverflowError, ZeroDivisionError):
        return {"delta": None, "gamma": None, "theta": None, "vega": None}


def add_option_metrics(chain, spot, expiry, valuation_time=None, rate=0.06):
    """Add model-derived IV/Greeks where bid/ask/LTP permit; leaves unavailable values null.

    IV is solved by bisection against the midpoint when valid bid/ask exists, otherwise LTP.
    Expiry is a date/datetime; valuation_time should be exchange-local and timezone-consistent.
    """
    out = chain.copy()
    valuation_time = valuation_time or dt.datetime.now()
    if isinstance(expiry, str):
        expiry = dt.datetime.fromisoformat(expiry).date()
    expiry_dt = expiry if isinstance(expiry, dt.datetime) else dt.datetime.combine(expiry, dt.time(15, 30))
    if expiry_dt.tzinfo is not None:
        expiry_dt = expiry_dt.replace(tzinfo=None)
    if valuation_time.tzinfo is not None:
        valuation_time = valuation_time.replace(tzinfo=None)
    years = max((expiry_dt - valuation_time).total_seconds(), 0) / (365.0 * 24 * 3600)
    ivs, deltas, gammas, thetas, vegas, sources = [], [], [], [], [], []
    for _, row in out.iterrows():
        bid, ask, ltp = _safe_float(row.get("bid")), _safe_float(row.get("ask")), _safe_float(row.get("ltp"))
        mid = (bid + ask) / 2 if bid is not None and ask is not None and ask >= bid and bid > 0 else ltp
        iv = None
        if _is_positive_number(mid) and _is_positive_number(spot) and years > 0:
            low, high = 0.01, 5.0
            for _ in range(70):
                vol = (low + high) / 2
                g = black_scholes_price(float(spot), float(row["strike"]), years, rate, vol, row["type"])
                if g is None:
                    break
                if g > mid:
                    high = vol
                else:
                    low = vol
            candidate = (low + high) / 2
            model_price = black_scholes_price(float(spot), float(row["strike"]), years, rate, candidate, row["type"])
            if model_price is not None and abs(model_price - mid) <= max(0.05, mid * 0.02):
                iv = candidate
        greeks = black_scholes_greeks(float(spot), float(row["strike"]), years, rate, iv, row["type"]) if iv else {}
        ivs.append(iv * 100 if iv is not None else None)
        deltas.append(greeks.get("delta")); gammas.append(greeks.get("gamma"))
        thetas.append(greeks.get("theta")); vegas.append(greeks.get("vega"))
        sources.append("MIDPOINT" if bid is not None and ask is not None and ask >= bid and bid > 0 else "LTP" if ltp else "UNAVAILABLE")
    out["iv_pct"] = ivs
    out["delta"] = deltas
    out["gamma"] = gammas
    out["theta_per_day"] = thetas
    out["vega_per_iv_point"] = vegas
    out["iv_price_source"] = sources
    out["greeks_model"] = "Black-Scholes; model-derived"
    return out


def black_scholes_price(spot, strike, years, rate, volatility, option_type):
    if not all(_is_positive_number(x) for x in (spot, strike, years, volatility)):
        return None
    from statistics import NormalDist
    sqrt_t = math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * volatility ** 2) * years) / (volatility * sqrt_t)
    d2 = d1 - volatility * sqrt_t
    n = NormalDist()
    if option_type == "CE":
        return spot * n.cdf(d1) - strike * math.exp(-rate * years) * n.cdf(d2)
    return strike * math.exp(-rate * years) * n.cdf(-d2) - spot * n.cdf(-d1)


def dashboard_payload(chain, view, spot, expiry=None, full_chain=None):
    """Framework-neutral payload for a redesigned Streamlit/UI tab."""
    base = full_chain if full_chain is not None and not full_chain.empty else chain
    return {"market": {"spot": _safe_float(spot), "expiry": str(expiry) if expiry else None,
                       "atm": view.get("atm"), "direction": view.get("direction"),
                       "strength": view.get("strength")},
            "analytics": full_expiry_metrics(base, spot),
            "data_quality": data_quality_report(chain),
            "chain": wide_view(chain) if chain is not None and not chain.empty else pd.DataFrame(),
            "research": view.get("research", {})}


def simulation_performance(signals):
    """Descriptive paper-simulation statistics using recorded net P&L when available."""
    rows = [s for s in (signals or []) if s.get("status") not in _OPEN and
            s.get("pnl_net_per_lot", s.get("pnl_per_lot")) is not None]
    values = [float(s.get("pnl_net_per_lot", s.get("pnl_per_lot"))) for s in rows]
    wins = [x for x in values if x > 0]
    losses = [x for x in values if x < 0]
    gross_profit, gross_loss = sum(wins), abs(sum(losses))
    equity, peak, max_dd = 0.0, 0.0, 0.0
    for value in values:
        equity += value
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    expectancy = statistics.mean(values) if values else None
    return {"trades": len(values), "wins": len(wins), "losses": len(losses),
            "win_rate_pct": len(wins) / len(values) * 100 if values else None,
            "gross_profit": gross_profit, "gross_loss": gross_loss,
            "profit_factor": gross_profit / gross_loss if gross_loss else (float("inf") if gross_profit else None),
            "expectancy_per_lot": expectancy, "net_pnl_per_lot": sum(values),
            "max_drawdown_per_lot": max_dd}


# ----------------------------------------------------------------------------------------------- contracts
def load_contracts(kite, index):
    """All CE/PE contracts of the index (DataFrame). Raises on API failure; caller caches the result."""
    cfg = INDEX_CONFIG[index]
    df = pd.DataFrame(kite.instruments(cfg["exchange"]))
    if df.empty:
        return df
    df = df[(df["name"] == cfg["name"]) & (df["instrument_type"].isin(["CE", "PE"]))].copy()
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    return df.reset_index(drop=True)


def list_expiries(contracts, today=None, limit=4):
    """Return upcoming expiries. Pass an exchange-local date explicitly in production."""
    today = today or dt.datetime.now().date()
    if contracts is None or contracts.empty or "expiry" not in contracts:
        return []
    expiries = pd.to_datetime(contracts["expiry"], errors="coerce").dt.date
    return sorted(e for e in expiries.dropna().unique() if e >= today)[:limit]


def atm_strike(spot, strikes):
    return min(strikes, key=lambda s: abs(s - spot))


def select_window(contracts, expiry, spot, n_strikes):
    """Contracts of one expiry for ATM +/- n_strikes."""
    sub = contracts[contracts["expiry"] == expiry]
    strikes = sorted(sub["strike"].unique())
    if not strikes:
        return sub.iloc[0:0], None
    atm = atm_strike(spot, strikes)
    i = strikes.index(atm)
    keep = set(strikes[max(0, i - n_strikes): i + n_strikes + 1])
    return sub[sub["strike"].isin(keep)].copy(), atm


def moneyness(strike, opt_type, atm, strikes):
    """ATM / ITM-k / OTM-k counted in strikes away from ATM."""
    ordered = sorted(strikes)
    k = ordered.index(strike) - ordered.index(atm)
    if k == 0:
        return "ATM"
    itm = (k < 0) if opt_type == "CE" else (k > 0)
    return f"{'ITM' if itm else 'OTM'}-{abs(k)}"


# ----------------------------------------------------------------------------------------------- data fetch
def fetch_quotes(kite, exchange, symbols, extra_keys=(), chunk=200, pause=0.36, retries=1):
    """Fetch quotes in conservative chunks with bounded retry and rate-limit spacing.

    Kite's endpoint limits can change; keep chunk configurable and below the documented
    maximum applicable to the account/API version. Failed chunks raise instead of silently
    returning a partial chain.
    """
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    out = {}
    keys = list(dict.fromkeys(list(extra_keys) + [f"{exchange}:{s}" for s in symbols]))
    last_call = 0.0
    for i in range(0, len(keys), chunk):
        batch = keys[i:i + chunk]
        error = None
        for attempt in range(retries + 1):
            wait = pause - (time.monotonic() - last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                result = kite.quote(batch)
                if result is None:
                    raise RuntimeError("Kite returned an empty quote response")
                out.update(result)
                error = None
                break
            except Exception as exc:
                error = exc
                if attempt < retries:
                    time.sleep(1.0)
            finally:
                last_call = time.monotonic()
        if error is not None:
            raise RuntimeError(f"Kite quote request failed for chunk {i // chunk + 1}: {error}") from error
    return out


def parse_spot(quotes, index):
    q = quotes.get(INDEX_CONFIG[index]["spot_key"], {})
    ltp = q.get("last_price")
    prev = (q.get("ohlc") or {}).get("close")
    valid = _is_positive_number(ltp) and _is_positive_number(prev)
    return {"ltp": float(ltp) if _is_positive_number(ltp) else None,
            "prev_close": float(prev) if _is_positive_number(prev) else None,
            "change_pct": _pct(float(ltp), float(prev)) if valid else None,
            "token": q.get("instrument_token"), "timestamp": q.get("timestamp") or q.get("last_trade_time"),
            "data_quality": "VALID" if valid else "MISSING_OR_INVALID"}


def fetch_spot(kite, index):
    return parse_spot(fetch_quotes(kite, INDEX_CONFIG[index]["exchange"], [], [INDEX_CONFIG[index]["spot_key"]]), index)


_PREV_OI_FAILED = {}


def fetch_prev_oi(kite, tokens, cache, today=None, pause=0.36):
    """Previous trading day's closing OI per token, cached in `cache` ({(date, token): oi or None}).
    Kite allows ~3 historical calls/second, so new tokens are fetched with a pause."""
    today = today or dt.date.today()
    last_call = 0.0
    for tok in tokens:
        key = (today, int(tok))
        if key in cache or time.time() - _PREV_OI_FAILED.get(key, 0.0) < PREV_OI_RETRY_S:
            continue
        wait = pause - (time.time() - last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            rows = kite.historical_data(int(tok), dt.datetime.combine(today - dt.timedelta(days=10), dt.time()),
                                        dt.datetime.combine(today, dt.time()), "day", oi=True)
            prior = [r for r in rows if pd.to_datetime(r["date"]).date() < today and r.get("oi") is not None]
            cache[key] = float(prior[-1]["oi"]) if prior else None
        except Exception:
            # A failure is not cached as "no data": it is retried after PREV_OI_RETRY_S (not on every refresh).
            cache.pop(key, None)
            _PREV_OI_FAILED[key] = time.time()
        last_call = time.time()
    return {int(t): cache.get((today, int(t))) for t in tokens}


# ----------------------------------------------------------------------------------------------- classification
def classify_buildup(price_chg_pct, oi_chg_pct):
    if price_chg_pct is None or oi_chg_pct is None or pd.isna(price_chg_pct) or pd.isna(oi_chg_pct):
        return "n/a"
    if abs(price_chg_pct) < PRICE_BAND_PCT or abs(oi_chg_pct) < OI_BAND_PCT:
        return "No clear build"
    if price_chg_pct > 0:
        return "Long Build-up" if oi_chg_pct > 0 else "Short Covering"
    return "Short Build-up" if oi_chg_pct > 0 else "Long Unwinding"


def _pct(new, old):
    return (new / old - 1) * 100 if new is not None and old not in (None, 0) else None


class SnapshotStore:
    """Keeps recent (time, premium, OI) snapshots per contract so build-up can also be judged over the last
    ~10-30 minutes, not only against yesterday's close. Held in st.session_state by the caller."""

    def __init__(self, max_age_s=3600):
        self.data = {}
        self.max_age_s = max_age_s

    def record(self, token, ltp, oi, now=None):
        now = time.time() if now is None else now
        rows = self.data.setdefault(int(token), [])
        if not rows or now - rows[-1][0] >= 20:       # at most one snapshot per 20 s
            rows.append((now, ltp, oi))
        while rows and now - rows[0][0] > self.max_age_s:
            rows.pop(0)

    def seed(self, token, bars, now=None):
        """Insert (epoch_time, premium, OI) bars from Kite's 5-minute OI history BEFORE live snapshots, so a 10 / 30 minute
        reference exists from the moment the app opens (and after a restart). Live snapshots win on the same timestamp."""
        now = time.time() if now is None else now
        live = {r[0]: r for r in self.data.get(int(token), [])}
        merged = {b[0]: b for b in bars if now - b[0] <= self.max_age_s}
        merged.update(live)
        self.data[int(token)] = [merged[k] for k in sorted(merged)]

    def reference(self, token, now=None, min_age_s=600):
        """Most recent snapshot at least `min_age_s` old; else None (not enough history yet)."""
        now = time.time() if now is None else now
        best = None
        for ts, ltp, oi in self.data.get(int(token), []):
            if now - ts >= min_age_s:
                best = (ts, ltp, oi)
        return best


# ----------------------------------------------------------------------------------------------- intraday OI history (2.4)
SEED_BUDGET_S = 3.0          # at most this long per refresh is spent on historical calls; the rest is fetched on later refreshes
SEED_RETRY_S = 120           # a contract whose history came back empty / failed is retried after this long
LONG_REF_S = 1800            # the "30 minutes ago" reference
_SEED_FAILED = {}


def _bar_end_ts(candle):
    """Epoch seconds at which a 5-minute candle CLOSED (Kite's candle date is its start)."""
    d = pd.to_datetime(candle["date"])
    if d.tzinfo is None:
        d = d.tz_localize("Asia/Kolkata")
    return d.timestamp() + 300


def fetch_intraday_oi(kite, token, now, interval="5minute"):
    """Today's 5-minute candles WITH open interest for one contract (one historical call). Oldest first."""
    start = dt.datetime.combine(now.date(), dt.time(9, 0))
    end = now.replace(tzinfo=None) if getattr(now, "tzinfo", None) else now
    rows = kite.historical_data(int(token), start, end, interval, oi=True)
    return [r for r in (rows or []) if r.get("close") is not None and r.get("oi") is not None]


def closed_bars(candles, now_ts):
    """[(close_time, close, oi)] of candles that have finished, today only (the forming candle is excluded)."""
    out = []
    for c in candles or []:
        try:
            ts = _bar_end_ts(c)
        except Exception:
            continue
        if ts <= now_ts and c.get("close") is not None and c.get("oi") is not None:
            out.append((ts, float(c["close"]), float(c["oi"])))
    return out


def seed_intraday_oi(kite, tokens, store, cache, now, budget_s=SEED_BUDGET_S, pause=0.36):
    """Fill `store` (SnapshotStore) with today's 5-minute premium/OI history of `tokens` (nearest-to-ATM first).
    Kite allows ~3 historical calls a second, so each call spends at most `budget_s`; the remaining contracts are done on
    later refreshes and each contract is fetched once per day (`cache` = {(date, token): epoch}). Never raises.
    Returns {'done', 'pending', 'failed'} counts for the tokens asked."""
    today = now.date()
    now_ts = now.timestamp()
    deadline = time.time() + budget_s
    last_call = 0.0
    failed = 0
    for tok in tokens:
        key = (today, int(tok))
        if key in cache:
            continue
        if time.time() >= deadline:
            break
        if time.time() - _SEED_FAILED.get(key, 0.0) < SEED_RETRY_S:
            failed += 1
            continue
        wait = pause - (time.time() - last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            bars = closed_bars(fetch_intraday_oi(kite, tok, now), now_ts)
            last_call = time.time()
            if bars:
                store.seed(tok, bars, now_ts)
                cache[key] = time.time()
            else:                                  # market just opened / nothing yet: look again soon, do not mark done
                _SEED_FAILED[key] = time.time()
                failed += 1
        except Exception:
            last_call = time.time()
            _SEED_FAILED[key] = time.time()
            failed += 1
    done = sum(1 for t in tokens if (today, int(t)) in cache)
    return {"done": done, "pending": len(tokens) - done - failed if len(tokens) - done - failed > 0 else 0, "failed": failed}


# ----------------------------------------------------------------------------------------------- index futures (2.4)
FUT_PRICE_BAND_PCT = 0.10    # futures price moves smaller than this are flat (futures are far less volatile than options)
FUT_OI_BAND_PCT = 0.20       # futures OI moves smaller than this are unchanged
FUT_LOOKBACK_MIN = 30        # intraday build-up is measured against the 5-minute bar closest to this many minutes ago
FUT_MIN_AGE_MIN = 10         # fallback: the oldest bar at least this old (early in the session)
FUT_ROLL_DAYS = 2            # within this many days of expiry, near + next month OI are added (traders are rolling over)
FUT_CACHE_S = 30

_FUT_DIR = {"Long Build-up": +1, "Short Covering": +1, "Short Build-up": -1, "Long Unwinding": -1}


def classify_fut(price_chg_pct, oi_chg_pct, price_band=FUT_PRICE_BAND_PCT, oi_band=FUT_OI_BAND_PCT):
    """Same four labels as options, with futures-sized bands."""
    if price_chg_pct is None or oi_chg_pct is None or pd.isna(price_chg_pct) or pd.isna(oi_chg_pct):
        return "n/a"
    if abs(price_chg_pct) < price_band or abs(oi_chg_pct) < oi_band:
        return "No clear build"
    if price_chg_pct > 0:
        return "Long Build-up" if oi_chg_pct > 0 else "Short Covering"
    return "Short Build-up" if oi_chg_pct > 0 else "Long Unwinding"


def load_futures(kite, index):
    """Upcoming futures of the index, nearest expiry first: [{'symbol','token','expiry','lot'}]. Raises on API failure."""
    cfg = INDEX_CONFIG[index]
    df = pd.DataFrame(kite.instruments(cfg["exchange"]))
    if df.empty:
        return []
    df = df[(df["name"] == cfg["name"]) & (df["instrument_type"] == "FUT")].copy()
    if df.empty:
        return []
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    df = df.sort_values("expiry")
    return [{"symbol": r["tradingsymbol"], "token": int(r["instrument_token"]), "expiry": r["expiry"],
             "lot": int(r.get("lot_size") or 0)} for _, r in df.iterrows()]


def pick_futures(futs, today, n=2):
    return [f for f in (futs or []) if f["expiry"] >= today][:n]


def _bars_by_ts(candles, now_ts):
    return {round(b[0]): b for b in closed_bars(candles, now_ts)}


def futures_view(spot, futs, quotes, exchange, prev_oi, candles, now, lookback_min=FUT_LOOKBACK_MIN):
    """Index-futures build-up, the cleaner read of what big players are doing.
    futs     : pick_futures() result, [near, next?]
    quotes   : kite.quote() result containing f"{exchange}:{symbol}"
    prev_oi  : {token: previous-day closing OI or None}
    candles  : {token: today's 5-minute candles with OI (fetch_intraday_oi)}
    Returns a dict (always) with 'status' VALID / MISSING; analysis only, it never changes a call."""
    out = {"status": "MISSING", "reason": None, "direction": "NEUTRAL", "label": "n/a"}
    if not futs:
        out["reason"] = "no futures contract found"
        return out
    near = futs[0]
    nxt = futs[1] if len(futs) > 1 else None
    qn = quotes.get(f"{exchange}:{near['symbol']}") or {}
    ltp, oi = qn.get("last_price"), qn.get("oi")
    prev_close = (qn.get("ohlc") or {}).get("close")
    if not (_is_positive_number(ltp) and oi is not None and _is_nonnegative_number(oi)):
        out["reason"] = "Kite sent no price / OI for the futures"
        return out
    now_ts = now.timestamp()
    dte = (near["expiry"] - now.date()).days
    qx = (quotes.get(f"{exchange}:{nxt['symbol']}") or {}) if nxt else {}
    combined = bool(nxt) and dte <= FUT_ROLL_DAYS and qx.get("oi") is not None
    cur_oi = float(oi) + (float(qx["oi"]) if combined else 0.0)
    base = prev_oi.get(near["token"])
    if combined:
        bx = prev_oi.get(nxt["token"])
        base = (base + bx) if base is not None and bx is not None else None
    price_chg = _pct(float(ltp), prev_close)
    oi_chg_pct = _pct(cur_oi, base)
    day_label = classify_fut(price_chg, oi_chg_pct, PRICE_BAND_PCT, OI_BAND_PCT)
    # intraday: compare with the 5-minute bar closest to `lookback_min` minutes ago
    nb = _bars_by_ts((candles or {}).get(near["token"]), now_ts)
    if combined:
        xb = _bars_by_ts((candles or {}).get(nxt["token"]), now_ts)
        nb = {k: (v[0], v[1], v[2] + xb[k][2]) for k, v in nb.items() if k in xb}
    bars = [nb[k] for k in sorted(nb)]
    ref = next((b for b in reversed(bars) if now_ts - b[0] >= lookback_min * 60), None)
    if ref is None:
        ref = next((b for b in reversed(bars) if now_ts - b[0] >= FUT_MIN_AGE_MIN * 60), None)
    i_price = i_oi_pct = i_oi = i_min = None
    i_label = "n/a"
    if ref:
        i_min = (now_ts - ref[0]) / 60
        i_price, i_oi_pct, i_oi = _pct(float(ltp), ref[1]), _pct(cur_oi, ref[2]), cur_oi - ref[2]
        i_label = classify_fut(i_price, i_oi_pct)
    use_int = i_label != "n/a"
    label = i_label if use_int else day_label
    sign = _FUT_DIR.get(label, 0)
    spot_ok = _is_positive_number(spot)
    basis = float(ltp) - float(spot) if spot_ok else None
    nxt_oi = qx.get("oi")
    roll_pct = (float(nxt_oi) / (float(oi) + float(nxt_oi)) * 100) if nxt_oi is not None and (float(oi) + float(nxt_oi)) > 0 else None
    out.update({
        "status": "VALID", "reason": None, "symbol": near["symbol"], "expiry": near["expiry"], "lot": near["lot"],
        "dte": dte, "combined_expiries": combined, "ltp": float(ltp), "prev_close": prev_close, "price_chg_pct": price_chg,
        "oi": cur_oi, "prev_oi": base, "oi_chg": (cur_oi - base) if base is not None else None, "oi_chg_pct": oi_chg_pct,
        "volume": qn.get("volume"), "oi_day_high": qn.get("oi_day_high"), "oi_day_low": qn.get("oi_day_low"),
        "day_buildup": day_label, "i_minutes": i_min, "i_price_chg_pct": i_price, "i_oi_chg_pct": i_oi_pct, "i_oi_chg": i_oi,
        "i_buildup": i_label, "label": label, "basis_used": "intraday" if use_int else "previous day",
        "direction": "BULLISH" if sign > 0 else "BEARISH" if sign < 0 else "NEUTRAL",
        "basis": basis, "basis_pct": (basis / float(spot) * 100) if basis is not None else None,
        "rollover_pct": roll_pct, "history_bars": len(bars),
        "avg_price": qn.get("average_price"), "depth_imb": depth_imbalance(qn),
        "vs_vwap_pct": _pct(float(ltp), qn.get("average_price")) if _is_positive_number(qn.get("average_price")) else None,
    })
    return out


def futures_text(fv):
    """One-line summary for a card / log."""
    if not fv or fv.get("status") != "VALID":
        return (fv or {}).get("reason") or "no futures data"
    parts = [f"{fv['label']} ({fv['basis_used']})"]
    if fv.get("i_oi_chg_pct") is not None:
        parts.append(f"{fv['i_minutes']:.0f}m: price {fv['i_price_chg_pct']:+.2f}%, OI {fv['i_oi_chg_pct']:+.2f}%")
    if fv.get("oi_chg_pct") is not None:
        parts.append(f"day OI {fv['oi_chg_pct']:+.2f}%")
    if fv.get("basis") is not None:
        parts.append(f"basis {fv['basis']:+,.1f} ({fv['basis_pct']:+.2f}%)")
    if fv.get("depth_imb") is not None:
        parts.append(f"depth {fv['depth_imb']:+.2f}")
    return " · ".join(parts)


# ----------------------------------------------------------------------------------------------- quote extras + VIX (2.5)
VIX_KEY = "NSE:INDIA VIX"
VIX_LOW, VIX_HIGH = 13.0, 18.0      # regime bands (an assumption: adjust to your own reading of India VIX)
DEPTH_IMB_BAND = 0.25               # |imbalance| above this counts as buy-side / sell-side pressure


def depth_imbalance(q):
    """(buy qty - sell qty) / (buy + sell) over the 5 depth levels, -1..+1. None when depth is empty."""
    d = (q or {}).get("depth") or {}
    b = sum(float(x.get("quantity") or 0) for x in (d.get("buy") or []))
    a = sum(float(x.get("quantity") or 0) for x in (d.get("sell") or []))
    return (b - a) / (b + a) if (b + a) > 0 else None


def parse_vix(quotes):
    """India VIX from a quote response that included VIX_KEY: {'ltp','change_pct','regime','data_quality'}."""
    q = (quotes or {}).get(VIX_KEY) or {}
    ltp, prev = q.get("last_price"), (q.get("ohlc") or {}).get("close")
    if not _is_positive_number(ltp):
        return {"ltp": None, "change_pct": None, "regime": "n/a", "data_quality": "MISSING"}
    regime = "LOW (premium cheap)" if ltp < VIX_LOW else "HIGH (premium expensive)" if ltp > VIX_HIGH else "NORMAL"
    return {"ltp": float(ltp), "change_pct": _pct(float(ltp), prev) if _is_positive_number(prev) else None,
            "regime": regime, "data_quality": "VALID"}


# ----------------------------------------------------------------------------------------------- chain build
def build_chain(contracts_window, quotes, exchange, prev_oi, snapshots, atm, all_strikes, now=None):
    """One row per contract with LTP, OI, day and intraday build-up. Returns a DataFrame."""
    now = time.time() if now is None else now
    rows = []
    for _, c in contracts_window.iterrows():
        q = quotes.get(f"{exchange}:{c['tradingsymbol']}")
        if not q:
            continue
        ltp, oi = q.get("last_price"), q.get("oi")
        prev_close = (q.get("ohlc") or {}).get("close")
        base_oi = prev_oi.get(int(c["instrument_token"]))
        price_chg = _pct(ltp, prev_close)
        oi_chg = (oi - base_oi) if (oi is not None and base_oi is not None) else None
        oi_chg_pct = _pct(oi, base_oi)
        if ltp is not None and oi is not None:
            snapshots.record(c["instrument_token"], ltp, oi, now)
        ref = snapshots.reference(c["instrument_token"], now)
        i_price = _pct(ltp, ref[1]) if ref else None
        i_oi_pct = _pct(oi, ref[2]) if ref else None
        ref30 = snapshots.reference(c["instrument_token"], now, LONG_REF_S)
        i30_price = _pct(ltp, ref30[1]) if ref30 else None
        i30_oi_pct = _pct(oi, ref30[2]) if ref30 else None
        depth = q.get("depth") or {}
        buy = depth.get("buy") or []
        sell = depth.get("sell") or []
        bid = buy[0].get("price") if buy else None
        ask = sell[0].get("price") if sell else None
        spread_pct = ((ask - bid) / ((ask + bid) / 2) * 100
                      if _is_positive_number(bid) and _is_positive_number(ask) and ask >= bid else None)
        quote_ts = q.get("timestamp") or q.get("last_trade_time")
        avg_px = q.get("average_price")
        vs_vwap = _pct(ltp, avg_px) if _is_positive_number(ltp) and _is_positive_number(avg_px) else None
        quote_age_s = None
        if quote_ts is not None:
            try:
                parsed_ts = pd.to_datetime(quote_ts, errors="coerce")
                if not pd.isna(parsed_ts):
                    parsed_dt = parsed_ts.to_pydatetime()
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
                    quote_age_s = max(0.0, now - parsed_dt.timestamp()) if now > 10_000_000 else None
            except Exception:
                quote_age_s = None
        valid_ltp = _is_positive_number(ltp)
        valid_oi = oi is not None and _is_nonnegative_number(oi)
        rows.append({
            "strike": float(c["strike"]), "type": c["instrument_type"], "symbol": c["tradingsymbol"],
            "token": int(c["instrument_token"]), "lot": int(c.get("lot_size") or 0),
            "ltp": float(ltp) if valid_ltp else None, "oi": float(oi) if valid_oi else None,
            "volume": q.get("volume"), "bid": bid, "ask": ask, "spread_pct": spread_pct,
            "quote_timestamp": quote_ts, "quote_age_s": quote_age_s,
            "quote_quality": "VALID" if valid_ltp and valid_oi else "INCOMPLETE",
            "price_chg_pct": price_chg, "base_oi": base_oi, "oi_chg": oi_chg, "oi_chg_pct": oi_chg_pct,
            "buildup": classify_buildup(price_chg, oi_chg_pct),
            "i_price_chg_pct": i_price, "i_oi_chg_pct": i_oi_pct,
            "i_oi_chg": (oi - ref[2]) if ref and oi is not None and ref[2] is not None else None,
            "i_buildup": classify_buildup(i_price, i_oi_pct),
            "avg_price": avg_px, "vs_vwap_pct": vs_vwap, "depth_imb": depth_imbalance(q),
            "oi_day_high": q.get("oi_day_high"), "oi_day_low": q.get("oi_day_low"),
            "total_buy_qty": q.get("buy_quantity"), "total_sell_qty": q.get("sell_quantity"),
            "i30_oi_chg_pct": i30_oi_pct, "i30_buildup": classify_buildup(i30_price, i30_oi_pct),
            "moneyness": moneyness(float(c["strike"]), c["instrument_type"], atm, all_strikes),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- analysis
def pcr(chain):
    """PCR for the DataFrame supplied. Use full_expiry_pcr for an entire expiry."""
    if chain is None or chain.empty or not {"type", "oi"}.issubset(chain.columns):
        return None
    ce = pd.to_numeric(chain.loc[chain["type"] == "CE", "oi"], errors="coerce").sum(min_count=1)
    pe = pd.to_numeric(chain.loc[chain["type"] == "PE", "oi"], errors="coerce").sum(min_count=1)
    if pd.isna(ce) or pd.isna(pe) or ce <= 0:
        return None
    return float(pe / ce)


def full_expiry_pcr(full_chain):
    """Full-expiry PCR; caller must pass all available strikes for one expiry."""
    return pcr(full_chain)


def max_pain(chain):
    """Max Pain for the supplied strike universe; pass the complete expiry chain."""
    if chain is None or chain.empty or not {"strike", "type", "oi"}.issubset(chain.columns):
        return None
    work = chain[["strike", "type", "oi"]].copy()
    work["strike"] = pd.to_numeric(work["strike"], errors="coerce")
    work["oi"] = pd.to_numeric(work["oi"], errors="coerce")
    work = work.dropna(subset=["strike"])
    strikes = sorted(work["strike"].unique())
    if not strikes:
        return None
    ce = work[work["type"] == "CE"].groupby("strike")["oi"].sum(min_count=1).fillna(0)
    pe = work[work["type"] == "PE"].groupby("strike")["oi"].sum(min_count=1).fillna(0)
    best, best_pain = None, None
    for k in strikes:
        call_pain = sum(max(k - strike, 0) * oi for strike, oi in ce.items())
        put_pain = sum(max(strike - k, 0) * oi for strike, oi in pe.items())
        pain = float(call_pain + put_pain)
        if best_pain is None or pain < best_pain:
            best, best_pain = k, pain
    return float(best)


def oi_concentration(chain, spot=None, top_n=5):
    """Top CE/PE OI strikes and distance from spot; descriptive, not a support/resistance guarantee."""
    result = {}
    if chain is None or chain.empty:
        return {"CE": [], "PE": []}
    for opt_type in ("CE", "PE"):
        sub = chain[chain["type"] == opt_type].copy()
        if sub.empty:
            result[opt_type] = []
            continue
        sub["oi"] = pd.to_numeric(sub["oi"], errors="coerce")
        sub = sub.dropna(subset=["oi"]).sort_values("oi", ascending=False).head(top_n)
        rows = []
        for _, r in sub.iterrows():
            strike = float(r["strike"])
            rows.append({"strike": strike, "oi": float(r["oi"]),
                         "oi_change": _safe_float(r.get("oi_chg")),
                         "oi_change_pct": _safe_float(r.get("oi_chg_pct")),
                         "distance_pct": ((strike - spot) / spot * 100) if _is_positive_number(spot) else None})
        result[opt_type] = rows
    return result


def full_expiry_metrics(full_chain, spot=None):
    """Full-expiry calculations. Do not pass an ATM-window-only DataFrame."""
    return {"pcr": full_expiry_pcr(full_chain), "max_pain": max_pain(full_chain),
            "oi_concentration": oi_concentration(full_chain, spot),
            "contracts": int(len(full_chain)) if full_chain is not None else 0}


def oi_walls(chain, spot):
    """Resistance = highest CE OI at/above spot, support = highest PE OI at/below spot."""
    ce = chain[(chain["type"] == "CE") & (chain["strike"] >= spot)].dropna(subset=["oi"])
    pe = chain[(chain["type"] == "PE") & (chain["strike"] <= spot)].dropna(subset=["oi"])
    res = float(ce.loc[ce["oi"].idxmax(), "strike"]) if len(ce) else None
    sup = float(pe.loc[pe["oi"].idxmax(), "strike"]) if len(pe) else None
    return sup, res


def bias_score(chain, atm, step, col="buildup", oi_col="oi_chg"):
    """OI-change weighted bullish(+1)/bearish(-1) score over ATM +/- BIAS_STRIKES. Returns (score, n_used)."""
    lo, hi = atm - BIAS_STRIKES * step, atm + BIAS_STRIKES * step
    near = chain[(chain["strike"] >= lo) & (chain["strike"] <= hi)]
    num = den = 0.0
    used = 0
    for _, r in near.iterrows():
        d = _DIRECTION.get((r["type"], r[col]))
        w = r.get(oi_col)
        if d is None or w is None or pd.isna(w):
            continue
        num += d * abs(w)
        den += abs(w)
        used += 1
    return (num / den if den else None), used


def _label(score):
    if score is None:
        return "n/a"
    return "BULLISH" if score >= BIAS_THRESHOLD else "BEARISH" if score <= -BIAS_THRESHOLD else "NEUTRAL / RANGE"


def _pick(chain, opt_type, strike):
    r = chain[(chain["type"] == opt_type) & (chain["strike"] == strike)]
    return None if r.empty else r.iloc[0]


def _leg(action, row, why):
    return {"Action": action, "Contract": row["symbol"], "Strike": row["strike"], "Moneyness": row["moneyness"],
            "Premium": row["ltp"], "Lot size": row["lot"],
            "Premium per lot": (row["ltp"] * row["lot"]) if row["ltp"] is not None else None, "Why": why}


def analyze(chain, spot, spot_change_pct, atm, step, full_chain=None):
    """Headline view + paper-research scenarios. Pass full_chain for expiry-wide metrics."""
    day_score, day_n = bias_score(chain, atm, step, "buildup", "oi_chg")
    int_score, int_n = bias_score(chain, atm, step, "i_buildup", "i_oi_chg")
    score = int_score if int_score is not None else day_score
    basis = "intraday (last ~10+ min)" if int_score is not None else "vs previous day"
    metric_chain = full_chain if full_chain is not None and not full_chain.empty else chain
    p = pcr(metric_chain)
    wall_chain = metric_chain
    if full_chain is not None and not full_chain.empty and spot:
        band = spot * WALL_RANGE_PCT / 100
        wall_chain = metric_chain[(metric_chain["strike"] >= spot - band) & (metric_chain["strike"] <= spot + band)]
    sup, res = oi_walls(wall_chain, spot)
    major_chain = metric_chain
    if full_chain is not None and not full_chain.empty and spot:
        mband = spot * MAJOR_WALL_RANGE_PCT / 100
        major_chain = metric_chain[(metric_chain["strike"] >= spot - mband) & (metric_chain["strike"] <= spot + mband)]
    major_sup, major_res = oi_walls(major_chain, spot)
    mp = max_pain(metric_chain)
    direction = _label(score)

    votes = []
    if score is not None and direction != "NEUTRAL / RANGE":
        votes.append(1 if score > 0 else -1)
    if p is not None:
        votes.append(1 if p >= 1.1 else -1 if p <= 0.9 else 0)
    if spot_change_pct is not None:
        votes.append(1 if spot_change_pct >= 0.15 else -1 if spot_change_pct <= -0.15 else 0)
    lead = 1 if direction == "BULLISH" else -1 if direction == "BEARISH" else 0
    agree = sum(1 for v in votes if lead and v == lead)
    strength = "n/a" if not lead else "Strong" if agree >= 3 else "Moderate" if agree == 2 else "Weak"
    quality = data_quality_report(chain, atm=atm, step=step)
    used_count = int(int_n if int_score is not None else day_n)
    evidence_quality = ("LOW" if quality["status"] == "INVALID" or used_count < 3 else
                       "MEDIUM" if quality["status"] == "WARNING" or used_count < 6 else "HIGH")

    ideas = []
    ce_atm, pe_atm = _pick(chain, "CE", atm), _pick(chain, "PE", atm)
    if direction == "BULLISH":
        itm_ce = _pick(chain, "CE", atm - step)
        if ce_atm is not None:
            ideas.append(_leg("BUY CE", ce_atm, "Bullish OI build-up; ATM gives the best delta/premium balance"))
        if itm_ce is not None:
            ideas.append(_leg("BUY CE", itm_ce, "ITM-1 option: higher delta, less time-decay drag"))
        wall = _pick(chain, "PE", sup) if sup is not None else None
        if wall is not None:
            ideas.append(_leg("SHORT PE", wall, "Put-writing at the highest-OI support wall (needs margin; risk is open-ended)"))
    elif direction == "BEARISH":
        itm_pe = _pick(chain, "PE", atm + step)
        if pe_atm is not None:
            ideas.append(_leg("BUY PE", pe_atm, "Bearish OI build-up; ATM gives the best delta/premium balance"))
        if itm_pe is not None:
            ideas.append(_leg("BUY PE", itm_pe, "ITM-1 option: higher delta, less time-decay drag"))
        wall = _pick(chain, "CE", res) if res is not None else None
        if wall is not None:
            ideas.append(_leg("SHORT CE", wall, "Call-writing at the highest-OI resistance wall (needs margin; risk is open-ended)"))
    return {"direction": direction, "strength": strength, "score": score, "basis": basis,
            "day_score": day_score, "intraday_score": int_score, "pcr": p, "max_pain": mp,
            "support": sup, "resistance": res, "major_support": major_sup, "major_resistance": major_res, "ideas": ideas,
            "oi_total_ce": float(metric_chain.loc[metric_chain["type"] == "CE", "oi"].fillna(0).sum()),
            "oi_total_pe": float(metric_chain.loc[metric_chain["type"] == "PE", "oi"].fillna(0).sum()),
            "pcr_scope": "FULL_EXPIRY" if full_chain is not None and not full_chain.empty else "SUPPLIED_CHAIN",
            "oi_concentration": oi_concentration(metric_chain, spot),
            "score_contracts_used": used_count, "evidence_quality": evidence_quality,
            "data_quality": quality}


def wide_view(chain):
    """Redesigned CE | strike | PE view; tolerates legacy and upgraded chain schemas."""
    cols = ["ltp", "bid", "ask", "spread_pct", "oi", "oi_chg", "oi_chg_pct",
            "price_chg_pct", "buildup", "i_buildup", "moneyness", "volume",
            "iv_pct", "delta", "gamma", "theta_per_day", "vega_per_iv_point", "quote_quality"]
    if chain is None or chain.empty:
        return pd.DataFrame(columns=["Strike"])
    available = [c for c in cols if c in chain.columns]
    ce = chain[chain["type"] == "CE"].set_index("strike")[available].add_prefix("CE ")
    pe = chain[chain["type"] == "PE"].set_index("strike")[available].add_prefix("PE ")
    return ce.join(pe, how="outer").sort_index().reset_index().rename(columns={"strike": "Strike"})


# ----------------------------------------------------------------------------------------------- trade calls
# Timed BUY-option calls built from the build-up view. PAPER / analysis only: nothing here sends an order.
import json
import os

CALL_START = dt.time(9, 30)      # new calls only inside this window (IST)
CALL_END = dt.time(15, 0)        # open calls are closed at this time
CALL_MIN_STRENGTH = ("Moderate", "Strong")
CALL_CONFIRM_S = 60              # all checks must keep passing this long before a call is issued (0 = immediately)
CALL_COOLDOWN_S = 900            # gap between two calls on one index
SL_PCT = 0.25                    # premium stop = entry x (1 - 25%)
T1_R = 1.0                       # target 1 = entry + 1R (R = entry x SL_PCT); after T1 the stop moves to cost
T2_R = 2.0                       # target 2 = entry + 2R
MIN_INDEX_SL_PCT = 0.15          # index invalidation is kept at least this far (%) from spot
EXPIRY_DAY_LAST_CALL = dt.time(13, 30)   # on the contract's expiry day no new BUY call after this time (theta decay)
MAX_CALLS_PER_INDEX_DAY = 4      # daily cap per index
PAUSE_AFTER_LOSSES = 2           # this many losing calls in a row on an index = no more new calls on it today
STRIKE_PICK_ORDER = (0, 1, 2)    # ATM, then ITM-1, then ITM-2 when the nearer strike was already used today
_OPEN = ("OPEN", "OPEN (T1 hit, SL at cost)")


# ----------------------------------------------------------------------------------------------- momentum
MOM_INTERVAL = "5minute"
MOM_ROC_BARS = 3             # 3 x 5 min = the last 15 minutes
MOM_MIN_ROC_PCT = 0.12       # index must have moved at least this % in those 15 minutes, in the call direction
MOM_MAX_EXT_PCT = 0.50       # but not be stretched more than this % away from its EMA21 (do not chase)
MOM_FAST, MOM_SLOW = 9, 21   # EMA periods on the 5-minute closes
MOM_OR_BARS = 3              # opening range = first 15 minutes (9:15 - 9:30)
MOM_CACHE_S = 60             # candles are re-fetched at most once a minute per index
MOM_STALE_MIN = 15           # candles older than this are ignored
MIN_ROOM_PCT = 0.25          # distance (% of spot) to the opposite OI wall needed for the move to run
WALL_STRENGTHEN_PCT = 5.0    # the opposite wall's OI must not have grown more than this % in the last 10+ minutes
SOFT_MIN = 2                 # of the 4 supporting checks (PCR, wall, other index, opening range) at least this many must pass
QUALITY_WARNING_PASSES = True    # True: data-quality WARNING passes when the traded ATM contract itself is fresh and priced


def fetch_index_candles(kite, token, now, days=5, interval=MOM_INTERVAL):
    """5-minute candles of the index (oldest first) from Kite. One historical call. Raises on API failure."""
    start = dt.datetime.combine(now.date() - dt.timedelta(days=days), dt.time(9, 0))
    end = dt.datetime.combine(now.date(), dt.time(15, 30))
    return list(kite.historical_data(int(token), start, end, interval))


def _ema(vals, n):
    k = 2.0 / (n + 1)
    e = vals[0]
    out = [e]
    for v in vals[1:]:
        e = v * k + e * (1 - k)
        out.append(e)
    return out


def momentum_view(candles, now):
    """Index momentum from 5-minute candles. Returns a dict with direction BULLISH / BEARISH / NONE.
    BULLISH needs: up at least MOM_MIN_ROC_PCT in the last 15 min, EMA9 above EMA21 and rising.  BEARISH mirrors it."""
    rows = [c for c in (candles or []) if c.get("close") is not None]
    if rows:     # the candle still forming repaints: use completed candles only
        start = pd.to_datetime(rows[-1]["date"])
        if start.tzinfo is not None:
            start = start.tz_localize(None)
        if (now.replace(tzinfo=None) - start.to_pydatetime()).total_seconds() < 300:
            rows = rows[:-1]
    need = MOM_SLOW + MOM_ROC_BARS + 1
    out = {"direction": "NONE", "reason": None, "roc_pct": None, "ext_pct": None, "orb_break": None,
           "orb_high": None, "orb_low": None, "last": None, "bars": len(rows)}
    if len(rows) < need:
        out["reason"] = f"only {len(rows)} five-minute candles from Kite (need {need})" if rows else "no candles from Kite"
        return out
    last_ts = pd.to_datetime(rows[-1]["date"])
    if last_ts.tzinfo is not None:
        last_ts = last_ts.tz_localize(None)
    if (now.replace(tzinfo=None) - last_ts.to_pydatetime()).total_seconds() > MOM_STALE_MIN * 60:
        out["reason"] = f"candles are stale (last one {last_ts:%d %b %H:%M})"
        return out
    closes = [float(c["close"]) for c in rows]
    fast, slow = _ema(closes, MOM_FAST), _ema(closes, MOM_SLOW)
    last = closes[-1]
    roc = (last / closes[-1 - MOM_ROC_BARS] - 1) * 100
    ext = (last / slow[-1] - 1) * 100
    up_trend = fast[-1] > slow[-1] and fast[-1] > fast[-3]
    dn_trend = fast[-1] < slow[-1] and fast[-1] < fast[-3]
    today = [c for c in rows if pd.to_datetime(c["date"]).date() == now.date()]
    if len(today) > MOM_OR_BARS:
        first = today[:MOM_OR_BARS]
        hi = max(float(c["high"]) for c in first if c.get("high") is not None)
        lo = min(float(c["low"]) for c in first if c.get("low") is not None)
        out.update(orb_high=hi, orb_low=lo, orb_break="above" if last > hi else "below" if last < lo else None)
    out.update(roc_pct=roc, ext_pct=ext, last=last, ema_fast=fast[-1], ema_slow=slow[-1])
    if roc >= MOM_MIN_ROC_PCT and up_trend:
        out["direction"] = "BULLISH"
    elif roc <= -MOM_MIN_ROC_PCT and dn_trend:
        out["direction"] = "BEARISH"
    else:
        out["reason"] = f"15-min move {roc:+.2f}% (needs {MOM_MIN_ROC_PCT:.2f}% plus an EMA9/21 trend in the same direction)"
    return out


def _opt_row(chain, opt_type, strike):
    if strike is None:
        return None
    r = chain[(chain["type"] == opt_type) & (chain["strike"] == strike)]
    return None if r.empty else r.iloc[0]


def _num(v):
    return v is not None and not pd.isna(v)


def research(view, chain, spot, atm, mom, peer_dir=None):
    """The pre-call research: index momentum plus what the option chain says. Returns
    {'direction', 'passed', 'checks': [{'label','ok','detail','hard'}], 'ok', 'total', 'waiting'}.
    HARD checks must all pass; of the 4 SOFT checks at least SOFT_MIN must pass. Missing data counts as a fail."""
    mom = mom or {}
    d = mom.get("direction", "NONE")
    checks = []

    def add(label, ok, detail, hard=True):
        checks.append({"label": label, "ok": bool(ok), "detail": detail, "hard": hard})

    if d not in ("BULLISH", "BEARISH"):
        add("Index momentum", False, mom.get("reason") or "no momentum data")
        return {"direction": "NONE", "passed": False, "checks": checks, "ok": 0, "total": 1, "waiting": checks[0]["detail"]}
    bull = d == "BULLISH"
    ot = "CE" if bull else "PE"
    roc, ext = mom["roc_pct"], mom["ext_pct"]
    quality = data_quality_report(chain, QUOTE_STALE_S, atm=atm)
    # Only INVALID data (under 70% of the core strikes priced) or a bad quote on the contract we would actually buy
    # blocks a call. One stale / unpriced far strike (status WARNING) used to block every call.
    atm_row = _opt_row(chain, ot, atm)
    atm_age = None if atm_row is None else atm_row.get("quote_age_s")
    atm_ok = (atm_row is not None and _is_positive_number(atm_row.get("ltp"))
              and not (_num(atm_age) and atm_age > QUOTE_STALE_S))
    quality_ok = quality.get("status") == "VALID" or (QUALITY_WARNING_PASSES and quality.get("status") == "WARNING" and atm_ok)
    quality_detail = (f"{quality.get('scope', '')}: {quality.get('coverage_pct', 0):.1f}% valid; "
                      f"{quality.get('stale_quotes', 0)} stale; "
                      f"{quality.get('unknown_timestamps', 0)} timestamp unknown"
                      + ("" if quality.get("status") == "VALID" else f" [{quality.get('status')}; traded ATM {ot} {'ok' if atm_ok else 'BAD'}]"))
    add("Market data quality", quality_ok, quality_detail, hard=True)
    add("Index momentum", True, f"{roc:+.2f}% in the last 15 min")
    add("Trend (EMA 9 / 21)", True, f"EMA9 {'above' if bull else 'below'} EMA21 and {'rising' if bull else 'falling'}")
    add("Not chasing", (ext <= MOM_MAX_EXT_PCT) if bull else (ext >= -MOM_MAX_EXT_PCT),
        f"{abs(ext):.2f}% from EMA21 (limit {MOM_MAX_EXT_PCT:.2f}%)")
    add("OI build-up agrees", view.get("direction") == d and view.get("strength") in CALL_MIN_STRENGTH,
        f"OI view {view.get('direction')} / {view.get('strength')}")
    row = _opt_row(chain, ot, atm)
    prem, src = None, ""
    if row is not None:
        prem, src = row.get("i_price_chg_pct"), "in the last 10+ min"
        if not _num(prem):
            prem, src = row.get("price_chg_pct"), "vs previous close"
    add("Option premium rising", _num(prem) and prem > 0,
        f"ATM {ot} {prem:+.1f}% {src}" if _num(prem) else "no premium data")
    spread = None if row is None else row.get("spread_pct")
    add("Tight bid-ask spread", _num(spread) and spread <= MAX_SPREAD_PCT,
        f"ATM {ot} spread {spread:.2f}% (limit {MAX_SPREAD_PCT:.1f}%)" if _num(spread) else "no bid/ask depth from Kite")
    wall = view.get("resistance") if bull else view.get("support")       # OI wall strike (exact strike: used for the OI-growth check)
    zone = view.get("resistance_zone") if bull else view.get("support_zone")   # nearest intraday level from price + OI
    ref = zone["price"] if zone else wall
    if ref is None:
        add("Room to run", False, "no intraday level or OI wall; cannot validate room", hard=True)
    else:
        room = ((ref - spot) if bull else (spot - ref)) / spot * 100
        what = " + ".join(zone["sources"]) if zone else "OI wall"
        add("Room to run", room >= MIN_ROOM_PCT, f"{room:.2f}% to {ref:,.0f} ({what}) (needs {MIN_ROOM_PCT:.2f}%)")
    p = view.get("pcr")
    add("PCR agrees", _num(p) and (p >= 1.0 if bull else p <= 1.0), "no PCR" if not _num(p) else f"PCR {p:.2f}", hard=False)
    wrow = _opt_row(chain, "CE" if bull else "PE", wall)
    wchg = None if wrow is None else wrow.get("i_oi_chg_pct")
    add("Opposite wall not growing", _num(wchg) and wchg < WALL_STRENGTHEN_PCT,
        f"{wall:,.0f} OI {wchg:+.1f}% in the last 10+ min" if _num(wchg) else "no 10-minute OI history yet", hard=False)
    add("Other index agrees", peer_dir == d, f"other index: {peer_dir or 'not scanned'}", hard=False)
    brk = mom.get("orb_break")
    add("Opening range break", brk == ("above" if bull else "below"),
        f"{index_word(brk)} the 9:15-9:30 range", hard=False)
    hard_ok = all(c["ok"] for c in checks if c["hard"])
    soft_ok = sum(1 for c in checks if not c["hard"] and c["ok"])
    passed = hard_ok and soft_ok >= SOFT_MIN
    failed_hard = [c for c in checks if c["hard"] and not c["ok"]]
    waiting = (f"{failed_hard[0]['label']}: {failed_hard[0]['detail']}" if failed_hard
               else "" if passed else f"only {soft_ok} of 4 supporting checks (need {SOFT_MIN})")
    return {"direction": d, "passed": passed, "checks": checks, "ok": sum(1 for c in checks if c["ok"]),
            "total": len(checks), "waiting": waiting}


def index_word(brk):
    return {"above": "price is above", "below": "price is below"}.get(brk, "price is inside")


def in_call_window(now):
    t = now.time().replace(tzinfo=None)
    return now.weekday() < 5 and CALL_START <= t <= CALL_END


def _index_invalidation(direction, spot, support, resistance):
    """Spot level that cancels the idea: the opposite OI wall, but never closer than MIN_INDEX_SL_PCT."""
    gap = spot * MIN_INDEX_SL_PCT / 100
    if direction == "BEARISH":
        lvl = resistance if resistance is not None and resistance > spot + gap else spot + gap
    else:
        lvl = support if support is not None and support < spot - gap else spot - gap
    return float(lvl)


class SignalBook:
    """Trade calls with history. Rules: 9:30-15:00 only, one open call per index, a strike is never called twice
    on the same day (same index + expiry), every call carries entry / stop / targets / exit rules.
    History is kept in a JSON file so it survives page reloads."""

    def __init__(self, path=None, estimated_cost_per_lot=None, slippage_per_unit=None):
        self.path = path
        # estimated_cost_per_lot=None -> the statutory charge model (trade_charges); a number -> that flat rupee amount per lot
        self.estimated_cost_per_lot = None if estimated_cost_per_lot is None else max(0.0, float(estimated_cost_per_lot))
        self.slippage_per_unit = DEFAULT_SLIPPAGE_PER_UNIT if slippage_per_unit is None else max(0.0, float(slippage_per_unit))
        self.signals = []
        self._pending = {}           # index -> (direction, first_seen_ts)
        self._last_call_ts = {}      # index -> ts
        self.last_research = {}      # index -> latest research() result (for the screen)
        self.gate_stats = {}         # index -> {"day", "scans", "passed", "fails": {label: n}, "first": {label: n}} (today, in memory)
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.signals = json.load(f)
            except Exception:
                self.signals = []
        self._restore_state()

    def _restore_state(self):
        """After a restart, rebuild the cooldown clock from the saved history so a restart cannot skip the cooldown."""
        for s in self.signals:
            try:
                ts = dt.datetime.fromisoformat(f"{s['date']} {s['time']}").replace(tzinfo=IST).timestamp()
            except Exception:
                continue
            self._last_call_ts[s["index"]] = max(self._last_call_ts.get(s["index"], 0.0), ts)

    # ---- persistence
    def _save(self):
        if not self.path:
            return
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.signals[-1000:], f, indent=1, default=str)
        except Exception:
            pass
        try:   # CSV mirror, opens directly in Excel
            pd.DataFrame(self.signals[-1000:]).drop(columns=["checks"], errors="ignore").to_csv(
                os.path.splitext(self.path)[0] + ".csv", index=False)
        except Exception:
            pass

    # ---- queries
    def used_strikes(self, day, index, expiry):
        return {s["strike"] for s in self.signals
                if s["date"] == str(day) and s["index"] == index and s["expiry"] == str(expiry)}

    def open_calls(self, index=None):
        return [s for s in self.signals if s["status"] in _OPEN and (index is None or s["index"] == index)]

    def history(self, day=None, index=None, opt_type=None):
        rows = [s for s in self.signals if (day is None or s["date"] == str(day)) and (index is None or s["index"] == index)
                and (opt_type is None or s["type"] == opt_type)]
        return pd.DataFrame(rows[::-1])

    def breakdown(self, day=None):
        """Calls, wins and net P&L per lot for each index and option type (closed calls only)."""
        rows = [s for s in self.signals if (day is None or s["date"] == str(day)) and s["status"] not in _OPEN
                and s.get("pnl_per_lot") is not None]
        out = []
        for index in CALL_INDICES:
            for t in ("CE", "PE"):
                sub = [s["pnl_per_lot"] for s in rows if s["index"] == index and s["type"] == t]
                out.append({"Index": index, "Type": t, "Closed": len(sub), "Wins": sum(1 for x in sub if x > 0),
                            "Net P&L per lot": float(sum(sub))})
        return pd.DataFrame(out)

    def _count_gates(self, index, res, now):
        """Telemetry: how often each check failed today, and which check failed FIRST (the one the screen shows). Only counts
        scans inside the call window, so the pre-9:30 and post-3:00 scans do not distort it."""
        if not in_call_window(now):
            return
        g = self.gate_stats.get(index)
        if not g or g["day"] != str(now.date()):
            g = self.gate_stats[index] = {"day": str(now.date()), "scans": 0, "passed": 0, "fails": {}, "first": {}}
        g["scans"] += 1
        if res["passed"]:
            g["passed"] += 1
            return
        bad = [c["label"] for c in res["checks"] if not c["ok"]]
        for lab in bad:
            g["fails"][lab] = g["fails"].get(lab, 0) + 1
        hard = [c["label"] for c in res["checks"] if c["hard"] and not c["ok"]]
        first = (hard or bad or ["Supporting checks (need %d of 4)" % SOFT_MIN])[0]
        g["first"][first] = g["first"].get(first, 0) + 1

    def _blocked(self, index, expiry, now):
        """Risk controls. Returns a reason string when no new call is allowed on this index right now, else None."""
        if expiry == now.date() and now.time().replace(tzinfo=None) > EXPIRY_DAY_LAST_CALL:
            return f"expiry day: no new calls after {EXPIRY_DAY_LAST_CALL:%H:%M}"
        today = [s for s in self.signals if s["date"] == str(now.date()) and s["index"] == index]
        if len(today) >= MAX_CALLS_PER_INDEX_DAY:
            return f"daily cap of {MAX_CALLS_PER_INDEX_DAY} calls reached"
        closed = [s for s in today if s["status"] not in _OPEN]
        last = closed[-PAUSE_AFTER_LOSSES:]
        if len(last) == PAUSE_AFTER_LOSSES and all((s.get("pnl_per_lot") or 0) < 0 for s in last):
            return f"paused after {PAUSE_AFTER_LOSSES} losing calls in a row"
        return None

    def stats(self, day=None):
        rows = [s for s in self.signals if (day is None or s["date"] == str(day)) and s["status"] not in _OPEN]
        pnl = [s["pnl_per_lot"] for s in rows if s.get("pnl_per_lot") is not None]
        wins = sum(1 for p in pnl if p > 0)
        return {"closed": len(pnl), "wins": wins, "pnl_per_lot": float(sum(pnl)),
                "open": len(self.open_calls())}

    # ---- issuing a call
    def maybe_issue(self, index, expiry, view, chain, spot, atm, step, now, mom=None, peer_dir=None, fut=None, vix=None):
        """Returns the new call dict, or None. Call after analyze(). `mom` is momentum_view() of the index and
        `peer_dir` the momentum direction of the other index. A call needs the whole research() to pass."""
        ts = now.timestamp()
        res = research(view, chain, spot, atm, mom, peer_dir)
        self.last_research[index] = dict(res, time=f"{now:%H:%M:%S}")
        self._count_gates(index, res, now)
        direction = res["direction"]
        if not res["passed"]:
            self._pending.pop(index, None)
            return None
        seen = self._pending.get(index)
        if not seen or seen[0] != direction:
            self._pending[index] = (direction, ts)
            seen = self._pending[index]
        if not in_call_window(now) or self.open_calls(index):
            return None
        if self._blocked(index, expiry, now):
            return None
        if ts - seen[1] < CALL_CONFIRM_S:
            return None
        if ts - self._last_call_ts.get(index, 0) < CALL_COOLDOWN_S:
            return None
        opt_type = "CE" if direction == "BULLISH" else "PE"
        used = self.used_strikes(now.date(), index, expiry)
        row = None
        for k in STRIKE_PICK_ORDER:          # ATM, ITM-1, ITM-2 (ITM = lower strike for CE, higher for PE)
            strike = atm - k * step if opt_type == "CE" else atm + k * step
            if strike in used:
                continue
            r = chain[(chain["type"] == opt_type) & (chain["strike"] == strike)]
            if not r.empty and r.iloc[0]["ltp"]:
                row = r.iloc[0]
                break
        if row is None:
            return None
        entry = round(float(row["ltp"]), 2)
        r_amt = entry * SL_PCT
        roc = mom["roc_pct"]
        sig = {
            "id": f"{index}-{now:%Y%m%d-%H%M%S}", "date": str(now.date()), "time": f"{now:%H:%M:%S}",
            "index": index, "expiry": str(expiry), "direction": direction, "type": opt_type, "setup": "Momentum",
            "strike": float(row["strike"]), "symbol": row["symbol"], "zone": row["moneyness"], "lot": int(row["lot"] or 0),
            "entry": entry, "sl": round(entry - r_amt, 2),
            "t1": round(entry + T1_R * r_amt, 2), "t2": round(entry + T2_R * r_amt, 2),
            "spot_entry": round(float(spot), 2),
            "spot_invalid": round(_index_invalidation(direction, spot, view.get("support_level") or view.get("support"),
                                                      view.get("resistance_level") or view.get("resistance")), 2),
            "basis": view["basis"], "strength": view["strength"], "mom_roc": round(float(roc), 2),
            "score": None if view["score"] is None else round(float(view["score"]), 2),
            "why": (f"Momentum {'up' if direction == 'BULLISH' else 'down'} {roc:+.2f}% in 15 min, "
                    f"{res['ok']}/{res['total']} checks passed; levels {view.get('support_level') or view.get('support') or 0:,.0f}-{view.get('resistance_level') or view.get('resistance') or 0:,.0f}"),
            "vix": (vix or {}).get("ltp"), "vix_chg_pct": None if (vix or {}).get("change_pct") is None else round(float(vix["change_pct"]), 2),
            "atm_vs_vwap_pct": None, "atm_depth_imb": None,
            "fut_label": (fut or {}).get("label") if (fut or {}).get("status") == "VALID" else None,
            "fut_dir": (fut or {}).get("direction") if (fut or {}).get("status") == "VALID" else None,
            "fut_basis_pct": None if (fut or {}).get("basis_pct") is None else round(float(fut["basis_pct"]), 3),
            "fut_i_oi_chg_pct": None if (fut or {}).get("i_oi_chg_pct") is None else round(float(fut["i_oi_chg_pct"]), 3),
            "checks": res["checks"],
            "checks_txt": " | ".join(f"{'OK' if c['ok'] else 'NO'} {c['label']}: {c['detail']}" for c in res["checks"]),
            "status": "OPEN", "t1_hit": False, "sl_now": round(entry - r_amt, 2),
            "high": entry, "last_ltp": entry, "exit_price": None, "exit_time": None, "pnl_per_lot": None,
        }
        for k_, c_ in (("atm_vs_vwap_pct", "vs_vwap_pct"), ("atm_depth_imb", "depth_imb")):
            v_ = row.get(c_)
            sig[k_] = round(float(v_), 3) if _num(v_) else None
        self.signals.append(sig)
        self._last_call_ts[index] = ts
        self._save()
        return sig

    # ---- tracking open calls
    def _close(self, sig, status, price, now):
        sig["status"] = status
        sig["exit_price"] = None if price is None else round(float(price), 2)
        sig["exit_time"] = f"{now:%H:%M:%S}"
        if price is not None:
            gross = (float(price) - sig["entry"]) * sig["lot"]
            slippage_cost = self.slippage_per_unit * sig["lot"] * 2
            if self.estimated_cost_per_lot is None:
                exch = INDEX_CONFIG.get(sig.get("index"), {}).get("exchange", "NFO")
                charges = trade_charges(sig["entry"], price, sig["lot"], exch)
            else:
                charges = self.estimated_cost_per_lot
            estimated_cost = charges + slippage_cost
            sig["charges_per_lot"], sig["slippage_per_lot"] = round(charges, 2), round(slippage_cost, 2)
            sig["pnl_gross_per_lot"] = round(gross, 2)
            sig["estimated_cost_per_lot"] = round(estimated_cost, 2)
            sig["pnl_net_per_lot"] = round(gross - estimated_cost, 2)
            # Backward-compatible key now represents net P&L when costs are configured.
            sig["pnl_per_lot"] = sig["pnl_net_per_lot"]

    def update(self, index, chain, spot, view, now, mom=None):
        """Check the open calls of `index` against the latest prices. Returns the calls that changed."""
        changed = []
        for sig in self.open_calls(index):
            row = chain[chain["symbol"] == sig["symbol"]]
            ltp = float(row.iloc[0]["ltp"]) if not row.empty and row.iloc[0]["ltp"] else None
            if ltp is not None:
                sig["last_ltp"] = ltp
                sig["high"] = max(sig["high"], ltp)
            bear = sig["direction"] == "BEARISH"
            opposite = view["direction"] in ("BULLISH", "BEARISH") and view["direction"] != sig["direction"] \
                and view["strength"] in CALL_MIN_STRENGTH
            mom_flip = bool(mom) and mom.get("direction") in ("BULLISH", "BEARISH") and mom["direction"] != sig["direction"]
            before = (sig["status"], sig["sl_now"])
            if sig["date"] != str(now.date()):
                self._close(sig, "EOD (not tracked)", sig["last_ltp"], now)
            elif ltp is not None and ltp <= sig["sl_now"]:
                self._close(sig, "TRAIL EXIT (cost)" if sig["t1_hit"] else "SL HIT", ltp, now)
            elif ltp is not None and ltp >= sig["t2"]:
                self._close(sig, "TARGET 2", ltp, now)
            elif (spot >= sig["spot_invalid"]) if bear else (spot <= sig["spot_invalid"]):
                self._close(sig, "INDEX SL", ltp or sig["last_ltp"], now)
            elif mom_flip:
                self._close(sig, "MOMENTUM REVERSAL", ltp or sig["last_ltp"], now)
            elif opposite:
                self._close(sig, "BUILD-UP REVERSAL", ltp or sig["last_ltp"], now)
            elif now.time().replace(tzinfo=None) >= CALL_END:
                self._close(sig, "TIME EXIT 3:00 PM", ltp or sig["last_ltp"], now)
            elif ltp is not None and ltp >= sig["t1"] and not sig["t1_hit"]:
                sig["t1_hit"] = True
                sig["sl_now"] = sig["entry"]
                sig["status"] = "OPEN (T1 hit, SL at cost)"
            if (sig["status"], sig["sl_now"]) != before:
                changed.append(sig)
        if changed:
            self._save()
        return changed


# ----------------------------------------------------------------------------------------------- intraday support / resistance (added in 2.3)
# Support and resistance for INTRADAY use: the nearest zones around spot built from price and OI together, instead of the one
# biggest OI strike in a wide band. Sources: swing lows/highs of the last LEVEL_SESSIONS sessions' closed 5-minute candles
# (confirmed by LEVEL_SWING_BARS candles each side), the day's and previous day's high/low, and the OI wall within WALL_RANGE_PCT.
# Levels closer than LEVEL_MERGE_PCT to each other become one zone; a zone with more than one source is a confluence.
LEVEL_SWING_BARS = 6          # 6 x 5 min = 30 minutes each side before a swing counts
LEVEL_SESSIONS = 3            # sessions of candles scanned for swings
LEVEL_MERGE_PCT = 0.10        # levels this close (% of price) are one zone
LEVEL_MIN_PCT = 0.05          # a level closer to spot than this is not actionable
LEVEL_MAX_PCT = 1.5           # farther than this is not an intraday level


def _level_zones(items):
    groups = []
    for price, label in sorted(items):
        if groups and price - groups[-1][-1][0] <= price * LEVEL_MERGE_PCT / 100:
            groups[-1].append((price, label))
        else:
            groups.append([(price, label)])
    zones = []
    for g in groups:
        prices = [p for p, _ in g]
        sources = sorted({lab for _, lab in g})
        zones.append({"price": sum(prices) / len(prices), "low": min(prices), "high": max(prices),
                      "sources": sources, "strength": len(sources), "touches": len(g)})
    return zones


def intraday_levels(candles, spot, now, oi_support=None, oi_resistance=None):
    """Nearest support (below spot) and resistance (above spot) zones. Returns {'support', 'resistance', 'supports',
    'resistances'}; 'support' / 'resistance' are the nearest zone (dict with price, sources, strength, gap_pct) or None, and
    'supports' / 'resistances' hold up to three zones, nearest first. Without candles only the OI walls are used."""
    out = {"support": None, "resistance": None, "supports": [], "resistances": []}
    if not _is_positive_number(spot):
        return out
    spot = float(spot)
    found = []                                         # (price, source)
    rows = _closed_candles(candles, now)
    if rows:
        dates = [_naive_ts(r["date"]).date() for r in rows]
        sessions = sorted(set(dates))
        keep = set(sessions[-LEVEL_SESSIONS:])
        sel = [i for i, d in enumerate(dates) if d in keep]
        rk, dk = [rows[i] for i in sel], [dates[i] for i in sel]
        h, lo = [float(r["high"]) for r in rk], [float(r["low"]) for r in rk]
        n = LEVEL_SWING_BARS
        for i in range(n, len(rk) - n):
            if h[i] > max(h[i - n:i]) and h[i] >= max(h[i + 1:i + n + 1]):
                found.append((h[i], "swing high"))
            if lo[i] < min(lo[i - n:i]) and lo[i] <= min(lo[i + 1:i + n + 1]):
                found.append((lo[i], "swing low"))
        today = [k for k, d in enumerate(dk) if d == sessions[-1]]
        found.append((max(h[k] for k in today), "day high"))
        found.append((min(lo[k] for k in today), "day low"))
        if len(sessions) >= 2:
            prev = [k for k, d in enumerate(dk) if d == sessions[-2]]
            found.append((max(h[k] for k in prev), "prev day high"))
            found.append((min(lo[k] for k in prev), "prev day low"))
    for wall in (oi_support, oi_resistance):
        if _is_positive_number(wall):
            found.append((float(wall), "OI wall"))
    gap_min, gap_max = spot * LEVEL_MIN_PCT / 100, spot * LEVEL_MAX_PCT / 100
    below = [(p, lab) for p, lab in found if gap_min <= spot - p <= gap_max]
    above = [(p, lab) for p, lab in found if gap_min <= p - spot <= gap_max]
    for key, items, sign in (("supports", below, -1), ("resistances", above, 1)):
        zones = _level_zones(items)
        for z in zones:
            z["gap_pct"] = abs(z["price"] - spot) / spot * 100
        zones.sort(key=lambda z: z["gap_pct"])
        out[key] = zones[:3]
    out["support"] = out["supports"][0] if out["supports"] else None
    out["resistance"] = out["resistances"][0] if out["resistances"] else None
    return out


def apply_levels(view, levels):
    """Attach the intraday zones to an analyze() view: support_level / resistance_level (price), support_zone /
    resistance_zone (detail) and levels (all). The OI wall strikes in view['support'] / view['resistance'] are unchanged."""
    view["levels"] = levels
    for side in ("support", "resistance"):
        z = levels.get(side)
        view[f"{side}_zone"] = z
        view[f"{side}_level"] = None if z is None else round(float(z["price"]), 1)
    return view


# ----------------------------------------------------------------------------------------------- 1-lot plan (added in 2.2)
def lot_plan(entry, lot):
    """Entry / stop / targets and the rupee amounts for exactly ONE lot. Every call and alert is sized this way,
    never against the whole capital. Uses the same SL / T1 / T2 rules as SignalBook."""
    entry, lot = float(entry), int(lot or 0)
    r = entry * SL_PCT
    return {"entry": round(entry, 2), "sl": round(entry - r, 2),
            "t1": round(entry + T1_R * r, 2), "t2": round(entry + T2_R * r, 2),
            "lot": lot, "cost_1lot": round(entry * lot, 2), "risk_1lot": round(r * lot, 2),
            "reward_t1_1lot": round(T1_R * r * lot, 2), "reward_t2_1lot": round(T2_R * r * lot, 2)}


# ----------------------------------------------------------------------------------------------- Fibonacci 0.50 reversal (added in 2.2)
# What it looks for, on CLOSED 5-minute candles of the index (NIFTY / SENSEX / BANKNIFTY):
#   1. A swing leg between support and resistance: highest high and lowest low of the last FIB_WINDOW_BARS candles.
#      Low first, then high  = UP leg (trend up, support -> resistance);  High first, then low = DOWN leg.
#   2. The pullback against that leg (after the leg's last extreme) reaches the 0.50 retracement.
#   3. A closed candle touches the 0.50 zone (itself or the candle before) and closes back on the trend side of 0.50 with
#      a body in the trend direction  ->  REVERSAL (UP leg: BULLISH -> CE side, DOWN leg: BEARISH -> PE side).
#   A pullback whose low goes past the 0.618 level is not a 0.50 reversal (TOO DEEP).
# Only closed candles are used, and the check is repeated as of the last FIB_ACTIVE_BARS candles, so a reversal that already
# ran on to a new high/low is still reported while it is fresh (no repainting, no look-ahead).
FIB_WINDOW_BARS = 75          # closed 5-minute candles that define the swing high / low (~one session)
FIB_MIN_BARS = 12             # fewer closed candles than this = no view
FIB_MIN_LEG_PCT = 0.30        # support -> resistance distance must be at least this % of price, else it is just noise
FIB_TOUCH_TOL_LEG = 0.05      # "touching 0.50" = within 5% of the leg size of that level ...
FIB_TOUCH_TOL_MIN_PCT = 0.02  # ... but never tighter than this % of price
FIB_MAX_DEPTH = 0.618         # a pullback low beyond this retracement is not a 0.50 reversal
FIB_ACTIVE_BARS = 3           # a confirmed reversal stays "active" for this many closed candles (15 min)
FIB_APPROACH_PCT = 0.15       # within this % above/below the 0.50 level = APPROACHING
FIB_CONFLUENCE_PCT = 0.15     # an extra level (OI wall, previous day high/low) this close to 0.50 counts as confluence
FIB_RATIOS = (0.382, 0.5, 0.618)
_FIB_OPT = {"BULLISH": "CE", "BEARISH": "PE"}


def _naive_ts(value):
    ts = pd.Timestamp(value)
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def _closed_candles(candles, now, bar_s=300):
    """Candles with valid OHLC, oldest first, WITHOUT the candle that is still forming (it repaints)."""
    rows = [c for c in (candles or []) if c.get("date") is not None
            and all(_num(c.get(k)) for k in ("open", "high", "low", "close"))]
    if rows and (_naive_ts(now) - _naive_ts(rows[-1]["date"])).total_seconds() < bar_s:
        rows = rows[:-1]
    return rows


def _fib_state(rows):
    """Fibonacci state as of the last candle of `rows` (closed candles, oldest first). Pure function, no look-ahead.
    status: NO LEG | NO PULLBACK | WAITING | APPROACHING | TOUCHED | TOO DEEP | FAILED | CONFIRMED (with 'k', the index of
    the reversal candle in `rows`)."""
    N = len(rows)
    o = [float(r["open"]) for r in rows]
    h = [float(r["high"]) for r in rows]
    lo = [float(r["low"]) for r in rows]
    c = [float(r["close"]) for r in rows]
    base = max(0, N - FIB_WINDOW_BARS)
    hi_px, lo_px = max(h[base:]), min(lo[base:])
    hi_i = max(i for i in range(base, N) if h[i] == hi_px)        # latest bar when the extreme repeats
    lo_i = max(i for i in range(base, N) if lo[i] == lo_px)
    if hi_i == lo_i or (hi_px - lo_px) / hi_px * 100 < FIB_MIN_LEG_PCT:
        return {"status": "NO LEG", "reason": f"swing range under {FIB_MIN_LEG_PCT:.2f}% of price: no usable support/resistance leg"}
    up = lo_i < hi_i                                              # low came first, then the high: up leg
    leg = hi_px - lo_px
    end_i, end_px = (hi_i, hi_px) if up else (lo_i, lo_px)       # the extreme the pullback is measured from
    start_px = lo_px if up else hi_px

    def lvl(f):
        return end_px - f * leg if up else end_px + f * leg

    l50, l_max = lvl(0.5), lvl(FIB_MAX_DEPTH)
    tol = max(leg * FIB_TOUCH_TOL_LEG, end_px * FIB_TOUCH_TOL_MIN_PCT / 100)
    st = {"trend": "UP" if up else "DOWN", "support": lo_px, "resistance": hi_px, "leg_start": start_px, "leg_end": end_px,
          "leg_end_i": end_i, "leg_pts": leg, "fib_382": lvl(0.382), "fib_50": l50, "fib_618": lvl(0.618),
          "fib_max": l_max, "tol": tol}
    pb = list(range(end_i + 1, N))                                # the pullback candles
    if not pb:
        return dict(st, status="NO PULLBACK", reason="price is still at the leg's extreme: no pullback yet")
    touch = {j: (lo[j] <= l50 + tol) if up else (h[j] >= l50 - tol) for j in pb}
    ext, depth = None, {}
    for j in pb:
        ext = (lo[j] if ext is None else min(ext, lo[j])) if up else (h[j] if ext is None else max(ext, h[j]))
        depth[j] = ((end_px - ext) if up else (ext - end_px)) / leg
    k = None
    for j in pb:
        near = touch[j] or touch.get(j - 1, False)
        body_ok = (c[j] > l50 and c[j] > o[j]) if up else (c[j] < l50 and c[j] < o[j])
        if near and body_ok and depth[j] <= FIB_MAX_DEPTH:
            k = j
            break
    st["depth"] = depth[pb[-1]]
    if k is not None:
        later = range(k + 1, N)
        failed = any((c[j] < l50 - tol) if up else (c[j] > l50 + tol) for j in later) \
            or any((lo[j] < l_max) if up else (h[j] > l_max) for j in later)
        touch_j = max(j for j in pb if j <= k and touch[j])
        return dict(st, status="FAILED" if failed else "CONFIRMED", k=k, touch_i=touch_j,
                    reason="reversal candle closed beyond 0.50, then price fell back through it" if failed else "")
    if st["depth"] > FIB_MAX_DEPTH:
        return dict(st, status="TOO DEEP", reason=f"pullback reached {st['depth']:.2f} of the leg, past {FIB_MAX_DEPTH}")
    touched = [j for j in pb if touch[j]]
    if touched and N - 1 - touched[-1] < FIB_ACTIVE_BARS:
        return dict(st, status="TOUCHED", touch_i=touched[-1],
                    reason="0.50 touched, waiting for a closed candle that rejects it")
    gap = ((c[-1] - l50) if up else (l50 - c[-1])) / c[-1] * 100
    if 0 <= gap <= FIB_APPROACH_PCT:
        return dict(st, status="APPROACHING", reason=f"{gap:.2f}% from the 0.50 level")
    return dict(st, status="WAITING", reason=f"{abs(gap):.2f}% {'above' if gap >= 0 else 'beyond'} the 0.50 level")


def fib_reversal_view(candles, now, levels=None):
    """Status of the Fibonacci 0.50 reversal for ONE index from its 5-minute candles (kite.historical_data rows).
    `levels` = optional {name: price} extra support/resistance levels (OI walls, previous day high/low) for confluence.
    Returns a dict; 'status' is one of NO DATA | STALE | NO LEG | NO PULLBACK | WAITING | APPROACHING | TOUCHED |
    TOO DEEP | FAILED | EXPIRED | REVERSAL. Only REVERSAL carries a 'signal' (BULLISH / BEARISH) and an 'option_type'."""
    out = {"status": "NO DATA", "signal": None, "option_type": None, "trend": None, "reason": None, "bars": 0,
           "candle_time": None, "stale": False, "confluence": []}
    rows = _closed_candles(candles, now)
    out["bars"] = len(rows)
    if len(rows) < FIB_MIN_BARS:
        out["reason"] = f"only {len(rows)} closed five-minute candles (need {FIB_MIN_BARS})" if rows else "no candles"
        return out
    N = len(rows)
    last_start = _naive_ts(rows[-1]["date"])
    out["candle_time"] = f"{last_start:%d %b %H:%M}"
    last = float(rows[-1]["close"])
    out["last"] = last
    stale = (_naive_ts(now) - last_start).total_seconds() > MOM_STALE_MIN * 60

    chosen = _fib_state(rows)
    if chosen["status"] != "CONFIRMED":
        # a reversal that fired 1-2 candles ago may already have run to a new extreme: look at the state as of those candles
        for back in range(1, FIB_ACTIVE_BARS):
            m = N - back
            if m < FIB_MIN_BARS:
                break
            st = _fib_state(rows[:m])
            if st["status"] != "CONFIRMED" or N - 1 - st["k"] >= FIB_ACTIVE_BARS:
                continue
            up, l50, tol = st["trend"] == "UP", st["fib_50"], st["tol"]
            later = rows[st["k"] + 1:]
            broke = any((float(r["close"]) < l50 - tol) if up else (float(r["close"]) > l50 + tol) for r in later) \
                or any((float(r["low"]) < st["fib_max"]) if up else (float(r["high"]) > st["fib_max"]) for r in later)
            if not broke:
                chosen = st
                break
    status = chosen["status"]
    if status == "CONFIRMED":
        bars_since = N - 1 - chosen["k"]
        status = "REVERSAL" if bars_since < FIB_ACTIVE_BARS else "EXPIRED"
        chosen = dict(chosen, bars_since=bars_since)
    out.update({key: chosen[key] for key in ("trend", "support", "resistance", "leg_start", "leg_end", "leg_pts", "fib_382",
                                              "fib_50", "fib_618", "tol", "depth", "reason") if key in chosen})
    out["status"] = status
    if "fib_50" in out:
        out["dist_to_50_pct"] = (last - out["fib_50"]) / last * 100

    def hhmm(i):
        return f"{_naive_ts(rows[i]['date']):%H:%M}"

    if "touch_i" in chosen:
        out["touch_time"] = hhmm(chosen["touch_i"])
    if status in ("REVERSAL", "EXPIRED"):
        k = chosen["k"]
        out["reversal_time"] = hhmm(k)                                               # candle start
        out["signal_time"] = f"{_naive_ts(rows[k]['date']) + pd.Timedelta(minutes=5):%H:%M}"   # candle close = when it was known
        out["bars_since"] = chosen["bars_since"]
        out["reason"] = (f"{chosen['trend']} leg, pullback held 0.50 ({chosen['fib_50']:,.1f}); reversal candle {out['reversal_time']}"
                         f" closed {'above' if chosen['trend'] == 'UP' else 'below'} it, {chosen['bars_since']} candle(s) ago")
    if status == "REVERSAL":
        out["signal"] = "BULLISH" if chosen["trend"] == "UP" else "BEARISH"
        out["option_type"] = _FIB_OPT[out["signal"]]
    if levels and "fib_50" in out:
        for name, px in levels.items():
            if not _num(px) or px <= 0:
                continue
            for where, ref in (("0.50 level", out["fib_50"]), ("swing support/resistance", out["leg_start"]),
                               ("swing support/resistance", out["leg_end"])):
                gap = abs(px - ref) / ref * 100
                if gap <= FIB_CONFLUENCE_PCT:
                    out["confluence"].append({"name": name, "price": float(px), "near": where, "gap_pct": round(gap, 3)})
                    break
    if stale:
        out.update(stale=True, signal=None, option_type=None, status="STALE",
                   reason=f"last closed candle is {out['candle_time']} (market closed or feed delayed)")
    return out


def fib_call_plan(fib, chain, atm):
    """The ATM option on the reversal's side with its ONE-lot plan; None unless a REVERSAL is active."""
    if not fib or fib.get("status") != "REVERSAL" or not fib.get("option_type") or chain is None or chain.empty:
        return None
    row = _opt_row(chain, fib["option_type"], atm)
    if row is None or not _num(row.get("ltp")) or float(row["ltp"]) <= 0:
        return None
    plan = lot_plan(row["ltp"], row["lot"])
    plan.update(symbol=row["symbol"], strike=float(row["strike"]), type=fib["option_type"], moneyness=row["moneyness"],
                direction=fib["signal"], basis=f"Fibonacci 0.50 reversal ({fib['trend']} leg)")
    return plan


# ----------------------------------------------------------------------------------------------- Delta / Gamma rising alert (added in 2.2)
# A strike whose |delta| AND gamma are both climbing is one the market is moving into: the option is becoming more responsive
# (for an OTM strike that is spot approaching it; an ITM strike has rising delta but falling gamma, so it never alerts).
# Greeks come from add_option_metrics() (Black-Scholes on the bid/ask mid), and are compared with the same strike's snapshot
# from GREEK_REF_MIN_AGE_S or more ago. CE rising = bullish side, PE rising = bearish side (|delta| is used for puts).
GREEK_REF_MIN_AGE_S = 300     # compare with the latest snapshot at least this old (5 minutes)
GREEK_DELTA_RISE = 0.03       # |delta| must have risen by at least this much (absolute)
GREEK_GAMMA_RISE_PCT = 10.0   # gamma must have risen by at least this %
GREEK_STRIKES = 6             # only ATM +/- this many strikes are watched
GREEK_MIN_PREMIUM = 10.0      # rupees: cheaper options give huge % Greek changes from tiny prices, not from the market
GREEK_MAX_SPREAD_PCT = 3.0    # wider bid-ask than this = not tradable, so no alert
GREEK_DELTA_BAND = (0.15, 0.80)   # |delta| must sit here now (skips lottery tickets and deep ITM)
GREEK_COOLDOWN_S = 900        # one notification per contract per 15 minutes (it stays in the list while it qualifies)


class GreekAlertTracker:
    """Keeps (time, |delta|, gamma, premium, spot) snapshots per contract and raises alerts for strikes whose delta and
    gamma are both rising. Held in st.session_state by the caller. Analysis only: nothing here places an order."""

    def __init__(self, max_age_s=1800):
        self.snaps = {}
        self.last_alert = {}      # token -> time of the last notification
        self.history = []         # every alert that was notified
        self.max_age_s = max_age_s

    def record(self, metrics, spot, now=None):
        """`metrics` = add_option_metrics(...) output (needs token, ltp, delta, gamma). One snapshot per contract per 20 s."""
        now = time.time() if now is None else now
        for _, r in metrics.iterrows():
            d, g, p = r.get("delta"), r.get("gamma"), r.get("ltp")
            if not (_num(d) and _num(g) and _num(p)) or "token" not in r:
                continue
            rows = self.snaps.setdefault(int(r["token"]), [])
            if not rows or now - rows[-1][0] >= 20:
                rows.append((now, abs(float(d)), float(g), float(p), float(spot)))
            while rows and now - rows[0][0] > self.max_age_s:
                rows.pop(0)

    def _ref(self, token, now):
        best = None
        for snap in self.snaps.get(int(token), []):
            if now - snap[0] >= GREEK_REF_MIN_AGE_S:
                best = snap
        return best

    def scan(self, metrics, spot, now, index, atm, step, expiry=None, mom=None):
        """Strikes whose |delta| and gamma are both rising, strongest delta rise first. Each alert carries 'is_new'
        (True once per cooldown: this is the one to notify) and a ONE-lot plan. Call record() first."""
        found = []
        if metrics is None or metrics.empty or not _is_positive_number(spot):
            return found
        for _, r in metrics.iterrows():
            if abs(float(r["strike"]) - atm) > GREEK_STRIKES * step + 1e-9 or "token" not in r:
                continue
            d, g, p, spread = r.get("delta"), r.get("gamma"), r.get("ltp"), r.get("spread_pct")
            if not (_num(d) and _num(g) and _num(p) and _num(spread)):
                continue
            d_now, g_now, p_now = abs(float(d)), float(g), float(p)
            if p_now < GREEK_MIN_PREMIUM or spread > GREEK_MAX_SPREAD_PCT or not (GREEK_DELTA_BAND[0] <= d_now <= GREEK_DELTA_BAND[1]):
                continue
            ref = self._ref(r["token"], now)
            if ref is None or ref[2] <= 0:
                continue
            d_chg, g_chg = d_now - ref[1], (g_now / ref[2] - 1) * 100
            if d_chg < GREEK_DELTA_RISE or g_chg < GREEK_GAMMA_RISE_PCT:
                continue
            direction = "BULLISH" if r["type"] == "CE" else "BEARISH"
            token = int(r["token"])
            plan = lot_plan(p_now, r.get("lot"))
            minutes = (now - ref[0]) / 60
            alert = {
                "id": f"G-{index}-{r['symbol']}-{dt.datetime.fromtimestamp(now, IST):%H%M%S}",
                "time": f"{dt.datetime.fromtimestamp(now, IST):%H:%M:%S}", "index": index,
                "expiry": None if expiry is None else str(expiry), "symbol": r["symbol"], "strike": float(r["strike"]),
                "type": r["type"], "moneyness": r.get("moneyness"), "direction": direction,
                "delta": float(d), "delta_ref": ref[1], "delta_change": d_chg,
                "gamma": g_now, "gamma_ref": ref[2], "gamma_change_pct": g_chg, "minutes": minutes,
                "ltp": p_now, "premium_change_pct": _pct(p_now, ref[3]), "spot_change_pct": _pct(float(spot), ref[4]),
                "momentum_agrees": None if not mom or mom.get("direction") not in ("BULLISH", "BEARISH") else mom["direction"] == direction,
                "is_new": now - self.last_alert.get(token, 0.0) >= GREEK_COOLDOWN_S, "plan": plan,
                "why": (f"{index} {float(r['strike']):,.0f} {r['type']}: |delta| {ref[1]:.2f} -> {d_now:.2f} (+{d_chg:.2f}), "
                        f"gamma +{g_chg:.0f}% in {minutes:.0f} min, premium {p_now:,.2f}; 1 lot costs {plan['cost_1lot']:,.0f}"),
            }
            found.append(alert)
        found.sort(key=lambda a: a["delta_change"], reverse=True)
        for a in found:
            if a["is_new"]:
                tok = int(metrics.loc[metrics["symbol"] == a["symbol"], "token"].iloc[0])
                self.last_alert[tok] = now
                self.history.append(a)
        self.history = self.history[-200:]
        return found


# ----------------------------------------------------------------------------------------------- module contract
MODULE_VERSION = "2.5.0"
PAPER_ONLY = True
ORDER_EXECUTION_ENABLED = False

def module_health():
    """Static capability/operating-mode report for the host dashboard."""
    return {"version": MODULE_VERSION, "paper_only": PAPER_ONLY,
            "order_execution_enabled": ORDER_EXECUTION_ENABLED,
            "analytics": ["full_expiry_pcr", "max_pain", "oi_concentration", "data_quality",
                          "model_iv_greeks", "paper_performance",
                          "fib50_reversal", "greek_alerts", "one_lot_plan", "intraday_levels",
                          "futures_buildup", "intraday_oi_history", "india_vix", "quote_extras"]}
