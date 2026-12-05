"""
Option-chain analysis for NIFTY and SENSEX from Kite Connect data.

Data used (all from Kite):
  kite.instruments("NFO"/"BFO")        -> contracts, strikes, expiries, lot sizes
  kite.quote([...])                    -> LTP, OI, volume, previous close (ONE call for the whole window)
  kite.historical_data(..., oi=True)   -> previous-day closing OI (cached once per day per contract)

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
    today = today or dt.date.today()
    return sorted(e for e in contracts["expiry"].unique() if e >= today)[:limit]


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
def fetch_quotes(kite, exchange, symbols, extra_keys=(), chunk=400):
    """One kite.quote() call for the whole window (Kite allows ~1 quote call per second).
    extra_keys (e.g. the index spot key) ride along in the same call."""
    out = {}
    keys = list(extra_keys) + [f"{exchange}:{s}" for s in symbols]
    for i in range(0, len(keys), chunk):
        out.update(kite.quote(keys[i:i + chunk]))
    return out


def parse_spot(quotes, index):
    q = quotes.get(INDEX_CONFIG[index]["spot_key"], {})
    ltp = q.get("last_price")
    prev = (q.get("ohlc") or {}).get("close")
    return {"ltp": ltp, "prev_close": prev, "change_pct": (ltp / prev - 1) * 100 if ltp and prev else None,
            "token": q.get("instrument_token")}


def fetch_spot(kite, index):
    return parse_spot(fetch_quotes(kite, INDEX_CONFIG[index]["exchange"], [], [INDEX_CONFIG[index]["spot_key"]]), index)


def fetch_prev_oi(kite, tokens, cache, today=None, pause=0.36):
    """Previous trading day's closing OI per token, cached in `cache` ({(date, token): oi or None}).
    Kite allows ~3 historical calls/second, so new tokens are fetched with a pause."""
    today = today or dt.date.today()
    last_call = 0.0
    for tok in tokens:
        key = (today, int(tok))
        if key in cache:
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
            cache[key] = None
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

    def reference(self, token, now=None, min_age_s=600):
        """Most recent snapshot at least `min_age_s` old; else None (not enough history yet)."""
        now = time.time() if now is None else now
        best = None
        for ts, ltp, oi in self.data.get(int(token), []):
            if now - ts >= min_age_s:
                best = (ts, ltp, oi)
        return best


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
        rows.append({
            "strike": float(c["strike"]), "type": c["instrument_type"], "symbol": c["tradingsymbol"],
            "token": int(c["instrument_token"]), "lot": int(c.get("lot_size") or 0),
            "ltp": ltp, "oi": oi, "volume": q.get("volume"),
            "price_chg_pct": price_chg, "base_oi": base_oi, "oi_chg": oi_chg, "oi_chg_pct": oi_chg_pct,
            "buildup": classify_buildup(price_chg, oi_chg_pct),
            "i_price_chg_pct": i_price, "i_oi_chg_pct": i_oi_pct,
            "i_oi_chg": (oi - ref[2]) if ref and oi is not None and ref[2] is not None else None,
            "i_buildup": classify_buildup(i_price, i_oi_pct),
            "moneyness": moneyness(float(c["strike"]), c["instrument_type"], atm, all_strikes),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- analysis
def pcr(chain):
    ce = chain.loc[chain["type"] == "CE", "oi"].fillna(0).sum()
    pe = chain.loc[chain["type"] == "PE", "oi"].fillna(0).sum()
    return (pe / ce) if ce else None


def max_pain(chain):
    strikes = sorted(chain["strike"].unique())
    ce = chain[chain["type"] == "CE"].set_index("strike")["oi"].fillna(0)
    pe = chain[chain["type"] == "PE"].set_index("strike")["oi"].fillna(0)
    if not strikes:
        return None
    best, best_pain = None, None
    for k in strikes:
        pain = float(sum(max(k - s, 0) * o for s, o in ce.items()) + sum(max(s - k, 0) * o for s, o in pe.items()))
        if best_pain is None or pain < best_pain:
            best, best_pain = k, pain
    return best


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


def analyze(chain, spot, spot_change_pct, atm, step):
    """Headline view + paper-trade ideas. Returns a dict."""
    day_score, day_n = bias_score(chain, atm, step, "buildup", "oi_chg")
    int_score, int_n = bias_score(chain, atm, step, "i_buildup", "i_oi_chg")
    score = int_score if int_score is not None else day_score
    basis = "intraday (last ~10+ min)" if int_score is not None else "vs previous day"
    p = pcr(chain)
    sup, res = oi_walls(chain, spot)
    mp = max_pain(chain)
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
            "support": sup, "resistance": res, "ideas": ideas,
            "oi_total_ce": float(chain.loc[chain["type"] == "CE", "oi"].fillna(0).sum()),
            "oi_total_pe": float(chain.loc[chain["type"] == "PE", "oi"].fillna(0).sum())}


def wide_view(chain):
    """Classic option-chain layout: CE columns | strike | PE columns."""
    cols = ["ltp", "oi", "oi_chg", "price_chg_pct", "buildup", "i_buildup", "moneyness", "volume"]
    ce = chain[chain["type"] == "CE"].set_index("strike")[cols].add_prefix("CE ")
    pe = chain[chain["type"] == "PE"].set_index("strike")[cols].add_prefix("PE ")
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
    wall = view.get("resistance") if bull else view.get("support")
    if wall is None:
        add("Room to run", True, "no OI wall in range")
    else:
        room = ((wall - spot) if bull else (spot - wall)) / spot * 100
        add("Room to run", room >= MIN_ROOM_PCT, f"{room:.2f}% to the {wall:,.0f} OI wall (needs {MIN_ROOM_PCT:.2f}%)")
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

    def __init__(self, path=None):
        self.path = path
        self.signals = []
        self._pending = {}           # index -> (direction, first_seen_ts)
        self._last_call_ts = {}      # index -> ts
        self.last_research = {}      # index -> latest research() result (for the screen)
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.signals = json.load(f)
            except Exception:
                self.signals = []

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
    def maybe_issue(self, index, expiry, view, chain, spot, atm, step, now, mom=None, peer_dir=None):
        """Returns the new call dict, or None. Call after analyze(). `mom` is momentum_view() of the index and
        `peer_dir` the momentum direction of the other index. A call needs the whole research() to pass."""
        ts = now.timestamp()
        res = research(view, chain, spot, atm, mom, peer_dir)
        self.last_research[index] = dict(res, time=f"{now:%H:%M:%S}")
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
            "spot_invalid": round(_index_invalidation(direction, spot, view.get("support"), view.get("resistance")), 2),
            "basis": view["basis"], "strength": view["strength"], "mom_roc": round(float(roc), 2),
            "score": None if view["score"] is None else round(float(view["score"]), 2),
            "why": (f"Momentum {'up' if direction == 'BULLISH' else 'down'} {roc:+.2f}% in 15 min, "
                    f"{res['ok']}/{res['total']} checks passed; OI range {view.get('support') or 0:,.0f}-{view.get('resistance') or 0:,.0f}"),
            "checks": res["checks"],
            "checks_txt": " | ".join(f"{'OK' if c['ok'] else 'NO'} {c['label']}: {c['detail']}" for c in res["checks"]),
            "status": "OPEN", "t1_hit": False, "sl_now": round(entry - r_amt, 2),
            "high": entry, "last_ltp": entry, "exit_price": None, "exit_time": None, "pnl_per_lot": None,
        }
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
            sig["pnl_per_lot"] = round((float(price) - sig["entry"]) * sig["lot"], 0)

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
