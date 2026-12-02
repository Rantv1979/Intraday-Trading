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

Everything here is analysis for PAPER trading. Nothing in this module sends an order.
"""
import datetime as dt
import time

import pandas as pd

INDEX_CONFIG = {
    "NIFTY": {"exchange": "NFO", "name": "NIFTY", "spot_key": "NSE:NIFTY 50", "step": 50},
    "SENSEX": {"exchange": "BFO", "name": "SENSEX", "spot_key": "BSE:SENSEX", "step": 100},
}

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
    return {"ltp": ltp, "prev_close": prev, "change_pct": (ltp / prev - 1) * 100 if ltp and prev else None}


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
