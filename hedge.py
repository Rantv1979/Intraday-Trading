"""
Index-option hedge structures for NIFTY / SENSEX / BANKNIFTY, built from the live option chain.
PAPER / analysis only: nothing here sends an order.

Structures (all priced at LTP, one lot each; the caller scales by lots):
  Protective      BUY PE (long exposure) or BUY CE (short exposure)
  Collar          protective leg + SELL the opposite option at the OI wall (cuts the cost, caps the gain)
  Debit spread    BUY ATM + SELL the OI-wall strike (cheaper protection that stops paying beyond the wall)
  Credit spread   SELL at the OI wall + BUY further out: the defined-risk version of a naked short option
  Calendar        SELL near-expiry + BUY next-expiry option at one strike (theta / range play, NOT crash protection)

Sizing: the capital is the most you accept to lose on the hedge position.
  risk per lot = max loss of the structure on its own when that is finite, else the worst case of the structure
  combined with 1 lot of index exposure. lots = floor(capital / risk per lot).
Margin for sold options is NOT computed here; check it with your broker.
"""
import datetime as dt
import math

import pandas as pd

RISK_FREE = 0.065
GRID_PCT = 0.10          # payoff is evaluated from -10% to +10% of spot
MOVES_PCT = (-3, -2, -1, 0, 1, 2, 3)


# ----------------------------------------------------------------------------------------------- pricing
def move_label(m):
    return "0%" if m == 0 else f"{m:+d}%"


def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def intrinsic(opt_type, strike, spot):
    return max(spot - strike, 0.0) if opt_type == "CE" else max(strike - spot, 0.0)


def bs_price(spot, strike, t, vol, opt_type, r=RISK_FREE):
    """Black-Scholes price. t in years. Falls back to intrinsic value when t or vol is not positive."""
    if t <= 0 or vol <= 0 or spot <= 0 or strike <= 0:
        return intrinsic(opt_type, strike, spot)
    sd = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r + 0.5 * vol * vol) * t) / sd
    d2 = d1 - sd
    if opt_type == "CE":
        return spot * _ncdf(d1) - strike * math.exp(-r * t) * _ncdf(d2)
    return strike * math.exp(-r * t) * _ncdf(-d2) - spot * _ncdf(-d1)


def implied_vol(price, spot, strike, t, opt_type, r=RISK_FREE):
    """Implied volatility by bisection, or None when the price is outside what Black-Scholes can produce."""
    if price is None or price <= 0 or t <= 0:
        return None
    lo, hi = 0.01, 3.0
    if price < bs_price(spot, strike, t, lo, opt_type, r) or price > bs_price(spot, strike, t, hi, opt_type, r):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(spot, strike, t, mid, opt_type, r) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def years_to(expiry, now):
    """Years from `now` to 15:30 IST on the expiry date (never negative)."""
    end = dt.datetime.combine(expiry, dt.time(15, 30), tzinfo=now.tzinfo)
    return max((end - now).total_seconds(), 0.0) / (365.0 * 86400.0)


# ----------------------------------------------------------------------------------------------- legs and payoff
def _sign(leg):
    return 1 if leg["action"] == "BUY" else -1


def net_debit(legs):
    """Per unit: positive = you pay, negative = you receive."""
    return sum(_sign(l) * l["premium"] for l in legs)


def expiry_pnl(legs, spot_at_expiry, lot):
    """P&L per lot at expiry for a structure whose legs all expire together."""
    value = sum(_sign(l) * intrinsic(l["type"], l["strike"], spot_at_expiry) for l in legs)
    return (value - net_debit(legs)) * lot


def _grid(spot, n=81):
    lo, hi = spot * (1 - GRID_PCT), spot * (1 + GRID_PCT)
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]


def _label(legs):
    return " + ".join(f"{l['action']} {l['strike']:.0f} {l['type']}" for l in legs)


def _find(chain, opt_type, strike):
    r = chain[(chain["type"] == opt_type) & (chain["strike"] == strike)]
    if r.empty or not r.iloc[0]["ltp"]:
        return None
    return r.iloc[0]


def _leg(action, row):
    return {"action": action, "type": row["type"], "strike": float(row["strike"]), "premium": float(row["ltp"]),
            "symbol": row["symbol"]}


# ----------------------------------------------------------------------------------------------- analysis of one structure
def analyse(name, legs, spot, lot, exposure, capital, note=""):
    """exposure: 'long', 'short' or None. Returns one table row (dict) plus the payoff function used for scenarios."""
    nd = net_debit(legs)
    grid = _grid(spot)
    alone = [expiry_pnl(legs, s, lot) for s in grid]
    unlimited = (alone[-1] - alone[-2] < -1e-6) or (alone[0] - alone[1] < -1e-6)   # loss still growing at either end of the grid
    max_loss_alone = None if unlimited else -min(alone)
    combined_worst = None
    if exposure:
        d = 1 if exposure == "long" else -1
        combined = [alone[i] + d * (grid[i] - spot) * lot for i in range(len(grid))]
        combined_worst = -min(combined)
    if max_loss_alone is not None and max_loss_alone > 0:
        risk, basis = max_loss_alone, "hedge max loss"
    elif combined_worst is not None:
        risk, basis = combined_worst, "worst case with 1 lot exposure"
    else:
        risk, basis = None, "unlimited alone: choose an exposure"
    lots = int(capital // risk) if risk and risk > 0 else 0
    row = {
        "Structure": name, "Legs": _label(legs),
        "Net premium / lot": round(nd * lot, 0),
        "Max loss / lot (alone)": "unlimited" if unlimited else round(max_loss_alone, 0),
        "Worst case with 1 lot exposure": None if combined_worst is None else round(combined_worst, 0),
        "Risk basis": basis, "Lots in capital": lots,
        "Capital at risk": None if not risk else round(lots * risk, 0), "Note": note, "_legs": legs,
    }
    return row, (lambda s, _l=legs, _lot=lot: expiry_pnl(_l, s, _lot))


# ----------------------------------------------------------------------------------------------- build the structures
def _wall_strike(chain, opt_type, target, atm, step, side):
    """The OI wall if it is at least one strike away from ATM on the right side, else three strikes from ATM."""
    far = atm - 3 * step if side == "down" else atm + 3 * step
    if target is None:
        return far
    ok = target <= atm - step if side == "down" else target >= atm + step
    return float(target) if ok else far


def build_structures(chain, spot, atm, step, support, resistance, view_direction, exposure, capital):
    """Returns (rows, payoffs) where rows is a list of table dicts and payoffs maps structure name -> pnl function."""
    lot = int(chain["lot"].iloc[0])
    rows, payoffs = [], {}

    def add(name, legs, note=""):
        if any(l is None for l in legs) or not legs:
            return
        row, fn = analyse(name, legs, spot, lot, exposure, capital, note)
        rows.append(row)
        payoffs[name] = fn

    dn = _wall_strike(chain, "PE", support, atm, step, "down")       # support side strike (below ATM)
    up = _wall_strike(chain, "CE", resistance, atm, step, "up")      # resistance side strike (above ATM)
    L = lambda a, t, k: (_leg(a, _find(chain, t, k)) if _find(chain, t, k) is not None else None)

    if exposure in (None, "long"):
        add("Protective PE (ATM)", [L("BUY", "PE", atm)], "full protection from spot, highest cost")
        add("Protective PE (at support wall)", [L("BUY", "PE", dn)], "cheaper, protects only below the wall")
        add("Collar (PE support + CE resistance)", [L("BUY", "PE", dn), L("SELL", "CE", up)],
            "low cost, gain capped at the resistance wall; sold CE needs margin")
        add("Put debit spread (ATM / support)", [L("BUY", "PE", atm), L("SELL", "PE", dn)],
            "cheaper than ATM PE, stops paying beyond the support strike")
    if exposure in (None, "short"):
        add("Protective CE (ATM)", [L("BUY", "CE", atm)], "full protection from spot, highest cost")
        add("Protective CE (at resistance wall)", [L("BUY", "CE", up)], "cheaper, protects only above the wall")
        add("Collar (CE resistance + PE support)", [L("BUY", "CE", up), L("SELL", "PE", dn)],
            "low cost, gain capped at the support wall; sold PE needs margin")
        add("Call debit spread (ATM / resistance)", [L("BUY", "CE", atm), L("SELL", "CE", up)],
            "cheaper than ATM CE, stops paying beyond the resistance strike")
    if view_direction in ("BEARISH", "NEUTRAL / RANGE", None):
        add("Bear call spread (credit)", [L("SELL", "CE", up), L("BUY", "CE", up + 2 * step)],
            "defined-risk version of SHORT CE; profits if the index stays below the resistance wall")
    if view_direction in ("BULLISH", "NEUTRAL / RANGE", None):
        add("Bull put spread (credit)", [L("SELL", "PE", dn), L("BUY", "PE", dn - 2 * step)],
            "defined-risk version of SHORT PE; profits if the index stays above the support wall")
    return rows, payoffs


def scenario_table(payoffs, spot, exposure, lot, moves=MOVES_PCT):
    """P&L per lot at expiry for index moves. With an exposure it is the hedge PLUS 1 lot of that exposure."""
    d = 0 if not exposure else (1 if exposure == "long" else -1)
    out = []
    for name, fn in payoffs.items():
        r = {"Structure": name}
        for m in moves:
            s = spot * (1 + m / 100.0)
            r[move_label(m)] = round(fn(s) + d * (s - spot) * lot, 0)
        out.append(r)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------------------- calendar spread
def calendar_spread(opt_type, strike, near_premium, far_premium, spot, t_near, t_far, lot, capital):
    """SELL the near-expiry and BUY the next-expiry option at one strike.
    Returns a dict (or None when the prices cannot be valued). Payoff at the NEAR expiry is a Black-Scholes ESTIMATE:
    the far leg is revalued with its own implied volatility held constant; the near leg is worth its intrinsic value."""
    if not near_premium or not far_premium or t_far <= t_near:
        return None
    debit = far_premium - near_premium
    iv_far = implied_vol(far_premium, spot, strike, t_far, opt_type)
    iv_near = implied_vol(near_premium, spot, strike, t_near, opt_type)
    if iv_far is None:
        return None

    def pnl(s):
        far_val = bs_price(s, strike, t_far - t_near, iv_far, opt_type)
        return (far_val - intrinsic(opt_type, strike, s) - debit) * lot

    scen = {move_label(m): round(pnl(spot * (1 + m / 100.0)), 0) for m in MOVES_PCT}
    risk = max(debit * lot, 0.0)
    return {
        "type": opt_type, "strike": strike, "debit_per_lot": round(debit * lot, 0), "debit": round(debit, 2),
        "iv_near": None if iv_near is None else round(iv_near * 100, 1), "iv_far": round(iv_far * 100, 1),
        "lots": int(capital // risk) if risk > 0 else 0, "max_loss_per_lot": round(risk, 0),
        "scenarios": scen, "pnl": pnl,
    }


# ----------------------------------------------------------------------------------------------- one simple recommendation
HEDGE_KINDS = ("Protective", "Collar", "Put debit", "Call debit")     # structures that actually protect an exposure


def recommend(rows, payoffs, spot, lot, exposure, amount, budget):
    """Pick ONE hedge for an index exposure of `amount` rupees (long or short) within `budget` rupees.
    Rule: size = exposure / lot value (rounded, at least 1 lot); among the hedges whose cost fits the budget choose the one
    with the smallest worst-case loss over a +/-10% index move; also report the cheapest one as an alternative.
    status: ok | too_small (exposure is under half a lot) | over_budget | no_exposure."""
    notional = spot * lot
    res = {"notional": notional, "lots_needed": (amount / notional) if notional else 0.0, "hedge_lots": 0, "coverage": None}
    if exposure not in ("long", "short") or not amount or amount <= 0 or not rows:
        res["status"] = "no_exposure"
        return res
    d = 1 if exposure == "long" else -1
    lots_needed = res["lots_needed"]
    hedge_lots = 0 if lots_needed < 0.5 else max(1, int(round(lots_needed)))
    info_lots = hedge_lots or 1
    grid = _grid(spot)
    cands = [r for r in rows if r["Structure"].startswith(HEDGE_KINDS)]
    evaluated = []
    for r in cands:
        fn = payoffs[r["Structure"]]
        pnl = [d * (s - spot) / spot * amount + info_lots * fn(s) for s in grid]
        evaluated.append({"row": r, "cost": r["Net premium / lot"] * info_lots, "worst": -min(pnl)})
    res.update({"hedge_lots": hedge_lots, "coverage": info_lots * notional / amount, "candidates": len(evaluated)})
    if not evaluated:
        res["status"] = "no_exposure"
        return res
    if not hedge_lots:
        res["status"] = "too_small"
        prot = [e for e in evaluated if e["row"]["Structure"].startswith("Protective")]
        res["one_lot_cost"] = min((e["cost"] for e in prot), default=None)
        return res
    afford = [e for e in evaluated if e["cost"] <= budget]
    if not afford:
        res["status"] = "over_budget"
        res["cheapest_cost"] = min(e["cost"] for e in evaluated)
        return res
    best = min(afford, key=lambda e: (e["worst"], e["cost"]))
    cheap = min((e for e in afford if e is not best), key=lambda e: (e["cost"], e["worst"]), default=None)
    fn = payoffs[best["row"]["Structure"]]
    scen = {"Without hedge": {}, "With hedge": {}}
    for m in MOVES_PCT:
        base = d * m / 100.0 * amount
        scen["Without hedge"][move_label(m)] = round(base, 0)
        scen["With hedge"][move_label(m)] = round(base + hedge_lots * fn(spot * (1 + m / 100.0)), 0)
    name = best["row"]["Structure"]
    res.update({
        "status": "ok", "name": name, "legs": best["row"]["Legs"],
        "kind": "protective" if name.startswith("Protective") else "collar" if name.startswith("Collar") else "spread",
        "cost": round(best["cost"], 0), "cost_pct": best["cost"] / amount * 100, "worst_hedged": round(best["worst"], 0),
        "worst_unhedged": round(amount * GRID_PCT, 0), "scenarios": pd.DataFrame(scen).T,
        "alt": None if cheap is None else {"name": cheap["row"]["Structure"], "legs": cheap["row"]["Legs"],
                                           "cost": round(cheap["cost"], 0), "worst": round(cheap["worst"], 0)},
    })
    return res


# ----------------------------------------------------------------------------------------------- strikes, margin hints, adjustments
def wall_strikes(chain, spot, atm, step, support, resistance):
    """(support-side strike, resistance-side strike) used by the structures and the calendar rows."""
    return (_wall_strike(chain, "PE", support, atm, step, "down"), _wall_strike(chain, "CE", resistance, atm, step, "up"))


# Margin in plain words (no numbers: the exchange margin changes daily; exact figures come from the broker's margin API)
MARGIN_HINT = {
    "Protection": "None: you only pay the premium",
    "Debit spread": "Low: the sold leg is covered by the bought leg",
    "Collar": "Needed for the sold leg (no cover from the bought leg of the other side)",
    "Credit spread": "Reduced: about the spread width, far less than a naked short",
    "Calendar": "Reduced: the far-month long leg covers the near-month short leg",
}


def kind_of(name):
    if name.startswith("Protective"):
        return "Protection"
    if name.startswith("Collar"):
        return "Collar"
    if name.startswith(("Put debit", "Call debit")):
        return "Debit spread"
    if name.startswith(("Bear call", "Bull put")):
        return "Credit spread"
    return "Calendar"


ROLL_NOTE = "Roll to the next expiry when 1 day or less is left."


def adjustment(name, legs, spot, strike=None):
    """When to adjust, with index levels. Rules of thumb for paper analysis, not exchange rules."""
    f = lambda x: f"{x:,.0f}"
    kind = kind_of(name)
    buys = [l for l in legs if l.get("action") == "BUY"]
    sells = [l for l in legs if l.get("action") == "SELL"]
    if kind == "Protection":
        k, ty = legs[0]["strike"], legs[0]["type"]
        if ty == "PE":
            return (f"Index >= {f(k * 1.015)}: protection is too far below, roll the put up to the new ATM. "
                    f"Index <= {f(k * 0.98)}: book the put profit or roll it down. {ROLL_NOTE}")
        return (f"Index <= {f(k * 0.985)}: protection is too far above, roll the call down to the new ATM. "
                f"Index >= {f(k * 1.02)}: book the call profit or roll it up. {ROLL_NOTE}")
    if kind == "Collar":
        b, s_ = buys[0], sells[0]
        if b["type"] == "PE":
            return (f"Index >= {f(s_['strike'] * 0.995)}: the sold call is near the money, buy it back or roll it up. "
                    f"Index <= {f(b['strike'])}: the put is in profit, book it or roll down. {ROLL_NOTE}")
        return (f"Index <= {f(s_['strike'] * 1.005)}: the sold put is near the money, buy it back or roll it down. "
                f"Index >= {f(b['strike'])}: the call is in profit, book it or roll up. {ROLL_NOTE}")
    if kind == "Debit spread":
        b, s_ = buys[0], sells[0]
        if b["type"] == "PE":
            return (f"Index <= {f(s_['strike'])}: maximum profit reached, close or roll down. "
                    f"Index >= {f(b['strike'] * 1.015)}: roll the spread up. {ROLL_NOTE}")
        return (f"Index >= {f(s_['strike'])}: maximum profit reached, close or roll up. "
                f"Index <= {f(b['strike'] * 0.985)}: roll the spread down. {ROLL_NOTE}")
    if kind == "Credit spread":
        s_ = sells[0]
        if s_["type"] == "CE":
            return (f"Index >= {f(s_['strike'] * 0.997)}: loss is growing, close or roll up and out. "
                    f"Book profit when about 60% of the credit has decayed. {ROLL_NOTE}")
        return (f"Index <= {f(s_['strike'] * 1.003)}: loss is growing, close or roll down and out. "
                f"Book profit when about 60% of the credit has decayed. {ROLL_NOTE}")
    k = strike if strike is not None else legs[0]["strike"]
    return (f"Index outside {f(k * 0.99)} to {f(k * 1.01)}: move the calendar to the new ATM strike or close it. "
            f"Near expiry 1 day or less: close it or sell the next near-expiry option against the long leg.")


# ----------------------------------------------------------------------------------------------- calendar: recommendation and exit date
def calendar_exit_by(near_expiry, today):
    """Last day to close a calendar spread: the weekday before the NEAR expiry (never earlier than today).
    Exchange holidays are not known here, so treat it as a rule of thumb."""
    d = near_expiry - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return max(d, today)


def recommend_calendar(cands, budget):
    """cands: list of {'name','type','strike','near_expiry','far_expiry','cal'} where cal comes from calendar_spread().
    Rule: only calendars whose debit fits the budget (at least 1 lot); rank by the average estimated P&L at -1%, 0% and +1%
    index moves divided by the money at risk (the debit). Returns {'status': ok|over_budget|none, 'best', 'alt', ...}."""
    cands = [c for c in cands if c.get("cal") and c["cal"]["max_loss_per_lot"] > 0]
    if not cands:
        return {"status": "none"}
    afford = [c for c in cands if c["cal"]["lots"] >= 1]
    if not afford:
        return {"status": "over_budget", "cheapest": min(c["cal"]["max_loss_per_lot"] for c in cands)}

    def score(c):
        sc = c["cal"]["scenarios"]
        return sum(sc[move_label(m)] for m in (-1, 0, 1)) / 3.0 / c["cal"]["max_loss_per_lot"]

    ranked = sorted(afford, key=score, reverse=True)
    return {"status": "ok", "best": ranked[0], "best_score": score(ranked[0]),
            "alt": ranked[1] if len(ranked) > 1 else None}
