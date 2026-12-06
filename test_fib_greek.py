"""
Standalone check of the Fibonacci 0.50 reversal and the Delta/Gamma rising alert in option_chain.py.
No Kite, no Streamlit: candles and option chains are synthetic, and every expected number below is worked out by hand
(or from the Black-Scholes formulas directly), not read back from the function under test.

Run:  python test_fib_greek.py
"""
import datetime as dt
import math

import pandas as pd

import option_chain as oc

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
PASS = []


def check(name, cond, detail=""):
    PASS.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    assert cond, name


# ---------------------------------------------------------------------------------------------- candle helpers
def mk(spec, start="2026-12-07 09:15", wick=2.0, mirror=None):
    """spec items: a close (open = previous close, wick added) or an explicit (open, high, low, close) tuple.
    mirror=M flips every price to M - price: an up move becomes a down move."""
    t0 = pd.Timestamp(start, tz="Asia/Kolkata")
    rows, prev = [], None
    for i, s in enumerate(spec):
        if isinstance(s, tuple):
            o, h, l, c = s
        else:
            c = s
            o = c if prev is None else prev
            h, l = max(o, c) + wick, min(o, c) - wick
        prev = c
        if mirror is not None:
            o, h, l, c = mirror - o, mirror - l, mirror - h, mirror - c
        rows.append({"date": t0 + pd.Timedelta(minutes=5 * i), "open": o, "high": h, "low": l, "close": c})
    return rows


def at(rows, extra_min=5):
    """'now' = start of the last candle + 5 min (it has just closed) by default."""
    return (rows[-1]["date"] + pd.Timedelta(minutes=extra_min)).to_pydatetime()


# Up leg 23998 (idx 8, low) -> 24303 (idx 18, high).  leg = 305, so
#   0.382 = 24303 - 0.382*305 = 24186.49    0.50 = 24150.50    0.618 = 24114.51    touch tolerance = 5% of 305 = 15.25
WARM = [24050, 24046, 24052, 24048, 24045, 24042]                       # idx 0-5
DOWN = [24030, 24012, 24000]                                            # idx 6-8  (idx 8 low = 23998)
RISE = [(24005, 24022, 24003, 24020), 24045, 24080, 24115, 24155, 24195, 24235, 24270, 24298]   # idx 9-17
TOP = [(24296, 24303, 24294, 24300)]                                    # idx 18  (high 24303)
PULL = [(24300, 24301, 24282, 24285), 24262, 24240, 24215, 24190]       # idx 19-23
LEG = WARM + DOWN + RISE + TOP + PULL
FIB50, FIB382, FIB618, LEGPTS = 24150.5, 24186.49, 24114.51, 305.0
REVERSAL_BAR = (24158, 24172, 24147, 24168)                             # touches 24147, closes 24168 above 0.50, bullish


def run_fib():
    print("\nFibonacci 0.50 reversal")

    # 1. bullish reversal
    rows = mk(LEG + [24158, REVERSAL_BAR])                              # idx 24: 24158 (low 24156 touches), idx 25: reversal bar
    v = oc.fib_reversal_view(rows, at(rows))
    print("   ->", {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v.items() if k in
                   ("status", "signal", "option_type", "trend", "support", "resistance", "fib_50", "depth", "reversal_time", "bars_since")})
    check("up leg: support = swing low 23998 / resistance = swing high 24303", v["support"] == 23998 and v["resistance"] == 24303)
    check("0.382 / 0.50 / 0.618 levels", abs(v["fib_382"] - FIB382) < 0.01 and abs(v["fib_50"] - FIB50) < 0.01 and abs(v["fib_618"] - FIB618) < 0.01,
          f"{v['fib_382']:.2f} / {v['fib_50']:.2f} / {v['fib_618']:.2f}")
    check("status REVERSAL, BULLISH, CE side", v["status"] == "REVERSAL" and v["signal"] == "BULLISH" and v["option_type"] == "CE")
    check("reversal candle is the 0.50 touch candle (11:20) with 0 candles since", v["reversal_time"] == "11:20" and v["bars_since"] == 0,
          f"{v['reversal_time']}, since={v['bars_since']}")
    check("signal time = candle close (11:25)", v["signal_time"] == "11:25")
    check("depth = (24303 - 24147) / 305", abs(v["depth"] - (24303 - 24147) / 305) < 1e-9, f"{v['depth']:.3f}")

    # 2. mirror image: bearish reversal at 0.50 of a down leg (prices flipped around 48300)
    rows_m = mk(LEG + [24158, REVERSAL_BAR], mirror=48300)
    vm = oc.fib_reversal_view(rows_m, at(rows_m))
    check("down leg mirror: BEARISH, PE side, fib50 mirrored", vm["status"] == "REVERSAL" and vm["signal"] == "BEARISH"
          and vm["option_type"] == "PE" and vm["trend"] == "DOWN" and abs(vm["fib_50"] - (48300 - FIB50)) < 0.01,
          f"fib50 {vm['fib_50']:.2f}")

    # 3. candle still forming is ignored (no repainting)
    forming = mk(LEG + [24158, REVERSAL_BAR, (24168, 24260, 24100, 24120)])
    vf = oc.fib_reversal_view(forming, at(forming, extra_min=2))
    check("forming candle is dropped", vf["bars"] == len(rows) and vf["status"] == "REVERSAL", f"bars={vf['bars']}")

    # 4. reversal that already ran to a new high is still reported while fresh (as-of look-back)
    run = mk(LEG + [24158, REVERSAL_BAR, (24168, 24230, 24166, 24225), (24225, 24320, 24222, 24315)])
    vr = oc.fib_reversal_view(run, at(run))
    check("ran to a new high 2 candles later: still REVERSAL, 2 candles since", vr["status"] == "REVERSAL" and vr["bars_since"] == 2,
          f"{vr['status']} since={vr.get('bars_since')}")
    check("...and its 0.50 is still the level that fired", abs(vr["fib_50"] - FIB50) < 0.01)

    # 5. reversal older than 15 minutes
    old = mk(LEG + [24158, REVERSAL_BAR, 24175, 24190, 24200, 24195])
    vo = oc.fib_reversal_view(old, at(old))
    check("4 candles later: EXPIRED, no signal", vo["status"] == "EXPIRED" and vo["signal"] is None, f"{vo['status']}")

    # 6. reversal that failed (a later close back through 0.50 minus tolerance: 24135.25)
    fail = mk(LEG + [24158, REVERSAL_BAR, (24166, 24168, 24120, 24125)])
    vx = oc.fib_reversal_view(fail, at(fail))
    check("close back below 0.50 - tolerance: FAILED, no signal", vx["status"] == "FAILED" and vx["signal"] is None, vx["status"])

    # 7. touched 0.50, closes against the trend: wait for the rejection candle
    touched = mk(LEG + [24158, (24158, 24160, 24149, 24152)])
    vt = oc.fib_reversal_view(touched, at(touched))
    check("touch without a rejecting candle: TOUCHED", vt["status"] == "TOUCHED" and vt["signal"] is None, vt["status"])

    # 8. pullback too deep: low 24098 -> (24303-24098)/305 = 0.672 > 0.618
    deep = mk(LEG + [24158, (24158, 24160, 24098, 24120), (24120, 24170, 24118, 24165)])
    vd = oc.fib_reversal_view(deep, at(deep))
    check("pullback past 0.618: TOO DEEP even though a bullish candle followed", vd["status"] == "TOO DEEP" and vd["signal"] is None,
          f"{vd['status']} depth {vd['depth']:.3f}")

    # 9. approaching: last close 24185 is 0.14% above 0.50 (limit 0.15%), no touch yet
    appr = mk(WARM + DOWN + RISE + TOP + [(24300, 24301, 24282, 24285), 24262, 24240, 24215, 24195, 24185])
    va = oc.fib_reversal_view(appr, at(appr))
    check("0.14% above 0.50, not touched: APPROACHING", va["status"] == "APPROACHING", f"{va['status']} {va['reason']}")

    # 10. waiting: pullback only reached 24240 (0.37% above 0.50)
    wait = mk(WARM + DOWN + RISE + TOP + [(24300, 24301, 24282, 24285), 24262, 24240])
    vw = oc.fib_reversal_view(wait, at(wait))
    check("far from 0.50: WAITING", vw["status"] == "WAITING", vw["status"])

    # 11. no pullback: still printing new highs
    cont = mk(WARM + DOWN + RISE + TOP + [24310, 24322, 24335])
    vc = oc.fib_reversal_view(cont, at(cont))
    check("new highs, no pullback: NO PULLBACK", vc["status"] == "NO PULLBACK", vc["status"])

    # 12. flat market: leg under 0.30%
    flat = mk([24000 + (i % 3) * 5 for i in range(30)])
    check("tiny range: NO LEG", oc.fib_reversal_view(flat, at(flat))["status"] == "NO LEG")

    # 13. data problems
    check("too few candles: NO DATA", oc.fib_reversal_view(mk(LEG[:8]), at(mk(LEG[:8])))["status"] == "NO DATA")
    check("no candles: NO DATA", oc.fib_reversal_view([], dt.datetime(2026, 12, 7, 11, 0, tzinfo=IST))["status"] == "NO DATA")
    late = oc.fib_reversal_view(rows, at(rows) + dt.timedelta(minutes=60))
    check("candles an hour old: STALE, no signal", late["status"] == "STALE" and late["signal"] is None and late["stale"])

    # 14. confluence with extra support/resistance levels (e.g. an OI wall)
    vl = oc.fib_reversal_view(rows, at(rows), levels={"OI support": 24148.0, "OI resistance": 24500.0, "Prev day low": 23990.0})
    names = {(c["name"], c["near"]) for c in vl["confluence"]}
    check("confluence: OI support at 0.50, previous-day low at the swing low; far wall ignored",
          names == {("OI support", "0.50 level"), ("Prev day low", "swing support/resistance")}, str(sorted(names)))

    # 15. one-lot plan on a synthetic chain (lot 65, ATM CE premium 120)
    chain = pd.DataFrame([{"type": "CE", "strike": 24150.0, "symbol": "NIFTYTEST24150CE", "ltp": 120.0, "lot": 65, "moneyness": "ATM"},
                          {"type": "PE", "strike": 24150.0, "symbol": "NIFTYTEST24150PE", "ltp": 95.0, "lot": 65, "moneyness": "ATM"}])
    plan = oc.fib_call_plan(v, chain, 24150.0)
    check("1-lot plan: cost 120 x 65 = 7,800; risk = 25% = 1,950; T1 = +1,950; T2 = +3,900",
          plan["cost_1lot"] == 7800 and plan["risk_1lot"] == 1950 and plan["reward_t1_1lot"] == 1950 and plan["reward_t2_1lot"] == 3900
          and plan["sl"] == 90 and plan["t1"] == 150 and plan["t2"] == 180 and plan["symbol"].endswith("CE"), str(plan))
    check("no plan unless a REVERSAL is active", oc.fib_call_plan(vt, chain, 24150.0) is None)
    check("bearish reversal picks the PE", oc.fib_call_plan(vm, chain, 24150.0)["symbol"].endswith("PE"))


# ---------------------------------------------------------------------------------------------- Greeks
def run_greek_maths():
    print("\nGreeks (Black-Scholes in option_chain.py checked against finite differences)")
    S, K, T, r, sig = 24200.0, 24300.0, 7 / 365, 0.06, 0.15
    g = oc.black_scholes_greeks(S, K, T, r, sig, "CE")
    gp = oc.black_scholes_greeks(S, K, T, r, sig, "PE")
    h = 0.5
    px = lambda s, t: oc.black_scholes_price(s, K, T, r, sig, t)
    d_num = (px(S + h, "CE") - px(S - h, "CE")) / (2 * h)
    g_num = (px(S + h, "CE") - 2 * px(S, "CE") + px(S - h, "CE")) / h ** 2
    check("CE delta = dPrice/dSpot", abs(g["delta"] - d_num) < 1e-6, f"{g['delta']:.6f} vs {d_num:.6f}")
    check("gamma = d2Price/dSpot2", abs(g["gamma"] - g_num) / g["gamma"] < 1e-4, f"{g['gamma']:.8f} vs {g_num:.8f}")
    check("CE delta - PE delta = 1 and gamma is identical", abs((g["delta"] - gp["delta"]) - 1) < 1e-12 and abs(g["gamma"] - gp["gamma"]) < 1e-15)
    # |delta| and gamma of an OTM call both rise as spot approaches the strike; an ITM call's gamma falls
    a, b = oc.black_scholes_greeks(24200, 24400, T, r, sig, "CE"), oc.black_scholes_greeks(24280, 24400, T, r, sig, "CE")
    check("OTM strike, spot moving toward it: delta up AND gamma up", b["delta"] > a["delta"] and b["gamma"] > a["gamma"])
    a, b = oc.black_scholes_greeks(24200, 24000, T, r, sig, "CE"), oc.black_scholes_greeks(24280, 24000, T, r, sig, "CE")
    check("ITM strike, spot moving away: delta up but gamma DOWN (so no alert)", b["delta"] > a["delta"] and b["gamma"] < a["gamma"])


EXPIRY = dt.date(2026, 12, 8)                 # a Tuesday, the day after the test Monday
LOT = 65


def synth_chain(spot, now, iv=0.15, step=50, n=10):
    """Chain priced from Black-Scholes at `iv` (tick 0.05, 1% bid-ask) in the shape build_chain() produces."""
    years = (dt.datetime.combine(EXPIRY, dt.time(15, 30)) - now.replace(tzinfo=None)).total_seconds() / (365 * 24 * 3600)
    atm = round(spot / step) * step
    strikes = [atm + i * step for i in range(-n, n + 1)]
    rows = []
    for k in strikes:
        for t in ("CE", "PE"):
            p = oc.black_scholes_price(spot, k, years, 0.06, iv, t)
            p = max(0.05, round(p / 0.05) * 0.05)
            s = max(0.10, 0.01 * p)
            rows.append({"strike": float(k), "type": t, "symbol": f"NIFTY26D08{int(k)}{t}", "token": int(k) * 10 + (1 if t == "CE" else 2),
                         "lot": LOT, "ltp": p, "bid": p - s / 2, "ask": p + s / 2, "spread_pct": s / p * 100, "oi": 1e5,
                         "moneyness": oc.moneyness(float(k), t, float(atm), [float(x) for x in strikes])})
    return pd.DataFrame(rows), float(atm)


def run_greek_alerts():
    print("\nDelta / Gamma rising alert")
    t0 = dt.datetime(2026, 12, 7, 11, 0, tzinfo=IST)
    S0, S1 = 24200.0, 24270.0                        # +0.29% in 6 minutes
    t1 = t0 + dt.timedelta(minutes=6)
    step = 50

    def snapshot(tr, spot, now, **kw):
        chain, atm = synth_chain(spot, now)
        met = oc.add_option_metrics(chain, spot, EXPIRY, now)
        tr.record(met, spot, now.timestamp())
        return met, atm

    tr = oc.GreekAlertTracker()
    met0, atm0 = snapshot(tr, S0, t0)
    check("no history yet -> no alerts", tr.scan(met0, S0, t0.timestamp(), "NIFTY", atm0, step, EXPIRY) == [])
    met1, atm1 = snapshot(tr, S1, t1)
    alerts = tr.scan(met1, S1, t1.timestamp(), "NIFTY", atm1, step, EXPIRY, mom={"direction": "BULLISH"})
    for a in alerts:
        print("   ->", a["why"])
    check("alerts raised after a 6 minute up move", len(alerts) > 0, f"{len(alerts)} alerts")
    check("spot up: only CE (bullish) strikes alert, never PE", all(a["type"] == "CE" and a["direction"] == "BULLISH" for a in alerts))

    # independent expectation: Black-Scholes at the known 15% IV, no tracker involved
    yrs0 = (dt.datetime.combine(EXPIRY, dt.time(15, 30)) - t0.replace(tzinfo=None)).total_seconds() / (365 * 24 * 3600)
    yrs1 = (dt.datetime.combine(EXPIRY, dt.time(15, 30)) - t1.replace(tzinfo=None)).total_seconds() / (365 * 24 * 3600)
    cmet = met1.set_index("symbol")

    def expected(delta_rise, gamma_pct):
        out = set()
        for _, r in met1.iterrows():
            if r["type"] != "CE" or abs(r["strike"] - atm1) > oc.GREEK_STRIKES * step or r["ltp"] < oc.GREEK_MIN_PREMIUM:
                continue
            a = oc.black_scholes_greeks(S0, r["strike"], yrs0, 0.06, 0.15, "CE")
            b = oc.black_scholes_greeks(S1, r["strike"], yrs1, 0.06, 0.15, "CE")
            if not (oc.GREEK_DELTA_BAND[0] <= b["delta"] <= oc.GREEK_DELTA_BAND[1]):
                continue
            if b["delta"] - a["delta"] >= delta_rise and (b["gamma"] / a["gamma"] - 1) * 100 >= gamma_pct:
                out.add(r["symbol"])
        return out

    got = {a["symbol"] for a in alerts}
    strict = expected(oc.GREEK_DELTA_RISE * 1.25, oc.GREEK_GAMMA_RISE_PCT * 1.25)
    loose = expected(oc.GREEK_DELTA_RISE * 0.75, oc.GREEK_GAMMA_RISE_PCT * 0.75)
    check("every clearly-qualifying strike alerted (formula, 25% above thresholds)", strict <= got, f"missing {sorted(strict - got)}")
    check("nothing alerted that is clearly below thresholds (formula, 25% under)", got <= loose, f"extra {sorted(got - loose)}")
    check("all alerts are OTM strikes above spot, within the premium / delta filters",
          all(a["strike"] > S0 and a["ltp"] >= oc.GREEK_MIN_PREMIUM and oc.GREEK_DELTA_BAND[0] <= abs(a["delta"]) <= oc.GREEK_DELTA_BAND[1] for a in alerts))
    check("each alert meets both thresholds", all(a["delta_change"] >= oc.GREEK_DELTA_RISE and a["gamma_change_pct"] >= oc.GREEK_GAMMA_RISE_PCT for a in alerts))
    check("reference is the 11:00 snapshot (6 min old)", all(abs(a["minutes"] - 6.0) < 1e-6 for a in alerts))
    check("momentum flag carried through", all(a["momentum_agrees"] is True for a in alerts))
    a0 = alerts[0]
    check("1-lot plan on the alert: cost = premium x 65, risk = 25% of cost",
          abs(a0["plan"]["cost_1lot"] - round(a0["ltp"] * LOT, 2)) < 0.01 and abs(a0["plan"]["risk_1lot"] - round(a0["ltp"] * 0.25 * LOT, 2)) < 0.01,
          f"{a0['symbol']} cost {a0['plan']['cost_1lot']:,.0f} risk {a0['plan']['risk_1lot']:,.0f}")
    check("strongest delta rise first", all(alerts[i]["delta_change"] >= alerts[i + 1]["delta_change"] for i in range(len(alerts) - 1)))
    check("first scan: all are new; history holds them", all(a["is_new"] for a in alerts) and len(tr.history) == len(alerts))

    # cooldown: same condition a minute later is still listed but not re-notified
    t2 = t1 + dt.timedelta(minutes=1)
    met2, atm2 = snapshot(tr, S1 + 5, t2)
    again = tr.scan(met2, S1 + 5, t2.timestamp(), "NIFTY", atm2, step, EXPIRY)
    check("1 minute later: no repeat notification", not any(a["is_new"] for a in again) and len(tr.history) == len(alerts), f"{len(again)} still listed")
    t3 = t1 + dt.timedelta(minutes=16)
    met3, atm3 = snapshot(tr, S1 + 60, t3)
    later = tr.scan(met3, S1 + 60, t3.timestamp(), "NIFTY", atm3, step, EXPIRY)
    check("after the 15 min cooldown a still-qualifying strike can notify again", any(a["is_new"] for a in later) or len(later) == 0,
          f"{sum(a['is_new'] for a in later)} new of {len(later)}")

    # spot falling: mirror image, only PE
    tr2 = oc.GreekAlertTracker()
    snapshot(tr2, S0, t0)
    met_d, atm_d = snapshot(tr2, 24130.0, t1)
    down = tr2.scan(met_d, 24130.0, t1.timestamp(), "NIFTY", atm_d, step, EXPIRY)
    check("spot down: only PE (bearish) strikes alert", len(down) > 0 and all(a["type"] == "PE" and a["direction"] == "BEARISH" for a in down), f"{len(down)} alerts")

    # flat market: nothing
    tr3 = oc.GreekAlertTracker()
    snapshot(tr3, S0, t0)
    met_f, atm_f = snapshot(tr3, S0 + 2, t1)
    check("spot flat: no alerts", tr3.scan(met_f, S0 + 2, t1.timestamp(), "NIFTY", atm_f, step, EXPIRY) == [])

    # snapshots too young: the reference must be >= 5 minutes old
    tr4 = oc.GreekAlertTracker()
    snapshot(tr4, S0, t0)
    t_young = t0 + dt.timedelta(minutes=3)
    met_y, atm_y = snapshot(tr4, S1, t_young)
    check("reference only 3 min old: no alerts yet", tr4.scan(met_y, S1, t_young.timestamp(), "NIFTY", atm_y, step, EXPIRY) == [])

    # wide spread blocks the alert
    tr5 = oc.GreekAlertTracker()
    snapshot(tr5, S0, t0)
    met_w, atm_w = snapshot(tr5, S1, t1)
    met_w = met_w.copy()
    met_w["spread_pct"] = 6.0
    check("bid-ask spread 6%: no alerts", tr5.scan(met_w, S1, t1.timestamp(), "NIFTY", atm_w, step, EXPIRY) == [])


# ---------------------------------------------------------------------------------------------- intraday support / resistance
def run_levels():
    print("\nIntraday support / resistance (price swings + day / previous-day high-low + OI wall within 1%)")
    SPOT = 25698.9

    def session(start, closes, wick=2.0):
        return mk(closes, start=start, wick=wick)

    def ramp(points, bars_each=10):
        """closes moving in straight segments through `points`, bars_each candles per segment."""
        out = [points[0]]
        for a, b in zip(points, points[1:]):
            out += [a + (b - a) * (i + 1) / bars_each for i in range(bars_each)]
        return out

    # previous session (4 Dec): swing low ~25,468 (wick), high ~25,800.  Today (7 Dec): dips to ~25,553, back to spot.
    prev = session("2026-12-04 09:15", ramp([25650, 25800, 25470, 25700]))
    today = session("2026-12-07 09:15", ramp([25700, 25555, 25720, 25698.9], 12))
    candles = prev + today
    now = at(candles)
    lows_prev, highs_prev = min(r["low"] for r in prev), max(r["high"] for r in prev)
    lows_today, highs_today = min(r["low"] for r in today), max(r["high"] for r in today)

    # 1. OI wall only (no candles): the wall inside 1% is the level; the 4% wall (25,000) is not an intraday level
    lv = oc.intraday_levels([], SPOT, now, oi_support=25550, oi_resistance=25800)
    check("no candles: support = OI wall 25,550, resistance = 25,800",
          lv["support"]["price"] == 25550 and lv["support"]["sources"] == ["OI wall"] and lv["resistance"]["price"] == 25800,
          f"{lv['support']['gap_pct']:.2f}% / {lv['resistance']['gap_pct']:.2f}%")
    lv = oc.intraday_levels([], SPOT, now, oi_support=25000, oi_resistance=26000)
    check("OI wall 2.7% away (25,000) is beyond the 1.5% intraday limit: no support; 26,000 (1.2%) is still inside it",
          lv["support"] is None and lv["resistance"] is not None and abs(lv["resistance"]["gap_pct"] - 1.17) < 0.01,
          f"resistance gap {lv['resistance']['gap_pct']:.2f}%")
    lv = oc.intraday_levels([], SPOT, now, oi_support=25698.0, oi_resistance=25699.5)
    check("a level within 0.05% of spot is not actionable", lv["support"] is None and lv["resistance"] is None)

    # 2. with candles
    lv = oc.intraday_levels(candles, SPOT, now, oi_support=25550, oi_resistance=25800)
    sup, res = lv["support"], lv["resistance"]
    print("   -> support", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in sup.items()})
    print("   -> resistance", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in res.items()})
    check("nearest support merges today's swing low with the 25,550 OI wall (confluence of 2 sources)",
          "OI wall" in sup["sources"] and "swing low" in sup["sources"] and sup["strength"] >= 2
          and abs(sup["price"] - (lows_today + 25550) / 2) < 25, f"{sup['price']:.1f} {sup['sources']}")
    check("support sits below spot, within 1.5%, and its gap is measured from spot",
          sup["price"] < SPOT and sup["gap_pct"] <= oc.LEVEL_MAX_PCT and abs(sup["gap_pct"] - (SPOT - sup["price"]) / SPOT * 100) < 1e-9)
    check("a lower support follows: previous-day low",
          any(abs(z["price"] - lows_prev) < 30 and "prev day low" in z["sources"] for z in lv["supports"]), str([round(z["price"]) for z in lv["supports"]]))
    check("resistance includes the previous-day high (25,800) and is above spot",
          res["price"] > SPOT and any(abs(z["price"] - highs_prev) < 30 and "prev day high" in z["sources"] for z in lv["resistances"]),
          str([(round(z["price"]), z["sources"]) for z in lv["resistances"]]))
    check("zones are sorted nearest first and never more than 3",
          all(a["gap_pct"] <= b["gap_pct"] for a, b in zip(lv["supports"], lv["supports"][1:])) and len(lv["supports"]) <= 3)

    # 3. merging: 0.05% apart is one zone, 0.3% apart stays two
    zones = oc._level_zones([(25500.0, "swing low"), (25512.0, "OI wall"), (25600.0, "day low")])
    check("25,500 and 25,512 (0.05%) merge; 25,600 stays separate", len(zones) == 2 and zones[0]["touches"] == 2 and zones[0]["strength"] == 2)

    # 4. apply_levels and the major wall stay out of the way
    view = {"support": 25550.0, "resistance": 25800.0, "major_support": 25000.0}
    oc.apply_levels(view, lv)
    check("apply_levels sets support_level / resistance_level and keeps the OI wall strikes untouched",
          view["support_level"] == round(sup["price"], 1) and view["resistance_level"] == round(res["price"], 1)
          and view["support"] == 25550.0 and view["major_support"] == 25000.0)

    # 5. the call checks use the zones: room to run and the index stop
    chain, atm = synth_chain(SPOT, dt.datetime(2026, 12, 7, 11, 0))
    mom = {"direction": "BULLISH", "roc_pct": 0.3, "ext_pct": 0.1, "orb_break": "above"}
    near = {"direction": "BULLISH", "strength": "Moderate", "pcr": 1.1, "support": 25550.0, "resistance": 25800.0,
            "resistance_zone": {"price": SPOT + 0.10 * SPOT / 100, "sources": ["swing high"]}, "support_zone": {"price": 25550.0, "sources": ["OI wall"]}}
    r1 = oc.research(near, chain, SPOT, atm, mom)
    room1 = next(c for c in r1["checks"] if c["label"] == "Room to run")
    check("resistance only 0.10% away: Room to run FAILS (needs 0.25%)", not room1["ok"], room1["detail"])
    far = dict(near, resistance_zone={"price": SPOT * 1.006, "sources": ["prev day high"]})
    room2 = next(c for c in oc.research(far, chain, SPOT, atm, mom)["checks"] if c["label"] == "Room to run")
    check("resistance 0.60% away: Room to run passes and names the source", room2["ok"] and "prev day high" in room2["detail"], room2["detail"])
    old_style = dict(near, resistance_zone=None, resistance=26000.0)
    room3 = next(c for c in oc.research(old_style, chain, SPOT, atm, mom)["checks"] if c["label"] == "Room to run")
    check("no zone: falls back to the OI wall", room3["ok"] and "OI wall" in room3["detail"], room3["detail"])
    inv = oc._index_invalidation("BULLISH", SPOT, 25550.0, 25800.0)
    check("bullish index stop = the nearby support (25,550), not a far wall", inv == 25550.0)
    inv = oc._index_invalidation("BULLISH", SPOT, 25690.0, 25800.0)
    check("support closer than 0.15% is pushed out to 0.15% below spot", abs(inv - SPOT * (1 - 0.0015)) < 1e-6, f"{inv:.2f}")


if __name__ == "__main__":
    run_fib()
    run_greek_maths()
    run_greek_alerts()
    run_levels()
    print(f"\n{sum(PASS)}/{len(PASS)} checks passed")
