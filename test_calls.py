import sys, datetime as dt, tempfile, os
sys.path.insert(0, sys.argv[1])
import pandas as pd, option_chain as oc
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
def T(h, m, s=0, d=2): return dt.datetime(2026, 12, d, h, m, s, tzinfo=IST)   # Dec 2 2026 = Wednesday

def mk_chain(pe_atm=270.0, ce_atm=250.0):
    rows = []
    for k, s in enumerate(range(83200, 83901, 100)):
        for t in ("CE", "PE"):
            ltp = pe_atm if (t == "PE" and s == 83500) else ce_atm if (t == "CE" and s == 83500) else 150.0
            rows.append({"strike": float(s), "type": t, "symbol": f"SENSEX26D03{s}{t}", "lot": 20, "ltp": ltp,
                         "moneyness": "ATM" if s == 83500 else "X"})
    return pd.DataFrame(rows)
bear = {"direction": "BEARISH", "strength": "Moderate", "score": -1.0, "basis": "vs previous day", "support": 83000., "resistance": 84000.}
bull = dict(bear, direction="BULLISH", score=1.0)
neutral = dict(bear, direction="NEUTRAL / RANGE", strength="n/a")
path = os.path.join(tempfile.mkdtemp(), "h.json")
b = oc.SignalBook(path); ch = mk_chain(); spot = 83585.
exp = dt.date(2026, 12, 3)
def issue(view, now, chain=None, sp=spot): return b.maybe_issue("SENSEX", exp, view, chain if chain is not None else ch, sp, 83500., 100, now)

# window: before 9:30 nothing, even after confirm
assert issue(bear, T(9, 20)) is None and issue(bear, T(9, 25)) is None
# confirm delay: first in-window call at 9:31 sees direction held since 9:20 -> issues
s1 = issue(bear, T(9, 31)); assert s1 and s1["type"] == "PE" and s1["strike"] == 83500, s1
assert s1["entry"] == 270 and s1["sl"] == 202.5 and s1["t1"] == 337.5 and s1["t2"] == 405 and s1["spot_invalid"] == 84000
# one open call per index
assert issue(bear, T(9, 40)) is None
# T1 -> stop moves to cost
ch2 = mk_chain(pe_atm=340); b.update("SENSEX", ch2, 83400., bear, T(9, 50)); assert b.signals[0]["status"].startswith("OPEN (T1") and b.signals[0]["sl_now"] == 270
# falls back to cost -> trail exit, P&L = 0
b.update("SENSEX", mk_chain(pe_atm=268), 83450., bear, T(10, 0)); assert b.signals[0]["status"] == "TRAIL EXIT (cost)", b.signals[0]["status"]
# cooldown 15 min from 9:31 -> 10:00 ok; same strike 83500 used today -> must pick ITM-1 PE (83600)
s2 = issue(bear, T(10, 5)); assert s2 and s2["strike"] == 83600, s2
# SL hit
b.update("SENSEX", mk_chain(), 83500., bear, T(10, 10))   # 83600 PE ltp 150 -> below its sl? entry=150 sl=112.5 -> still open
assert b.signals[1]["status"] == "OPEN"
ch3 = mk_chain(); ch3.loc[(ch3.strike == 83600) & (ch3.type == "PE"), "ltp"] = 100.
b.update("SENSEX", ch3, 83500., bear, T(10, 15)); assert b.signals[1]["status"] == "SL HIT" and b.signals[1]["pnl_per_lot"] == -1000
# bullish call after cooldown: CE ATM 83500 is a new contract but the strike 83500 was used -> must NOT reuse; picks ITM-1 CE 83400
assert issue(bull, T(10, 40)) is None   # direction just flipped: confirm timer restarts
s3 = issue(bull, T(10, 43)); assert s3 and s3["type"] == "CE" and s3["strike"] == 83400, s3
# reversal exit
b.update("SENSEX", mk_chain(), 83500., bear, T(11, 0)); assert b.signals[2]["status"] == "BUILD-UP REVERSAL"
# index SL
assert issue(bear, T(11, 30)) is None
s4 = issue(bear, T(11, 33)); assert s4 and s4["strike"] == 83700, s4          # 83500 & 83600 used -> ITM-2 PE
b.update("SENSEX", mk_chain(), 84010., bear, T(11, 34)); assert b.signals[3]["status"] == "INDEX SL"
# all three strikes used for PE -> no more calls
assert issue(bear, T(12, 30)) is None and issue(bear, T(12, 40)) is None
# neutral resets confirmation; weak ignored
assert issue(neutral, T(13, 0)) is None
# after 3:00 PM no new call
assert issue(bull, T(15, 5)) is None and issue(bull, T(15, 20)) is None
# time exit on an open call
b2 = oc.SignalBook(); s = b2.maybe_issue("NIFTY", exp, bear, mk_chain(), spot, 83500., 100, T(9, 31)); b2.maybe_issue("NIFTY", exp, bear, mk_chain(), spot, 83500., 100, T(9, 40))
assert b2.signals and b2.update("NIFTY", mk_chain(), spot, bear, T(15, 1)) and b2.signals[0]["status"] == "TIME EXIT 3:00 PM"
# next-day stale open call closed as EOD
b3 = oc.SignalBook(); b3.maybe_issue("NIFTY", exp, bear, mk_chain(), spot, 83500., 100, T(9, 31)); b3.maybe_issue("NIFTY", exp, bear, mk_chain(), spot, 83500., 100, T(9, 34)); b3.update("NIFTY", mk_chain(), spot, bear, T(9, 31, d=3)); assert b3.signals[0]["status"] == "EOD (not tracked)"
# weekend blocked
assert oc.in_call_window(T(10, 0, d=5)) is False and oc.in_call_window(T(10, 0)) is True
# persistence
b4 = oc.SignalBook(path); assert len(b4.signals) == len(b.signals) and b4.used_strikes("2026-12-02", "SENSEX", exp) == {83500., 83600., 83400., 83700.}
print(b.history("2026-12-02")[["time", "symbol", "entry", "sl", "t1", "t2", "status", "pnl_per_lot"]].to_string())
print("stats", b.stats("2026-12-02")); print("CALL TESTS OK")
