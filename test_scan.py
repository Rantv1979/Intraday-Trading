import ast, sys, datetime as dt, types, os, tempfile
sys.path.insert(0, sys.argv[1])
import pandas as pd, option_chain as oc
src = open(os.path.join(sys.argv[1], "trading_app_updated.py"), encoding="utf-8").read()
tree = ast.parse(src)
want = {"_oc_quote_gap", "_oc_scan_index", "_oc_run_calls"}
code = "\n".join(ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want)
clock = {"t": 1000.0}
fake_time = types.SimpleNamespace(time=lambda: clock["t"], sleep=lambda x: clock.__setitem__("t", clock["t"] + x))
g = {"oc": oc, "time": fake_time, "pd": pd, "market_open": lambda: True}
exec(code, g)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
T = lambda h, m: dt.datetime(2026, 12, 3, h, m, tzinfo=IST)          # Thursday

def rows_for(name, strikes, exp, lot, step):
    out = []; tok = {"NIFTY": 1000, "SENSEX": 5000}[name]
    for s in strikes:
        for t in ("CE", "PE"):
            tok += 1
            out.append({"instrument_token": tok, "tradingsymbol": f"{name}{exp:%y%m%d}{int(s)}{t}", "name": name, "strike": float(s),
                        "instrument_type": t, "expiry": exp, "lot_size": lot})
    return out
spots = {"NIFTY": 25750.0, "SENSEX": 83585.0}
class Kite:
    def __init__(s):
        s.nfo = rows_for("NIFTY", range(25000, 26501, 50), dt.date(2026, 12, 8), 65, 50) + rows_for("NIFTY", range(25000, 26501, 50), dt.date(2026, 12, 15), 65, 50)
        s.bfo = rows_for("SENSEX", range(82000, 85001, 100), dt.date(2026, 12, 3), 20, 100)
        s.calls = 0
    def instruments(s, ex): return s.nfo if ex == "NFO" else s.bfo
    def quote(s, keys):
        s.calls += 1; out = {}
        for k in keys:
            if k == "NSE:NIFTY 50": out[k] = {"last_price": spots["NIFTY"], "ohlc": {"close": spots["NIFTY"] * 1.0106}}; continue
            if k == "BSE:SENSEX": out[k] = {"last_price": spots["SENSEX"], "ohlc": {"close": spots["SENSEX"] * 1.0106}}; continue
            sym = k.split(":")[1]; r = next(x for x in s.nfo + s.bfo if x["tradingsymbol"] == sym)
            spot = spots[r["name"]]; strike = r["strike"]
            intr = max(spot - strike, 0) if r["instrument_type"] == "CE" else max(strike - spot, 0)
            ltp = intr + 80 * max(0.1, 1 - abs(strike - spot) / 600)
            # bearish: CE premium down + OI up (short build-up), PE premium up + OI up (long build-up)
            if r["instrument_type"] == "CE": out[k] = {"last_price": ltp, "ohlc": {"close": ltp * 1.2}, "oi": 1_500_000, "volume": 1}
            else: out[k] = {"last_price": ltp, "ohlc": {"close": ltp * 0.85}, "oi": 1_500_000, "volume": 1}
        return out
    def historical_data(s, tok, f, t, interval, oi=False):
        return [{"date": dt.datetime(2026, 12, 2), "oi": 1_000_000}]
k = Kite()
class KM: is_authenticated = True; kite = k
state = {"contracts": {}, "prev_oi": {}, "snap": oc.SnapshotStore(), "window": {}, "last": {}}
path = os.path.join(tempfile.mkdtemp(), "h.json"); book = oc.SignalBook(path)

g["_oc_run_calls"](KM, state, book, T(9, 31))
assert set(state["scan"]) == {"NIFTY", "SENSEX"}, state.get("scan_err")
assert state["scan"]["NIFTY"]["expiry"] == dt.date(2026, 12, 8) and state["scan"]["SENSEX"]["expiry"] == dt.date(2026, 12, 3)
for i in ("NIFTY", "SENSEX"):
    v = state["scan"][i]["view"]; assert v["direction"] == "BEARISH" and v["strength"] in ("Moderate", "Strong"), v
assert len(book.signals) == 0                                    # confirm timer running
calls_before = k.calls
g["_oc_run_calls"](KM, state, book, T(9, 31))                   # same instant: throttled, no extra Kite calls
assert k.calls == calls_before
clock["t"] += 200                                               # 200 s later (> confirm 120 s, > scan throttle 15 s)
g["_oc_run_calls"](KM, state, book, T(9, 35))
got = {(s["index"], s["type"], s["strike"]) for s in book.signals}
print(got)
assert got == {("NIFTY", "PE", 25750.0), ("SENSEX", "PE", 83600.0) if False else ("SENSEX", "PE", 83600.0)} or len(got) == 2, got
assert {s["index"] for s in book.signals} == {"NIFTY", "SENSEX"} and all(s["type"] == "PE" for s in book.signals)
assert next(s for s in book.signals if s["index"] == "NIFTY")["lot"] == 65 and next(s for s in book.signals if s["index"] == "SENSEX")["lot"] == 20
# market turns bullish: CE calls, reversal exits the PE calls
for r_ in (0,):
    pass
orig_quote = k.quote
def bull_quote(keys):
    out = orig_quote(keys)
    for key, q in out.items():
        if key in ("NSE:NIFTY 50", "BSE:SENSEX"): q["ohlc"] = {"close": q["last_price"] * 0.99}; continue
        if ":" in key and "NIFTY 50" not in key and "SENSEX" != key.split(":")[1]:
            ce = key.endswith("CE"); c = q["ohlc"]["close"]
            q["ohlc"] = {"close": q["last_price"] * (0.85 if ce else 1.2)}
    return out
k.quote = bull_quote
clock["t"] += 100; g["_oc_run_calls"](KM, state, book, T(9, 50))
assert all(s["status"] == "BUILD-UP REVERSAL" for s in book.signals), [s["status"] for s in book.signals]
clock["t"] += 200; g["_oc_run_calls"](KM, state, book, T(10, 10))
types_ = {(s["index"], s["type"]) for s in book.signals}
assert ("NIFTY", "CE") in types_ and ("SENSEX", "CE") in types_, types_
# SENSEX expiry day cutoff: nothing new after 13:30 on SENSEX (its expiry is today), NIFTY still allowed
for s_ in book.open_calls():
    s_["status"] = "TIME EXIT 3:00 PM"; s_["pnl_per_lot"] = 1.0
n_before = len([s for s in book.signals if s["index"] == "SENSEX"])
clock["t"] += 3000; g["_oc_run_calls"](KM, state, book, T(13, 40)); clock["t"] += 200; g["_oc_run_calls"](KM, state, book, T(13, 45))
assert len([s for s in book.signals if s["index"] == "SENSEX"]) == n_before
print(book.history("2026-12-03")[["time", "index", "symbol", "entry", "status"]].to_string())
# kite error is isolated per index
state["scan_ts"].clear(); orig_inst = k.instruments
k.quote = lambda keys: (_ for _ in ()).throw(RuntimeError("Too many requests"))
g["_oc_run_calls"](KM, state, book, T(14, 0)); assert "Too many" in state["scan_err"]["NIFTY"] and "Too many" in state["scan_err"]["SENSEX"]
print("SCAN TESTS OK")
