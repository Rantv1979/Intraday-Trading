"""Smoke test: app-side futures + OI seeding wiring with a fake streamlit and fake Kite."""
import ast, html, time, datetime as dt
import pandas as pd
import option_chain as oc
import test_futures_seed as T   # reuses candles()/NOW (prints its own results)

src = open("trading_app_updated.py", encoding="utf-8").read()
tree = ast.parse(src)
want = {"_oc_seed_oi", "_oc_futures", "_oc_quote_gap", "_render_futures_strip", "_card", "_vix_card"}
class FakeSt:
    def __init__(s): s.out = []
    def __getattr__(s, n):
        return lambda *a, **k: s.out.append((n, a[:1]))
st = FakeSt()
ns = {"st": st, "oc": oc, "pd": pd, "time": time, "SEED_STRIKES": 6, "html": html}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        exec(compile(ast.Module([node], []), "trading_app_updated.py", "exec"), ns)
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SEED_STRIKES":
        exec(compile(ast.Module([node], []), "x", "exec"), ns)
ns["_oc_quote_gap"] = lambda s, gap=0: None
NOW = T.NOW

class Kite:
    calls = 0
    def instruments(s, ex):
        return [{"name": "NIFTY", "instrument_type": "FUT", "tradingsymbol": "NIFTY26DECFUT", "instrument_token": 900, "expiry": dt.date(2026, 12, 29), "lot_size": 65},
                {"name": "NIFTY", "instrument_type": "FUT", "tradingsymbol": "NIFTY27JANFUT", "instrument_token": 901, "expiry": dt.date(2027, 1, 26), "lot_size": 65}]
    def quote(s, keys):
        s.calls += 1
        return {"NFO:NIFTY26DECFUT": {"last_price": 24200.0, "oi": 5_100_000, "volume": 9, "ohlc": {"close": 24100.0}},
                "NFO:NIFTY27JANFUT": {"last_price": 24230.0, "oi": 800_000, "ohlc": {"close": 24130.0}}}
    def historical_data(s, token, a, b, interval, oi=False):
        if interval == "day":
            return [{"date": dt.datetime(2026, 12, 4), "close": 24100.0, "oi": 5_000_000}]
        return T.candles(24200 - 160.0, 5_070_000, 8.0, 1500) if token == 900 else T.candles(24230.0, 800_000, 0, 0)

state = {"prev_oi": {}, "snap": oc.SnapshotStore()}
k = Kite()
fv = ns["_oc_futures"](k, "NIFTY", state, 24120.0, NOW)
assert fv and fv["status"] == "VALID", fv
print("futures:", oc.futures_text(fv))
q = k.calls
assert ns["_oc_futures"](k, "NIFTY", state, 24120.0, NOW) is fv and k.calls == q, "second call must be served from the 30 s cache"
ns["_render_futures_strip"](fv, state, "NIFTY")
assert any(o[0] == "markdown" for o in st.out)
st.out.clear()
ns["_render_futures_strip"](None, state, "NIFTY")
assert any(o[0] == "caption" for o in st.out)
print("futures strip renders, cache works, missing data handled")

# seeding: window of 13 strikes x CE/PE, nearest first, time-boxed
rows = []
tok = 1000
for strike in range(23700, 24500, 50):
    for t in ("CE", "PE"):
        tok += 1
        rows.append({"tradingsymbol": f"N{strike}{t}", "instrument_token": tok, "strike": float(strike), "instrument_type": t, "lot_size": 65})
wdf = pd.DataFrame(rows)
class K3(Kite):
    seen = []
    def historical_data(s, token, a, b, interval, oi=False):
        s.seen.append(token); return T.candles(100.0, 1000, 0.1, 5)
k3 = K3()
ns["_oc_seed_oi"](k3, state, "NIFTY", wdf, 24100.0, 50, NOW)
sd = state["seed_stat"]["NIFTY"]
print("seed stat:", sd)
assert sd["total"] == 26 and 0 < sd["done"] <= 26 and not state.get("seed_err")
first = wdf.set_index("instrument_token").loc[k3.seen[:2]]["strike"].tolist()
assert all(abs(s - 24100) <= 50 for s in first), first
for _ in range(10):
    ns["_oc_seed_oi"](k3, state, "NIFTY", wdf, 24100.0, 50, NOW)
assert state["seed_stat"]["NIFTY"]["done"] == 26 and len(k3.seen) == 26, (state["seed_stat"], len(k3.seen))
print("seeding completes over several refreshes, each contract fetched once, ATM first")

# failures must not break the app
class Bad(Kite):
    def instruments(s, ex): raise RuntimeError("down")
st2 = {"prev_oi": {}, "snap": oc.SnapshotStore()}
assert ns["_oc_futures"](Bad(), "NIFTY", st2, 24120.0, NOW) is None and "fut_err" in st2
print("futures failure is contained:", st2["fut_err"])
print("APP SMOKE OK")
