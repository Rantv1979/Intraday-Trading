"""Smoke test of the new app functions with a fake streamlit and a fake Kite (no network, no Streamlit)."""
import ast, html, time, datetime as dt
import pandas as pd
import option_chain as oc
import test_fib_greek as T

src = open("trading_app_updated.py", encoding="utf-8").read()
tree = ast.parse(src)
want = {"_oc_index_candles", "_oc_greek_update", "_oc_fib_refresh", "_flush_notifications", "_render_greek_alerts",
        "_render_fib_panel", "_oc_quote_gap", "_oc_apply_levels", "_level_sub", "_render_chain_panel", "_oc_scan_index", "render_option_chain_tab"}
class FakeSt:
    def __init__(s): s.out = []
    def __getattr__(s, n):
        def f(*a, **k):
            s.out.append((n, a[:1], k.get("icon")))
            if n == "columns":
                return [FakeSt() for _ in range(a[0] if isinstance(a[0], int) else len(a[0]))]
            if n == "button": return False
            return None
        return f
st = FakeSt()
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
ns = {"st": st, "oc": oc, "pd": pd, "html": html, "time": time, "market_open": lambda: True,
      "now_indian": lambda: dt.datetime.now(IST)}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        exec(compile(ast.Module([node], []), "trading_app_updated.py", "exec"), ns)
print("functions loaded:", sorted(n for n in want if n in ns))

# fake kite: index quote + 5-minute candles of the bullish reversal scenario
rows = T.mk(T.LEG + [24158, T.REVERSAL_BAR])
now = T.at(rows)
class Kite:
    def quote(self, keys): return {k: {"instrument_token": 256265, "last_price": 24168.0, "ohlc": {"close": 24100.0}} for k in keys}
    def historical_data(self, token, a, b, interval): return rows
state = {}
ns["_oc_quote_gap"] = lambda s, gap=0: None
fib = ns["_oc_fib_refresh"](Kite(), state, now.astimezone(IST), force=True)
print({i: v["status"] for i, v in fib.items()})
assert all(v["status"] == "REVERSAL" for v in fib.values())
assert len(state["notify"]) == 3, state["notify"]
ns["_flush_notifications"](state)
assert state["notify"] == [] and sum(1 for o in st.out if o[0] == "toast") == 3
ns["_oc_fib_refresh"](Kite(), state, now.astimezone(IST), force=True)
assert state.get("notify", []) == [], "same reversal must not notify twice"
print("fib refresh + toast + dedupe OK")

# fib panel renders for all three, plan shown when a chain is available
chain = pd.DataFrame([{"type": "CE", "strike": 24150.0, "symbol": "X24150CE", "ltp": 120.0, "lot": 65, "moneyness": "ATM"}])
st.out.clear()
ns["_render_fib_panel"](state, Kite(), now.astimezone(IST), "NIFTY", chain, 24150.0)
print("fib panel calls:", len(st.out))

# greek update + table with the synthetic chain
t0 = dt.datetime(2026, 12, 7, 11, 0, tzinfo=IST)
tm = {"v": t0.timestamp()}
real_time = time.time
ns["time"] = type("T", (), {"time": staticmethod(lambda: tm["v"])})
st2 = {}
for spot, off in ((24200.0, 0), (24270.0, 360)):
    tm["v"] = t0.timestamp() + off
    now_i = t0 + dt.timedelta(seconds=off)
    ch, atm = T.synth_chain(spot, now_i)
    ns["_oc_greek_update"](st2, "NIFTY", ch, spot, atm, 50, T.EXPIRY, {"direction": "BULLISH"}, now_i)
g = st2["greek"]["NIFTY"]
print("alerts:", [a["strike"] for a in g["alerts"]], "notify:", len(st2["notify"]))
assert g["alerts"] and all(a["type"] == "CE" for a in g["alerts"]) and len(st2["notify"]) == len(g["alerts"])
st.out.clear()
ns["_render_greek_alerts"](st2, now_i)
assert any(o[0] == "dataframe" for o in st.out)
print("greek table rendered OK")

# intraday levels: attached to the view, card text built, OI wall at 4% shown only as "major"
view = {"support": 24150.0, "resistance": 24200.0, "major_support": 23800.0, "major_resistance": None}
spot = 24168.0
ns["_oc_apply_levels"](Kite(), state, "NIFTY", view, spot, now.astimezone(IST))
assert "support_zone" in view and "resistance_zone" in view and "levels" in view
sub_s, sub_r = ns["_level_sub"](view, "support"), ns["_level_sub"](view, "resistance")
print("support card text:", sub_s, "| resistance card text:", sub_r)
assert "major 23,800" in sub_s and "below" in sub_s and "above" in sub_r
bare = {"support": 24150.0, "resistance": 24200.0, "major_support": 24150.0}
assert ns["_level_sub"](bare, "support").startswith("top PE OI within")      # no candles: falls back to the OI wall text
print("intraday levels wiring OK")
