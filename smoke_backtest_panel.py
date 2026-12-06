import ast, time, contextlib
import pandas as pd
import option_chain as oc, backtest as bt
src = open("test_backtest.py").read().split("res = bt.run_backtest")[0]
T = {}; exec(src, T)
class FakeSt:
    def __init__(s): s.out = []; s.press = set()
    def columns(s, n): return [FakeSt() for _ in range(n)]
    def number_input(s, label, mn, mx, val, **k): return val
    def radio(s, label, opts, **k): return opts[0]
    def button(s, label, key=None, **k): return key in s.press
    def metric(s, *a, **k): s.out.append(("metric", a))
    def download_button(s, label, data, name, mime, **k): s.out.append(("download", name, len(data)))
    def __getattr__(s, n): return lambda *a, **k: s.out.append((n, a[:1]))
st = FakeSt()
ns = {"st": st, "oc": oc, "bt": bt, "pd": pd, "time": time}
for n in ast.parse(open("trading_app_updated.py", encoding="utf-8").read()).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("_bt_worker", "_render_backtest_panel"):
        exec(compile(ast.Module([n], []), "app", "exec"), ns)
# patch worker to use the fake-data clock
bt._sleep_pace = lambda *a, **k: None
real = bt.run_backtest
bt.run_backtest = lambda kite, indices, *a, **k: real(kite, ("NIFTY",), a[0], a[1], a[2], a[3], a[4], now=T["NOW"], **k)
state = {}
st.press = {"bt_run"}
ns["_render_backtest_panel"](state, T["Kite"]())
assert state["bt"]["status"] in ("running", "done")
st.press = set()
for _ in range(100):
    if state["bt"]["status"] != "running": break
    time.sleep(0.2)
assert state["bt"]["status"] == "done", state["bt"]
st.out.clear()
ns["_render_backtest_panel"](state, T["Kite"]())
kinds = [o[0] for o in st.out]
print(kinds)
assert "success" in kinds and kinds.count("download") == 2 and "dataframe" in kinds
print("BACKTEST PANEL SMOKE OK")
