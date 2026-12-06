"""Renders _render_chain_panel and the futures/VIX strip with a fake streamlit to prove the new columns build."""
import ast, html, time, datetime as dt, contextlib
import pandas as pd
import option_chain as oc
import test_futures_seed as T
src = open("trading_app_updated.py", encoding="utf-8").read()
want = {"_chain_html", "_render_chain_panel", "_card", "_vix_card", "_render_futures_strip"}
class FakeSt:
    def __init__(s): s.frames = []
    def expander(s, *a, **k): return contextlib.nullcontext()
    def dataframe(s, styler, **k): s.frames.append(styler)
    def __getattr__(s, n): return lambda *a, **k: None
st = FakeSt()
class Go:
    def Figure(s, *a, **k): return type("F", (), {"update_layout": lambda *a, **k: None})()
    Bar = staticmethod(lambda **k: None)
ns = {"st": st, "oc": oc, "pd": pd, "go": Go(), "_BUILD_TONE": {}, "_render_more_analytics": lambda *a, **k: None}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        exec(compile(ast.Module([node], []), "app", "exec"), ns)
rows = []
for k in (23950.0, 24000.0, 24050.0):
    for t in ("CE", "PE"):
        rows.append({"strike": k, "type": t, "symbol": f"{t}{k}", "lot": 65, "ltp": 100.0, "oi": 1000.0, "oi_chg": 10.0, "buildup": "Long Build-up",
                     "i_buildup": "n/a", "i_oi_chg": 5.0, "i30_oi_chg_pct": 3.2, "depth_imb": 0.4, "vs_vwap_pct": -1.5})
chain = pd.DataFrame(rows)
shown = chain
ns["_render_chain_panel"](chain, shown, 24000.0, 24010.0, "buildup", False, 6, 50, "NIFTY", None, {}, dt.date(2026, 12, 8), T.NOW, {})
df = st.frames[0].data
print(list(df.columns))
assert {"CE OI 30m %", "PE OI 30m %", "CE depth", "PE vs VWAP %"} <= set(df.columns) and len(df) == 3 and df["CE OI 30m %"].iloc[0] == 3.2
st.frames[0].to_html()           # the formatters must not raise
html_ = ns["_vix_card"]({"vix": {"ltp": 14.2, "change_pct": -2.0, "regime": "NORMAL"}})
assert "India VIX" in html_ and "14.20" in html_
assert "n/a" in ns["_vix_card"]({})
print("CHAIN PANEL SMOKE OK")
