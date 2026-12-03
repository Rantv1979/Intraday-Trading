import ast, sys, os, math, time, types, datetime as dt
sys.path.insert(0, sys.argv[1])
import pandas as pd, option_chain as oc, hedge as hg
src = open(os.path.join(sys.argv[1], "trading_app_updated.py"), encoding="utf-8").read()
tree = ast.parse(src)
code = "\n".join(ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"_render_hedge", "_oc_quote_gap"})
log = []
class Ctx:
    def __enter__(s): return s
    def __exit__(s, *a): return False
class St:
    def columns(s, n, **k): return [St() for _ in range(n if isinstance(n, int) else len(n))]
    def expander(s, *a, **k): return Ctx()
    def number_input(s, label, **k): return k.get("value")
    def radio(s, label, options, index=0, **k): return options[index]
    def selectbox(s, label, options, index=0, **k): return options[index]
    def dataframe(s, df, **k): log.append(("df", df))
    def metric(s, label, value, *a, **k): log.append(("metric", label, value))
    def markdown(s, t, **k): log.append(("md", t))
    def caption(s, t, **k): log.append(("cap", t))
    def info(s, t): log.append(("info", t))
    def warning(s, t): log.append(("warn", t))
fake_time = types.SimpleNamespace(time=time.time, sleep=lambda x: None)
g = {"st": St(), "pd": pd, "oc": oc, "hg": hg, "time": fake_time}
exec(code, g)
IST = dt.timezone(dt.timedelta(hours=5, minutes=30)); now = dt.datetime(2026, 12, 3, 11, 0, tzinfo=IST)
for idx, spot, step, lot, name in (("NIFTY", 25500.0, 50, 65, "NIFTY"), ("BANKNIFTY", 58000.0, 100, 30, "BANKNIFTY")):
    near, far = dt.date(2026, 12, 8), dt.date(2026, 12, 15)
    atm = round(spot / step) * step
    ks = [atm + i * step for i in range(-14, 15)]
    chain = pd.DataFrame([{"strike": float(k), "type": t, "symbol": f"{name}N{int(k)}{t}", "lot": lot,
                           "ltp": round(hg.intrinsic(t, k, spot) + 140 * math.exp(-abs(k - spot) / (5 * step)), 2)} for k in ks for t in ("CE", "PE")])
    contracts = pd.DataFrame([{"tradingsymbol": f"{name}{e:%d}{int(k)}{t}", "strike": float(k), "instrument_type": t, "expiry": e}
                              for e in (near, far) for k in ks for t in ("CE", "PE")])
    class K:
        def quote(s, keys): return {keys[0]: {"last_price": round(hg.intrinsic("PE", atm, spot) + 190, 2)}}
    view = {"direction": "BEARISH", "strength": "Moderate", "support": atm - 6 * step, "resistance": atm + 8 * step, "score": -0.5}
    log.clear()
    g["_render_hedge"]({}, K(), idx, chain, spot, float(atm), step, view, near, contracts, [near, far], now)
    warn = [x for x in log if x[0] in ("warn", "info")]
    dfs = [x[1] for x in log if x[0] == "df"]
    print(idx, "tables:", len(dfs), "metrics:", [x[2] for x in log if x[0] == "metric"], "warn/info:", warn)
    assert len(dfs) == 3 and not warn, warn
    assert "Structure" in dfs[0].columns and (dfs[0]["Lots in capital"] >= 0).all() and len(dfs[1]) == len(dfs[0])
    assert list(dfs[2].columns) == ["-3%", "-2%", "-1%", "0%", "+1%", "+2%", "+3%"]
print("HEDGE UI OK")
