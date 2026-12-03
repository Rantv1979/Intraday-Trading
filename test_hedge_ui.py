import ast, sys, os, math, time, types, datetime as dt
sys.path.insert(0, sys.argv[1])
import pandas as pd, option_chain as oc, hedge as hg
src = open(os.path.join(sys.argv[1], "trading_app_updated.py"), encoding="utf-8").read()
tree = ast.parse(src)
names = {"_render_hedge", "_render_hedge_plan", "_oc_quote_gap", "_style_plan", "_plan_fmt", "_kite_margin"}
code = "\n".join(ast.get_source_segment(src, n) for n in tree.body
                 if (isinstance(n, ast.FunctionDef) and n.name in names) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_PLAN_COLORS"))
log = []
class Ctx:
    def __enter__(s): return s
    def __exit__(s, *a): return False
class St:
    def columns(s, n, **k): return [St() for _ in range(n if isinstance(n, int) else len(n))]
    def expander(s, *a, **k): return Ctx()
    amount_override = None
    def number_input(s, label, **k):
        if St.amount_override and label.startswith("Exposure"): return St.amount_override
        return k.get("value")
    def radio(s, label, options, index=0, **k): return options[index]
    def selectbox(s, label, options, index=0, **k): return options[index]
    button_return = False
    def button(s, label, **k): return St.button_return
    def success(s, t): log.append(("ok", t))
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
        def quote(s, keys): return {k_: {"last_price": round(hg.intrinsic("PE" if k_.endswith("PE") else "CE", atm, spot) + 190, 2)} for k_ in keys}
        def basket_order_margins(s, orders, consider_positions=True):
            assert all(o["quantity"] % lot == 0 and o["price"] > 0 for o in orders)
            tot = [250000 * len(orders)] * len(orders)
            return {"initial": {"total": sum(tot)}, "final": {"total": 60000}, "orders": [{"total": t} for t in tot]}
    class K2:
        def quote(s, keys): return K().quote(keys)
    view = {"direction": "BEARISH", "strength": "Moderate", "support": atm - 6 * step, "resistance": atm + 8 * step, "score": -0.5}
    for override in (None, 200000):
        St.amount_override = override; log.clear()
        g["_render_hedge"]({}, K(), idx, chain, spot, float(atm), step, view, near, contracts, [near, far], now)
        warn = [x for x in log if x[0] == "warn"]
        info = [x for x in log if x[0] == "info"]
        dfs = [x[1] for x in log if x[0] == "df"]
        cards = [x[1] for x in log if x[0] == "md" and "RECOMMENDATION" in x[1]]
        print(idx, "override", override, "| tables", len(dfs), "| cards", len(cards), "| warn", [w[1][:60] for w in warn])
        assert not info
        plan = [d for d in dfs if hasattr(d, "data")]; assert len(plan) == 1
        pdf = plan[0].data
        html = plan[0].to_html().replace(" ", "")
        assert "background-color:#1e3a5f" in html and "background-color:#3b2f0b" in html and "background-color:#0f4f55" in html
        assert {"Protection", "Collar", "Debit spread", "Calendar"} <= set(pdf["Type"]) and pdf["When to adjust"].str.len().min() > 40
        assert (pdf["Type"] == "Calendar").sum() >= 3 and pdf["Margin"].notna().all() and (pdf["Lots in budget"] >= 0).all()
        assert all(c in pdf.columns for c in ("Strikes", "Expiry", "Cost / lot (₹)", "Margin", "When to adjust"))
        if override is None:
            assert len(cards) == 1 and not warn and len(dfs) == 3, (len(cards), warn, len(dfs))
            assert "Protective" in cards[0] and list(dfs[0].index) == ["Without hedge", "With hedge"]
        else:
            assert not cards and len(warn) == 1 and "smaller than one" in warn[0][1] and len(dfs) == 2
    St.amount_override = None
# margin button: success path shows hedge-benefit margin below the sum of the legs; error path when the API is missing
args = (idx, chain, spot, float(atm), step, view, near, contracts, [near, far], now)
St.button_return = True; St.amount_override = None; log.clear()
g["_render_hedge"]({}, K(), *args)
ok = [x[1] for x in log if x[0] == "ok"]
assert len(ok) == 1 and "₹60,000" in ok[0] and "₹250,000" in ok[0] or "₹500,000" in ok[0], ok
print("margin ok:", ok[0][:110])
log.clear(); g["_render_hedge"]({}, K2(), *args)
w = [x[1] for x in log if x[0] == "warn"]
assert any("Could not get the margin" in t and "update it" in t for t in w), w
# state persists the last margin result between refreshes (button not pressed again)
St.button_return = False; keep = {}; St.button_return = True; g["_render_hedge"](keep, K(), *args); St.button_return = False; log.clear()
g["_render_hedge"](keep, K(), *args); assert any(x[0] == "ok" for x in log)
St.button_return = False
print("HEDGE UI OK")
