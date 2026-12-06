"""Backtest engine test with a synthetic Kite: trending days must produce calls, CSVs must be written, and the maths must add up."""
import datetime as dt, os, tempfile, math
import pandas as pd
import option_chain as oc
import backtest as bt
bt._sleep_pace = lambda *a, **k: None          # no rate-limit sleeping against a fake Kite

IST = oc.IST
NOW = dt.datetime(2026, 12, 4, 16, 0, tzinfo=IST)               # Friday after the close
EXPIRY = dt.date(2026, 12, 8)
DAYS = [dt.date(2026, 11, 30), dt.date(2026, 12, 1), dt.date(2026, 12, 2), dt.date(2026, 12, 3), dt.date(2026, 12, 4)]
passed = failed = 0
def check(name, cond, extra=""):
    global passed, failed
    passed += bool(cond); failed += (not cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

def path(day):
    """Index close per 5-min bar: Dec 1 trends up, Dec 2 trends down, other days drift flat."""
    n, px, out = 75, 24000.0, []
    shape = {dt.date(2026, 12, 1): 1, dt.date(2026, 12, 2): -1, dt.date(2026, 12, 3): 1}.get(day, 0)
    for i in range(n):
        if shape and 6 <= i < 40:
            px *= 1 + shape * 0.0006
        elif i > 40:
            px *= 1 + shape * 0.00005
        out.append(px)
    return out

class Kite:
    def __init__(s): s.hist_calls = 0
    def instruments(s, ex):
        rows = []
        for k in range(22500, 25600, 50):
            for t in ("CE", "PE"):
                rows.append({"name": "NIFTY", "instrument_type": t, "tradingsymbol": f"NIFTY{k}{t}", "instrument_token": k * 10 + (1 if t == "CE" else 2),
                             "strike": float(k), "expiry": EXPIRY, "lot_size": 65})
        return rows
    def quote(s, keys):
        return {k: {"instrument_token": 256265, "last_price": 24000.0, "ohlc": {"close": 24000.0}} for k in keys}
    def historical_data(s, token, a, b, interval, oi=False):
        s.hist_calls += 1
        out = []
        if token != 256265 and (token // 10) % 100 == 0 and token // 10 > 24000 and getattr(s, "gaps", False):
            return []                                   # contract listed later: Kite has no candles for it
        for di, day in enumerate(DAYS):
            if day < a.date() or day > b.date():
                continue
            px = path(day)
            for i, p in enumerate(px):
                start = dt.datetime.combine(day, dt.time(9, 15), IST) + dt.timedelta(minutes=5 * i)
                if token == 256265:
                    out.append({"date": start, "open": p, "high": p * 1.0003, "low": p * 0.9997, "close": p, "volume": 0})
                    continue
                k, typ = token // 10, "CE" if token % 10 == 1 else "PE"
                yrs = max((dt.datetime.combine(EXPIRY, dt.time(15, 30)) - start.replace(tzinfo=None)).total_seconds() / 31557600, 1e-4)
                prem = oc.black_scholes_price(p, float(k), yrs, 0.06, 0.14, typ)
                if prem < 0.5:
                    continue
                oi_v = 100000 * (1 + (0.01 * i if abs(path(day)[-1] - 24000) > 1 else 0.0)) * (1 + 2.0 * math.exp(-abs(k - (25200 if typ == 'CE' else 22800)) / 250) + 0.3 * math.exp(-abs(k - 24000) / 300))
                out.append({"date": start, "open": prem, "high": prem * 1.02, "low": prem * 0.98, "close": prem, "volume": 500, "oi": oi_v})
        return out

res = bt.run_backtest(Kite(), indices=("NIFTY",), days=4, max_dte=7, now=NOW, assumed_spread_pct=0.5)
s, t = res["summary"], res["trades"]
print(bt.summary_text(res))
print(res["notes"])
check("engine ran and replayed days", len(res["coverage"]) >= 3 and (res["coverage"]["bars"] > 0).any())
check("ATM contract present on most bars", (res["coverage"]["bars_with_atm"] / res["coverage"]["bars"].clip(lower=1)).max() > 0.8)
check("calls were issued on the trending days", s["calls_issued"] >= 1, f"issued={s['calls_issued']}")
if s["calls_issued"]:
    done = t[~t["status"].isin(oc._OPEN)]
    check("every call is closed with a net P&L", len(done) == len(t) and t["pnl_net_per_lot"].notna().all())
    check("wins + losses + scratch = trades", s["wins"] + s["losses"] + s["scratch"] == s["trades"])
    check("net P&L = sum of the CSV rows", abs(s["net_pnl_per_lot"] - t["pnl_net_per_lot"].sum()) < 0.5)
    check("entries inside 9:30-15:00 and exits by 15:00", all("09:30" <= x <= "15:00" for x in t["time"]) and all(x <= "15:05:00" for x in t["exit_time"]))
    check("bullish day buys CE, bearish day buys PE", all((r["type"] == "CE") == (r["direction"] == "BULLISH") for _, r in t.iterrows()))
    check("costs were charged", (t["estimated_cost_per_lot"] > 0).all())
    check("net = gross - costs", ((t["pnl_gross_per_lot"] - t["estimated_cost_per_lot"] - t["pnl_net_per_lot"]).abs() < 0.02).all())
    print(t[["date", "time", "index", "direction", "strike", "entry", "exit_price", "status", "pnl_net_per_lot"]].to_string())
d = tempfile.mkdtemp()
paths = bt.save_csvs(res, d)
check("three CSVs written and readable", all(os.path.getsize(p) > 0 for p in paths.values()) and len(pd.read_csv(paths["summary"])) > 3)
# constants are restored and the confirmation mode matters
check("CALL_CONFIRM_S restored after the run", oc.CALL_CONFIRM_S == 60)
res2 = bt.run_backtest(Kite(), indices=("NIFTY",), days=4, max_dte=7, now=NOW, confirm="immediate")
check("immediate mode runs too", res2["summary"]["calls_issued"] >= res["summary"]["calls_issued"], f"{res2['summary']['calls_issued']} vs {res['summary']['calls_issued']}")
res3 = bt.run_backtest(Kite(), indices=("NIFTY",), days=4, max_dte=2, now=NOW)
check("max_dte filter skips far days and says so", (res3["coverage"]["note"].str.startswith("skipped")).any())
kg = Kite(); kg.gaps = True
res4 = bt.run_backtest(kg, indices=("NIFTY",), days=4, max_dte=7, now=NOW)
check("contracts with no history (listed later) do not crash the replay", len(res4["coverage"]) >= 3 and res4["summary"]["calls_issued"] >= 0)
print(f"\n{passed}/{passed + failed} checks passed")
raise SystemExit(1 if failed else 0)
