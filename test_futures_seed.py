"""Tests for index-futures build-up and intraday OI history seeding (no network, fake Kite)."""
import ast, time, datetime as dt
import pandas as pd
import option_chain as oc

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NOW = dt.datetime(2026, 12, 7, 11, 0, 20, tzinfo=IST)          # a Monday, 11:00:20 IST
passed = failed = 0
def check(name, cond, extra=""):
    global passed, failed
    passed += bool(cond); failed += (not cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")

def candles(start_close, start_oi, price_step, oi_step, first="09:15", last="10:55"):
    out, t = [], dt.datetime.combine(NOW.date(), dt.time.fromisoformat(first), IST)
    end = dt.datetime.combine(NOW.date(), dt.time.fromisoformat(last), IST)
    c, o = start_close, start_oi
    while t <= end:
        out.append({"date": t, "open": c, "high": c, "low": c, "close": c, "volume": 100, "oi": o})
        c += price_step; o += oi_step; t += dt.timedelta(minutes=5)
    return out

class Kite:
    def __init__(s, bars=None, boom=False):
        s.calls, s.bars, s.boom = [], bars or {}, boom
    def historical_data(s, token, a, b, interval, oi=False):
        s.calls.append((token, interval, oi))
        if s.boom: raise RuntimeError("429")
        return s.bars.get(token, [])

print("seed_intraday_oi / SnapshotStore")
bars = {111: candles(100.0, 1000, 0.5, 20), 222: candles(50.0, 500, -0.2, 10)}
store, cache, k = oc.SnapshotStore(), {}, Kite(bars)
st = oc.seed_intraday_oi(k, [111, 222], store, cache, NOW, budget_s=5)
check("both contracts seeded in one pass", st["done"] == 2 and len(k.calls) == 2, str(st))
check("historical call asks for 5minute + oi", all(c[1] == "5minute" and c[2] for c in k.calls))
ref10, ref30 = store.reference(111, NOW.timestamp(), 600), store.reference(111, NOW.timestamp(), 1800)
check("10-min reference exists immediately", ref10 is not None and NOW.timestamp() - ref10[0] >= 600)
check("30-min reference exists and is older", ref30 is not None and ref30[0] < ref10[0] and NOW.timestamp() - ref30[0] >= 1800)
check("forming candle excluded (last bar closed <= now)", max(r[0] for r in store.data[111]) <= NOW.timestamp())
k.calls.clear()
oc.seed_intraday_oi(k, [111, 222], store, cache, NOW, budget_s=5)
check("each contract fetched once per day (cached)", k.calls == [])
# budget: only part is fetched per refresh, rest follows
store2, cache2, k2 = oc.SnapshotStore(), {}, Kite({t: candles(10.0, 100, 0.1, 1) for t in range(1, 30)})
st2 = oc.seed_intraday_oi(k2, list(range(1, 30)), store2, cache2, NOW, budget_s=0.8)
check("time budget respected, remainder pending", 0 < st2["done"] < 29 and st2["pending"] > 0, str(st2))
nxt = oc.seed_intraday_oi(k2, list(range(1, 30)), store2, cache2, NOW, budget_s=0.8)
check("next refresh continues where it stopped", nxt["done"] > st2["done"], str(nxt))
# failure and empty history never raise and are retried later, not marked done
oc._SEED_FAILED.clear()
s3, c3 = oc.SnapshotStore(), {}
st3 = oc.seed_intraday_oi(Kite(boom=True), [5], s3, c3, NOW, budget_s=2)
check("API error does not raise and is not cached as done", st3["done"] == 0 and st3["failed"] == 1 and not c3)
oc._SEED_FAILED.clear()
st4 = oc.seed_intraday_oi(Kite({}), [6], oc.SnapshotStore(), {}, NOW, budget_s=2)
check("empty history (market just opened) is not cached as done", st4["done"] == 0)
# live snapshot after seeding keeps working, build_chain uses the seeded reference
contracts = pd.DataFrame([{"tradingsymbol": "NIFTY26DEC24000CE", "instrument_token": 111, "strike": 24000.0,
                           "instrument_type": "CE", "lot_size": 65, "expiry": dt.date(2026, 12, 8)}])
quotes = {"NFO:NIFTY26DEC24000CE": {"last_price": 150.0, "oi": 2400.0, "ohlc": {"close": 140.0}, "volume": 5,
                                    "timestamp": NOW, "depth": {"buy": [{"price": 149.9}], "sell": [{"price": 150.1}]}}}
ch = oc.build_chain(contracts, quotes, "NFO", {111: 900.0}, store, 24000.0, [24000.0], now=NOW.timestamp())
r = ch.iloc[0]
check("chain has intraday (10 min) OI change at first refresh", r["i_oi_chg_pct"] is not None and r["i_oi_chg_pct"] > 0, f"{r['i_oi_chg_pct']}")
check("chain has 30-min OI change + build-up label", r["i30_oi_chg_pct"] is not None and r["i30_buildup"] != "n/a",
      f"{r['i30_oi_chg_pct']:.1f}% {r['i30_buildup']}")

print("futures_view")
FUT = [{"symbol": "NIFTY26DECFUT", "token": 900, "expiry": dt.date(2026, 12, 29), "lot": 65},
       {"symbol": "NIFTY27JANFUT", "token": 901, "expiry": dt.date(2027, 1, 26), "lot": 65}]
def view(ltp, oi, price_step, oi_step, prev_close=24100.0, prev=5_000_000, futs=FUT, nxt_oi=800_000, now=NOW, spot=24120.0):
    q = {"NFO:NIFTY26DECFUT": {"last_price": ltp, "oi": oi, "volume": 1000, "ohlc": {"close": prev_close}, "oi_day_high": oi, "oi_day_low": oi},
         "NFO:NIFTY27JANFUT": {"last_price": ltp + 20, "oi": nxt_oi, "ohlc": {"close": prev_close}}}
    cd = {900: candles(ltp - price_step * 20, oi - oi_step * 20, price_step, oi_step),
          901: candles(ltp, nxt_oi, 0, 0)}
    return oc.futures_view(spot, futs, q, "NFO", {900: prev, 901: 700_000}, cd, now)
v = view(24200.0, 5_100_000, 8.0, 5000)
check("price up + OI up = Long Build-up, BULLISH", v["i_buildup"] == "Long Build-up" and v["direction"] == "BULLISH", f"{v['label']} {v['direction']}")
check("lookback is about 30 minutes", 29 <= v["i_minutes"] <= 36, f"{v['i_minutes']:.1f}")
check("basis = futures - spot", abs(v["basis"] - 80.0) < 1e-6 and abs(v["basis_pct"] - 80 / 24120 * 100) < 1e-9)
check("day change vs previous close / OI", abs(v["price_chg_pct"] - (24200 / 24100 - 1) * 100) < 1e-9 and abs(v["oi_chg_pct"] - 2.0) < 1e-9)
check("far from expiry: near month only", v["combined_expiries"] is False and v["oi"] == 5_100_000)
check("rollover % computed", abs(v["rollover_pct"] - 800_000 / 5_900_000 * 100) < 1e-9)
v = view(24100.0, 5_100_000, -8.0, 5000)
check("price down + OI up = Short Build-up, BEARISH", v["label"] == "Short Build-up" and v["direction"] == "BEARISH")
v = view(24200.0, 5_000_000, 8.0, -5000)
check("price up + OI down = Short Covering, BULLISH", v["label"] == "Short Covering" and v["direction"] == "BULLISH")
v = view(24100.0, 5_000_000, -8.0, -5000)
check("price down + OI down = Long Unwinding, BEARISH", v["label"] == "Long Unwinding" and v["direction"] == "BEARISH")
v = view(24200.0, 5_100_000, 0.0, 0)
check("flat = No clear build, NEUTRAL", v["label"] == "No clear build" and v["direction"] == "NEUTRAL")
near_exp = [dict(FUT[0], expiry=dt.date(2026, 12, 8)), FUT[1]]
v = view(24200.0, 3_000_000, 2.0, 5000, futs=near_exp, prev=3_000_000)
check("expiry within 2 days: near + next OI added (rollover-safe)", v["combined_expiries"] and v["oi"] == 3_800_000, f"{v['oi']}")
check("combined day OI change uses both prior OIs", abs(v["oi_chg_pct"] - (3_800_000 / 3_700_000 - 1) * 100) < 1e-9)
early = NOW.replace(hour=9, minute=40)
v = oc.futures_view(24120.0, FUT, {"NFO:NIFTY26DECFUT": {"last_price": 24150.0, "oi": 5_050_000, "ohlc": {"close": 24100.0}}},
                    "NFO", {900: 5_000_000, 901: None}, {900: candles(24100, 5_000_000, 2, 5000, last="09:30")}, early)
check("early session falls back to a 10+ minute bar", v["i_buildup"] != "n/a" and 10 <= v["i_minutes"] < 30, f"{v['i_minutes']}")
v = oc.futures_view(24120.0, FUT, {"NFO:NIFTY26DECFUT": {"last_price": 24200.0, "oi": 5_100_000, "ohlc": {"close": 24100.0}}},
                    "NFO", {900: 5_000_000}, {}, NOW)
check("no intraday history: falls back to previous-day build-up", v["basis_used"] == "previous day" and v["label"] == "Long Build-up")
v = oc.futures_view(24120.0, FUT, {}, "NFO", {}, {}, NOW)
check("missing quote = MISSING with a reason, no crash", v["status"] == "MISSING" and v["reason"])
check("text summary", "Long Build-up" in oc.futures_text(view(24200.0, 5_100_000, 8.0, 5000)))

print("load_futures / pick_futures")
class K2:
    def instruments(s, ex):
        return [{"name": "NIFTY", "instrument_type": "FUT", "tradingsymbol": "NIFTY27JANFUT", "instrument_token": 901, "expiry": dt.date(2027, 1, 26), "lot_size": 65},
                {"name": "NIFTY", "instrument_type": "FUT", "tradingsymbol": "NIFTY26DECFUT", "instrument_token": 900, "expiry": dt.date(2026, 12, 29), "lot_size": 65},
                {"name": "NIFTY", "instrument_type": "FUT", "tradingsymbol": "NIFTY26NOVFUT", "instrument_token": 899, "expiry": dt.date(2026, 11, 24), "lot_size": 65},
                {"name": "NIFTY", "instrument_type": "CE", "tradingsymbol": "X", "instrument_token": 1, "expiry": dt.date(2026, 12, 8), "lot_size": 65},
                {"name": "BANKNIFTY", "instrument_type": "FUT", "tradingsymbol": "BANKNIFTY26DECFUT", "instrument_token": 800, "expiry": dt.date(2026, 12, 29), "lot_size": 30}]
f = oc.load_futures(K2(), "NIFTY")
check("only NIFTY futures, sorted by expiry", [x["token"] for x in f] == [899, 900, 901])
check("expired contract dropped, next two kept", [x["token"] for x in oc.pick_futures(f, NOW.date())] == [900, 901])


print("quote extras + VIX")
q = {"depth": {"buy": [{"quantity": 300}, {"quantity": 100}], "sell": [{"quantity": 100}]}}
check("depth imbalance", abs(oc.depth_imbalance(q) - 0.6) < 1e-9 and oc.depth_imbalance({}) is None)
v = oc.parse_vix({oc.VIX_KEY: {"last_price": 11.5, "ohlc": {"close": 11.0}}})
check("VIX parsed with regime", v["ltp"] == 11.5 and abs(v["change_pct"] - 4.545454) < 1e-3 and v["regime"].startswith("LOW"))
check("VIX high / normal / missing", oc.parse_vix({oc.VIX_KEY: {"last_price": 20.0}})["regime"].startswith("HIGH")
      and oc.parse_vix({oc.VIX_KEY: {"last_price": 15.0}})["regime"] == "NORMAL" and oc.parse_vix({})["data_quality"] == "MISSING")
quotes["NFO:NIFTY26DEC24000CE"].update({"average_price": 125.0, "oi_day_high": 2500, "oi_day_low": 900, "buy_quantity": 900, "sell_quantity": 300,
                                         "depth": {"buy": [{"price": 149.9, "quantity": 200}], "sell": [{"price": 150.1, "quantity": 100}]}})
r = oc.build_chain(contracts, quotes, "NFO", {111: 900.0}, store, 24000.0, [24000.0], now=NOW.timestamp()).iloc[0]
check("chain carries VWAP deviation, depth imbalance, OI day range", abs(r["vs_vwap_pct"] - 20.0) < 1e-9 and abs(r["depth_imb"] - 1 / 3) < 1e-9
      and r["oi_day_high"] == 2500 and r["total_buy_qty"] == 900)

print("signal book records the futures read (signal only)")
import inspect
check("maybe_issue accepts fut", "fut" in inspect.signature(oc.SignalBook.maybe_issue).parameters)
check("module version / health", oc.MODULE_VERSION == "2.5.0" and "futures_buildup" in oc.module_health()["analytics"])
print(f"\n{passed}/{passed + failed} checks passed")
if __name__ == "__main__":
    raise SystemExit(1 if failed else 0)
