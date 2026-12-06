"""
Tests for the scanner changes: shared entry rules (BUY/SELL symmetry), live-vs-backtest parity, A/B/WATCH grades,
the strict-vs-soft quality filter, and the backtest-gate "not enough evidence" watchlist.

Streamlit and Kite are not needed: the functions under test are pulled out of trading_app_updated.py with `ast` and run
against small fakes.   Run:  python test_strategy_rules.py [folder containing the .py files]
"""
import ast, math, random, sys, types
from collections import Counter
import datetime as dt
import numpy as np
import pandas as pd

HERE = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, HERE)
import backtest_gate as bg
import strategy_rules as sr

PASS = []
def check(name, cond, detail=""):
    PASS.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    assert cond, name

SRC = open(f"{HERE}/trading_app_updated.py", encoding="utf-8").read()
TREE = ast.parse(SRC)

def top(name):
    return next(n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)

def pick_class(cls_name, methods=None, new_name=None):
    cls = top(cls_name)
    body = [n for n in cls.body if methods is None or (isinstance(n, ast.FunctionDef) and n.name in methods)]
    return ast.ClassDef(new_name or cls_name, [], [], body, [])

def load(nodes, ns):
    mod = ast.Module(list(nodes), [])
    ast.fix_missing_locations(mod)
    exec(compile(mod, "trading_app_updated.py", "exec"), ns)

class FakeLogger:
    def error(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass

NS = {"sr": sr, "bg": bg, "pd": pd, "np": np, "math": math, "logger": FakeLogger(), "Counter": Counter, "dt": dt, "time": __import__("time"),
      "HIGH_ACCURACY_STRATEGIES": {"Multi_Confirmation": {"name": "Multi-Confirmation Ultra"}, "Enhanced_EMA_VWAP": {"name": "Enhanced EMA-VWAP"},
                                   "Volume_Breakout": {"name": "Volume Weighted Breakout"}},
      "REVERSION_STRATEGIES": {"RSI_MeanReversion", "Bollinger_Reversion", "RSI_Overbought", "Bollinger_Rejection", "Trend_Reversal", "RSI_Divergence"},
      "MAX_SIGNAL_DRIFT_R": 0.5, "MAX_CANDLE_AGE_MIN": 20, "SURFACE_UNPROVEN_SIGNALS": True}
load([top("SignalQualityFilter")], NS)
load([pick_class("RealBacktestEngine", {"_entry_condition"})], NS)
load([top("merge_scan_diag")], NS)
entry_condition = NS["RealBacktestEngine"]._entry_condition


# --------------------------------------------------------------------------------------------- 1. rules
M = 200.0
def mirror(args):
    """Flip a market upside-down: price p -> 200 - p, RSI -> 100 - RSI, MACD -> -MACD. BUY must become SELL and the reverse."""
    ema8, ema21, ema50, close, vwap, rsi, vol, vol_avg, adx, macd, macds = args
    return (M - ema8, M - ema21, M - ema50, M - close, M - vwap, 100 - rsi, vol, vol_avg, adx, -macd, -macds)

def rules_tests():
    print("\n1. Shared entry rules")
    bull_mc = (105, 103, 100, 104.5, 103.5, 60, 200, 100, 30, 0.8, 0.5)
    check("Multi_Confirmation BUY", sr.multi_confirmation_side(*bull_mc) == "BUY")
    check("Multi_Confirmation SELL on the mirrored market (it used to be BUY-only)", sr.multi_confirmation_side(*mirror(bull_mc)) == "SELL")
    bull_ev = (105, 103, 100, 104.5, 104.0, 55, 150, 100)
    check("Enhanced_EMA_VWAP BUY", sr.ema_vwap_side(*bull_ev) == "BUY")
    check("Enhanced_EMA_VWAP SELL on the mirrored market",
          sr.ema_vwap_side(M - 105, M - 103, M - 100, M - 104.5, M - 104.0, 45, 150, 100) == "SELL")

    def old_enhanced(ema8, ema21, ema50, close, vwap, rsi, vol, vol_avg):      # the previous rule, copied from the old code
        if abs(close - vwap) / vwap < 0.02 and ema8 > ema21 and vol > vol_avg * 1.3 and 45 < rsi < 65:
            return "BUY" if ema21 > ema50 else "SELL"
    bug = (105, 103, 106, 104.5, 104.0, 55, 150, 100)       # fast EMA above slow EMA, but ema21 below ema50
    check("old rule issued a SELL while ema8 > ema21 (the bug)", old_enhanced(*bug) == "SELL")
    check("new rule: no trade for that mixed picture", sr.ema_vwap_side(*bug) is None)
    check("new rule: genuine downtrend (ema8 < ema21 < ema50) with RSI 40 gives SELL",
          sr.ema_vwap_side(98, 100, 103, 97.5, 98.0, 40, 150, 100) == "SELL")

    # every threshold bites
    base = list(bull_mc)
    for idx, bad, why in ((6, 140, "volume 1.4x"), (8, 24, "ADX 24"), (5, 70, "RSI 70"), (5, 50, "RSI 50"), (9, 0.4, "MACD below signal")):
        t = list(base); t[idx] = bad
        check(f"Multi_Confirmation BUY blocked by {why}", sr.multi_confirmation_side(*t) is None)
    check("Enhanced_EMA_VWAP blocked when price is 2% from VWAP", sr.ema_vwap_side(105, 103, 100, 106.2, 104.0, 55, 150, 100) is None)
    check("bad inputs (NaN / None / zero average volume) give None, not an exception",
          sr.multi_confirmation_side(float("nan"), 1, 1, 1, 1, 50, 1, 1, 30, 1, 1) is None
          and sr.ema_vwap_side(None, 1, 1, 1, 1, 50, 1, 1) is None and sr.ema_vwap_side(2, 1.5, 1, 1, 1, 50, 5, 0) is None)

    # property test: mirror symmetry over 4000 random markets
    rnd, mism = random.Random(7), 0
    for _ in range(4000):
        vw = rnd.uniform(95, 105)           # close stays within 1% of VWAP so the 2% distance test is nowhere near its edge
        a = (rnd.uniform(90, 110), rnd.uniform(90, 110), rnd.uniform(90, 110), vw + rnd.uniform(-1, 1), vw,
             rnd.uniform(20, 80), rnd.uniform(50, 300), 100.0, rnd.uniform(10, 45), rnd.uniform(-1, 1), rnd.uniform(-1, 1))
        flip = {"BUY": "SELL", "SELL": "BUY", None: None}
        if sr.multi_confirmation_side(*mirror(a)) != flip[sr.multi_confirmation_side(*a)]:
            mism += 1
        e = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
        em = (M - e[0], M - e[1], M - e[2], M - e[3], M - e[4], 100 - e[5], e[6], e[7])
        if sr.ema_vwap_side(*em) != flip[sr.ema_vwap_side(*e)]:
            mism += 1
    check("4000 random markets: flipping the market flips BUY <-> SELL exactly (both rules)", mism == 0, f"{mism} mismatches")

    print("\n2. Grades")
    check("grade bands: 49 none, 50 WATCH, 64 WATCH, 65 B, 79 B, 80 A, 100 A",
          [sr.grade_signal(x) for x in (49, 50, 64, 65, 79, 80, 100)] == [None, "WATCH", "WATCH", "B", "B", "A", "A"])
    check("missing / NaN score has no grade", sr.grade_signal(None) is None and sr.grade_signal(float("nan")) is None)
    check("only A and B are tradable", sr.is_tradable_grade("A") and sr.is_tradable_grade("B") and not sr.is_tradable_grade("WATCH") and not sr.is_tradable_grade(None))

    print("\n3. Backtest gate: not enough evidence is not the same as a bad edge")
    win = {"net_r": 1.0, "reason": "TARGET", "both_touched": False}
    lose = {"net_r": -1.0, "reason": "STOP", "both_touched": False}
    check("no trades -> INSUFFICIENT", bg.evaluate([]).status() == "INSUFFICIENT")
    check("3 winning trades -> INSUFFICIENT (not PASS, not BLOCKED)", bg.evaluate([win] * 3).status() == "INSUFFICIENT" and not bg.evaluate([win] * 3).passed)
    check("8 losing trades -> BLOCKED (judged and failed)", bg.evaluate([lose] * 8).status() == "BLOCKED" and not bg.evaluate([lose] * 8).insufficient)
    check("8 winning trades -> PASS", bg.evaluate([win] * 8).status() == "PASS")
    check("the reason text is unchanged", bg.evaluate([win] * 3).reason == "only 3 simulated trades (need 5)")


# --------------------------------------------------------------------------------------------- 3. replay parity
def parity_tests():
    print("\n4. Live rule == backtest rule")
    rnd, bad = random.Random(11), 0
    for _ in range(3000):
        row = {"EMA8": rnd.uniform(90, 110), "EMA21": rnd.uniform(90, 110), "EMA50": rnd.uniform(90, 110), "RSI14": rnd.uniform(20, 80),
               "Close": rnd.uniform(95, 105), "VWAP": rnd.uniform(95, 105), "ADX": rnd.uniform(10, 45), "MACD": rnd.uniform(-1, 1),
               "MACD_Signal": rnd.uniform(-1, 1), "Volume": rnd.uniform(50, 300), "Vol_Avg": 100.0}
        r = row
        if entry_condition("Multi_Confirmation", r, None) != sr.multi_confirmation_side(
                r["EMA8"], r["EMA21"], r["EMA50"], r["Close"], r["VWAP"], r["RSI14"], r["Volume"], r["Vol_Avg"], r["ADX"], r["MACD"], r["MACD_Signal"]):
            bad += 1
        if entry_condition("Enhanced_EMA_VWAP", r, None) != sr.ema_vwap_side(
                r["EMA8"], r["EMA21"], r["EMA50"], r["Close"], r["VWAP"], r["RSI14"], r["Volume"], r["Vol_Avg"]):
            bad += 1
    check("3000 random bars: the replay returns exactly what the shared rules return", bad == 0, f"{bad} differences")
    # replay can now SELL on both strategies
    sell_row = {"EMA8": 98, "EMA21": 100, "EMA50": 103, "RSI14": 40, "Close": 97.5, "VWAP": 98.0, "ADX": 30, "MACD": -0.8, "MACD_Signal": -0.5,
                "Volume": 200, "Vol_Avg": 100}
    check("replay SELLs Multi_Confirmation and Enhanced_EMA_VWAP in a downtrend",
          entry_condition("Multi_Confirmation", sell_row, None) == "SELL" and entry_condition("Enhanced_EMA_VWAP", sell_row, None) == "SELL")
    # the two names with no live rule no longer copy another strategy's rule (that gave identical rows in the Backtest tab)
    td = dict(sell_row, RSI14=75.0, EMA8=1, EMA21=2)
    check("RSI_Divergence has no rule of its own: it no longer mirrors Trend_Reversal",
          entry_condition("Trend_Reversal", td, 78.0) == "SELL" and entry_condition("RSI_Divergence", td, 78.0) is None)
    mm = {"EMA8": 105, "EMA21": 103, "EMA50": 100, "RSI14": 55, "Close": 104.5, "VWAP": 104.0, "ADX": 30, "MACD": 1, "MACD_Signal": 0.5, "Volume": 100, "Vol_Avg": 100}
    check("MACD_Trend has no rule of its own: it no longer mirrors MACD_Momentum",
          entry_condition("MACD_Momentum", mm, None) == "BUY" and entry_condition("MACD_Trend", mm, None) is None)


# --------------------------------------------------------------------------------------------- 4. live generator
def frame(n=80, **last):
    """A flat-ish 15m series whose LAST row carries the values we want."""
    idx = pd.date_range("2026-12-07 09:15", periods=n, freq="15min", tz="Asia/Kolkata")
    df = pd.DataFrame({"Close": 100.0, "EMA8": 100.0, "EMA21": 100.0, "EMA50": 100.0, "RSI14": 50.0, "VWAP": 100.0, "Volume": 100.0,
                       "MACD": 0.0, "MACD_Signal": 0.0, "ADX": 20.0, "ATR": 1.0, "Support": 95.0, "Resistance": 105.0,
                       "BB_Upper": 110.0, "BB_Lower": 90.0, "HTF_Trend": 0}, index=idx)
    for k, v in last.items():
        df.iloc[-1, df.columns.get_loc(k)] = v
    return df

def generator_tests():
    print("\n5. Live generator (generate_high_accuracy_signals)")
    cls = pick_class("MultiStrategyIntradayTrader", {"generate_high_accuracy_signals"}, "G")
    ns = dict(NS)
    load([cls], ns)
    g = ns["G"]()
    g.strategy_performance = {"Multi_Confirmation": {"signals": 0}, "Enhanced_EMA_VWAP": {"signals": 0}, "Volume_Breakout": {"signals": 0}}
    g.calculate_support_resistance = lambda sym, price: (price * 0.9, price * 1.1)
    def tgt(price, action, atr, p2, s, r):          # fixed 3R geometry: rr = 3
        return (price * 1.03, price * 0.99) if action == "BUY" else (price * 0.97, price * 1.01)
    g.calculate_improved_stop_target = tgt

    up = frame(EMA8=105, EMA21=103, EMA50=100, Close=104.5, VWAP=104.0, RSI14=60, Volume=200, ADX=30, MACD=0.8, MACD_Signal=0.5)
    sigs = {s["strategy"]: s["action"] for s in g.generate_high_accuracy_signals("X.NS", up)}
    check("uptrend: Multi_Confirmation BUY and Enhanced_EMA_VWAP BUY", sigs.get("Multi_Confirmation") == "BUY" and sigs.get("Enhanced_EMA_VWAP") == "BUY", str(sigs))
    down = frame(EMA8=98, EMA21=100, EMA50=103, Close=97.5, VWAP=98.0, RSI14=40, Volume=200, ADX=30, MACD=-0.8, MACD_Signal=-0.5)
    sigs = {s["strategy"]: s["action"] for s in g.generate_high_accuracy_signals("X.NS", down)}
    check("downtrend: both now SELL (Multi_Confirmation never did before)", sigs.get("Multi_Confirmation") == "SELL" and sigs.get("Enhanced_EMA_VWAP") == "SELL", str(sigs))
    mixed = frame(EMA8=105, EMA21=103, EMA50=106, Close=104.5, VWAP=104.0, RSI14=55, Volume=150, ADX=30, MACD=0.8, MACD_Signal=0.5)
    got = g.generate_high_accuracy_signals("X.NS", mixed)
    check("fast EMA above slow but ema21 below ema50: no SELL any more", not [s for s in got if s["action"] == "SELL"], str([(s['strategy'], s['action']) for s in got]))
    flat = g.generate_high_accuracy_signals("X.NS", frame())
    check("flat market: nothing", flat == [])
    check("signals carry volume_ratio for ranking", all("volume_ratio" in s for s in g.generate_high_accuracy_signals("X.NS", up)
                                                       if s["strategy"] in ("Multi_Confirmation", "Enhanced_EMA_VWAP")))


# --------------------------------------------------------------------------------------------- 5. quality filter
class DM:
    def __init__(self, frames): self.frames = frames
    def get_signal_data(self, sym): return self.frames.get(sym)

def filter_tests():
    print("\n6. Quality filter: hard for trend strategies, soft for breakouts")
    F = NS["SignalQualityFilter"]
    # price above VWAP, EMAs NOT stacked, ADX 15, volume 2x: a breakout setup
    brk = frame(Close=106.0, EMA8=104.0, EMA21=105.0, EMA50=103.0, VWAP=104.0, RSI14=58.0, ADX=15.0, Volume=200.0)
    dm = DM({"B.NS": brk, "T.NS": brk})
    def sig(sym, strat):
        return {"symbol": sym, "action": "BUY", "strategy": strat, "confidence": 0.82, "risk_reward": 2.6, "score": 8, "entry": 106.0}
    why = Counter()
    out = F.filter_high_quality_signals([sig("B.NS", "Volume_Breakout"), sig("T.NS", "MACD_Momentum")], dm, require_adx=True, diag=why, rejected=None)
    names = [s["strategy"] for s in out]
    check("Volume_Breakout is NOT thrown out for unstacked EMAs / ADX 15", "Volume_Breakout" in names, str(dict(why)))
    check("a trend strategy in the same picture is still rejected (EMAs not aligned)", "MACD_Momentum" not in names and why.get("EMAs not aligned") == 1)
    vb = next(s for s in out if s["strategy"] == "Volume_Breakout")
    check("the breakout carries a quality score and a grade; the weak trend picture lowers its score (soft)",
          isinstance(vb["quality_score"], int) and vb["grade"] == sr.grade_signal(vb["quality_score"]), f"quality {vb['quality_score']} grade {vb['grade']}")
    strong = frame(Close=106.0, EMA8=105.0, EMA21=103.0, EMA50=100.0, VWAP=104.0, RSI14=55.0, ADX=15.0, Volume=300.0)
    out2 = F.filter_high_quality_signals([sig("S.NS", "Volume_Breakout")], DM({"S.NS": strong}), require_adx=True, diag=Counter(), rejected=None)
    check("a well-aligned breakout scores higher than the unaligned one (alignment is rewarded, not required)",
          out2 and out2[0]["quality_score"] > vb["quality_score"], f"{out2[0]['quality_score']} vs {vb['quality_score']}" if out2 else "filtered out")
    out3 = F.filter_high_quality_signals([sig("S.NS", "EMA_VWAP_Confluence")], DM({"S.NS": strong}), require_adx=True, diag=(w3 := Counter()), rejected=None)
    check("a trend strategy with ADX 15 is still rejected by the ADX rule", not out3 and w3.get("ADX < 25") == 1, str(dict(w3)))


# --------------------------------------------------------------------------------------------- 6. pipeline
def pipeline_tests():
    print("\n7. Scan pipeline: gate result decides trade / watchlist / reject, grades and counts are reported")
    cls = pick_class("MultiStrategyIntradayTrader", {"generate_quality_signals", "_signal_row"}, "P")
    ns = dict(NS)
    class FakeSt:
        def __getattr__(self, n):
            return lambda *a, **k: types.SimpleNamespace(empty=lambda: None, text=lambda *x: None, progress=lambda *x: None) if n in ("progress", "empty") else None
    ns.update(st=FakeSt(), NIFTY_50=["PASS.NS", "THIN.NS", "BAD.NS"], NIFTY_100=[], NIFTY_MIDCAP_150=[], FNO_STOCKS=[], ALL_STOCKS=[],
              now_indian=lambda: dt.datetime(2026, 12, 7, 11, 0, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30))),
              market_open=lambda: True, signal_context=lambda *a, **k: {}, YF_LIVE_DATA_OK=True, CONTEXT_FIELDS=())
    load([cls], ns)
    t = ns["P"]()
    t.risk_per_trade = 1000
    good = frame(Close=106.0, EMA8=105.0, EMA21=103.0, EMA50=100.0, VWAP=104.0, RSI14=55.0, ADX=30.0, Volume=300.0)
    good.attrs.update(candle_time=ns["now_indian"]() - dt.timedelta(minutes=15), last_price=106.0, source="test")
    class KM:
        stats = Counter(); error_samples = []; is_authenticated = True; last_error = ""
        def get_instrument_token(self, s): return 1
    class Data:
        kite_manager = KM()
        def get_market_regime(self): return "TRENDING"
        def get_index_snapshot(self, s): return {"change_pct": 0.1, "last": 14.0}
        def get_signal_data(self, s): return good
        def _data_mode(self): return "test"
        def get_backtest_gate(self, symbol, strategy):
            if symbol == "PASS.NS": return bg.evaluate([{"net_r": 1.0, "reason": "T", "both_touched": False}] * 8)
            if symbol == "THIN.NS": return bg.evaluate([{"net_r": 1.0, "reason": "T", "both_touched": False}] * 3)
            return bg.evaluate([{"net_r": -1.0, "reason": "S", "both_touched": False}] * 8)
        def filter_high_quality_signals(self, signals, require_adx=True, diag=None, rejected=None):
            return ns["SignalQualityFilter"].filter_high_quality_signals(signals, self, require_adx=require_adx, diag=diag, rejected=rejected)
    t.data_manager = Data()
    def raw(sym):
        return {"symbol": sym, "action": "BUY", "entry": 106.0, "current_price": 106.0, "target": 109.0, "stop_loss": 104.0, "confidence": 0.85,
                "win_probability": 0.8, "risk_reward": 2.5, "score": 9, "strategy": "Multi_Confirmation", "strategy_name": "Multi-Confirmation Ultra"}
    t.generate_high_accuracy_signals = lambda sym, data: [raw(sym)]
    t.generate_strategy_signals = lambda sym, data: []
    t.log_signal_rows = lambda rows: setattr(t, "logged", rows)
    t.signal_filter = None
    out = t.generate_quality_signals("Nifty 50", min_confidence=0.70, min_score=6)
    d = t.last_scan_diag
    check("only the stock whose strategy PASSED the gate is returned", [s["symbol"] for s in out] == ["PASS.NS"], str([s["symbol"] for s in out]))
    check("the returned signal has a grade", out and out[0].get("grade") in ("A", "B", "WATCH"), str(out[0].get("grade") if out else None))
    check("watchlist holds the thin-history stock (3 trades), with the evidence reason",
          [w["Symbol"] for w in d["watch"]] == ["THIN"] and "only 3 simulated trades" in d["watch"][0]["Evidence"], str(d["watch"]))
    check("the stock whose edge was JUDGED and failed is rejected, not watched", "BAD" not in [w["Symbol"] for w in d["watch"]])
    check("funnel reports the gate split: 2 blocked, 1 on the watchlist, 1 survivor",
          d["funnel"]["blocked by backtest gate"] == 2 and d["funnel"]["watchlist: not enough backtest evidence"] == 1 and d["funnel"]["after backtest gate"] == 1,
          str({k: v for k, v in d["funnel"].items() if "gate" in k or "watch" in k}))
    check("rejection reasons name both gate outcomes", any("simulated trades" in k for k in d["rejections"]) and any("expectancy" in k for k in d["rejections"]), str(d["rejections"]))
    check("a grade count is in the funnel", any(k.startswith("grade ") for k in d["funnel"]), str({k: v for k, v in d["funnel"].items() if k.startswith("grade")}))
    check("rejected rows were logged for both blocked stocks", len([r for r in t.logged]) >= 2)
    # strategies no longer drop unproven signals before the gate: the stage above is now the single place that decides
    check("SURFACE_UNPROVEN_SIGNALS is on", NS["SURFACE_UNPROVEN_SIGNALS"] is True)

    print("\n8. Diagnostics merge across time-boxed scan passes keeps the watchlist")
    a = {"funnel": {"x": 1}, "rejections": {}, "kite_calls": {}, "watch": [{"Symbol": "A"}], "failed_symbols": [], "scan_errors": [], "kite_error_samples": []}
    b = {"funnel": {"x": 2}, "rejections": {}, "kite_calls": {}, "watch": [{"Symbol": "B"}], "failed_symbols": [], "scan_errors": [], "kite_error_samples": []}
    m = NS["merge_scan_diag"](a, b)
    check("watch lists are concatenated, counts added", [w["Symbol"] for w in m["watch"]] == ["A", "B"] and m["funnel"]["x"] == 3)


if __name__ == "__main__":
    rules_tests()
    parity_tests()
    generator_tests()
    filter_tests()
    pipeline_tests()
    print(f"\n{sum(PASS)}/{len(PASS)} checks passed")
