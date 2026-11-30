#!/usr/bin/env python3
"""Rantv Trading Agent (PAPER TRADING ONLY - this file never sends a broker order).

Put this file next to your app, saved as trading_app_updated.py.

    python trading_agent.py demo                      # offline lessons with made-up prices
    python trading_agent.py report --csv trades.csv   # audit an exported trade history
    python trading_agent.py run                       # live-data paper agent (needs Kite login)
    python trading_agent.py run --ai                  # ... plus the veto-only AI reviewer

Loop:  1 PROTECT open trades -> 2 SCAN (your strategies) -> 3 GUARD (hard rules)
       -> 4 REVIEW (AI, can only say no) -> 5 EXECUTE (your sizing + limits) -> 6 JOURNAL
"""
import argparse
import json
import logging
import os
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, time as dtime

import pandas as pd

# The agent keeps its own journal so it never fights the Streamlit app over positions.
os.environ.setdefault("TRADING_DB_PATH", os.path.join("data", "agent_journal.db"))
os.environ.setdefault("STREAMLIT_LOGGER_LEVEL", "error")

try:
    import trading_app_updated as app
except ModuleNotFoundError as e:
    if e.name != "trading_app_updated":
        raise
    sys.exit("Keep trading_app_updated.py in the same folder as trading_agent.py")

# Streamlit prints a warning for every UI call made outside `streamlit run`; silence them.
for _name in list(logging.root.manager.loggerDict):
    if _name.startswith("streamlit"):
        logging.getLogger(_name).disabled = True

log = logging.getLogger("agent")

# ---------------------------------------------------------------- settings (change here)
SQUARE_OFF = dtime(15, 10)      # same as your app
DAILY_LOSS_LIMIT = 10_000.0     # rupees (0.5% of 20 lakh): no new entries beyond this
MAX_STRATEGY_STOPS = 2          # consecutive stop-losses today before a strategy is paused
MAX_PRICE_DRIFT_R = 0.25        # reject if price moved > 0.25R since the signal was made
MIN_NET_RR = 1.8                # reward:risk AFTER charges
ALLOWED_SOURCES = {"kite"}
AI_MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")


# ---------------------------------------------------------------- charges
def charges(action, qty, entry, exit_price):
    """Estimated Zerodha NSE intraday equity charges for one round trip (rates checked Nov 2026)."""
    buy = qty * (entry if action == "BUY" else exit_price)
    sell = qty * (exit_price if action == "BUY" else entry)
    brokerage = min(20.0, buy * 0.0003) + min(20.0, sell * 0.0003)
    exchange = (buy + sell) * 0.0000307
    sebi = (buy + sell) * 0.000001
    stt = sell * 0.00025
    stamp = buy * 0.00003
    gst = 0.18 * (brokerage + exchange + sebi)
    return brokerage + exchange + sebi + stt + stamp + gst


# ---------------------------------------------------------------- 1. PROTECT
class SafeTrader(app.MultiStrategyIntradayTrader):
    """Your trader, with the exit and safety defects overridden. Strategies are untouched."""

    def _real_bars(self, symbol):
        d = self.data_manager.get_stock_data(symbol, "5m")
        if d is None or len(d) == 0 or d.attrs.get("is_demo", False):
            return None
        return d

    def settle(self, symbol, pos):
        """End-of-day close: replay the day's candles first; never invent a price."""
        data = self._real_bars(symbol)
        if data is None:
            log.error("NEEDS PRICE: %s left OPEN, no real candles to settle it", symbol)
            return False
        day = pos["timestamp"].date()
        times = [self._to_ist(i) for i in data.index]
        keep = [t.date() == day and t.time() < SQUARE_OFF for t in times]
        bars = data[keep]
        if len(bars) == 0:
            log.error("NEEDS PRICE: %s left OPEN, no candles for %s", symbol, day)
            return False
        last_time = self._to_ist(bars.index[-1])
        last = float(bars["Close"].iloc[-1])
        hit = self._manage_position(pos, bars, last)       # stop / target / trail / time stop
        if hit is not None:
            price, reason, when = hit
        elif last_time.time() >= dtime(15, 0):
            price, reason = last, "EOD_AUTO_CLOSE"
            when = app.IND_TZ.localize(datetime.combine(day, SQUARE_OFF))
        else:
            log.error("NEEDS PRICE: %s left OPEN, candles stop at %s", symbol, last_time.time())
            return False
        return self.close_position(symbol, exit_price=price, reason=reason, exit_time=when)[0]

    def update_positions_pnl(self):
        self.reset_daily_counts()
        now = app.now_indian()
        for symbol, pos in list(self.positions.items()):
            if pos["timestamp"].date() < now.date() or now.time() >= SQUARE_OFF:
                self.settle(symbol, pos)
        if now.time() < SQUARE_OFF:
            super().update_positions_pnl()

    def _close_stale_position(self, symbol, pos):
        self.settle(symbol, pos)

    def auto_close_all_positions(self):
        for symbol, pos in list(self.positions.items()):
            self.settle(symbol, pos)

    def close_position(self, symbol, exit_price=None, reason="MANUAL", exit_time=None):
        if exit_price is None:
            exit_price = self._live_close(symbol)
            if exit_price is None:
                return False, f"No real price for {symbol}; position kept open"
        return super().close_position(symbol, exit_price, reason, exit_time)

    def execute_trade(self, symbol, *args, **kwargs):
        if symbol in self.positions:      # the original overwrites the position and loses the cash
            return False, f"{symbol} already has an open position"
        return super().execute_trade(symbol, *args, **kwargs)

    def day_pnl(self):
        """Today's realised + open P&L, net of estimated charges on closed trades."""
        today = app.now_indian().date()
        total = 0.0
        for t in self.trade_log:
            if t.get("status") == "CLOSED" and t.get("exit_time") and t["exit_time"].date() == today:
                total += t["closed_pnl"] - charges(t["action"], t["quantity"], t["entry_price"], t["exit_price"])
        return total + sum(p.get("current_pnl", 0.0) for p in self.open_positions())


# ---------------------------------------------------------------- 3. GUARD
def guard(trader, s):
    """Hard rules. Returns (reason_to_reject or None, signal with refreshed prices)."""
    today = app.now_indian().date()
    if not trader.can_auto_trade():
        return "outside trading window, or daily/open-position cap reached", s
    if trader.day_pnl() <= -DAILY_LOSS_LIMIT:
        return f"daily loss limit hit ({trader.day_pnl():,.0f})", s
    if s.get("is_demo") or s.get("data_source") not in ALLOWED_SOURCES:
        return f"data source '{s.get('data_source')}' is not trusted", s
    if (s.get("quality_score") or 0) < app.AUTO_EXEC_MIN_QUALITY:
        return f"quality {s.get('quality_score')} below {app.AUTO_EXEC_MIN_QUALITY}", s
    if s["symbol"] in trader.positions:
        return "already holding this stock", s

    closed = sorted((t for t in trader.trade_log if t.get("status") == "CLOSED"
                     and t.get("exit_time") and t["exit_time"].date() == today),
                    key=lambda t: t["exit_time"])
    if any(t["symbol"] == s["symbol"] and t.get("exit_reason") == "STOP_LOSS" for t in closed):
        return "this stock already stopped out today", s
    mine = [t for t in closed if t.get("strategy") == s.get("strategy")][-MAX_STRATEGY_STOPS:]
    if len(mine) == MAX_STRATEGY_STOPS and all(t.get("exit_reason") == "STOP_LOSS" for t in mine):
        return f"{s['strategy']} paused after {MAX_STRATEGY_STOPS} stop-losses in a row", s

    # A full scan takes minutes, so check the price again before acting on it.
    data = trader._real_bars(s["symbol"])
    if data is None:
        return "no real price to confirm the entry", s
    now_price = float(data["Close"].iloc[-1])
    risk = abs(s["entry"] - s["stop_loss"])
    if risk <= 0:
        return "no valid stop distance", s
    drift = abs(now_price - s["entry"]) / risk
    if drift > MAX_PRICE_DRIFT_R:
        return f"price moved {drift:.2f}R since the signal ({s['entry']:.2f} -> {now_price:.2f})", s
    shift = now_price - s["entry"]
    s = dict(s, entry=now_price, current_price=now_price,
             stop_loss=round(s["stop_loss"] + shift, 2), target=round(s["target"] + shift, 2))

    qty = trader.data_manager.risk_manager.calculate_risk_based_position_size(
        trader.cash, s["entry"], s["stop_loss"])
    if qty < 1:
        return "position size is zero", s
    win = qty * abs(s["target"] - s["entry"]) - charges(s["action"], qty, s["entry"], s["target"])
    loss = qty * abs(s["entry"] - s["stop_loss"]) + charges(s["action"], qty, s["entry"], s["stop_loss"])
    if win / loss < MIN_NET_RR:
        return f"reward:risk after charges is {win / loss:.2f}, below {MIN_NET_RR}", s
    return None, s


# ---------------------------------------------------------------- 4. REVIEW (the AI part)
REVIEW_PROMPT = """You are the risk reviewer of an intraday NSE PAPER trading agent.
Each candidate already passed the hard rules. Your only power is to VETO.
Look for: too many positions in one sector or one direction, a signal that fights the market regime,
contradictory signals on one stock, or numbers that do not support the setup.
Use only the data given. Do not claim knowledge of today's news or prices.
Reply with JSON only: {"vetoes": [{"symbol": "...", "reason": "one sentence"}]}"""


def ask_claude(payload):
    import anthropic
    reply = anthropic.Anthropic(timeout=30).messages.create(
        model=AI_MODEL, max_tokens=4000, system=REVIEW_PROMPT,
        messages=[{"role": "user", "content": payload}])
    return "".join(b.text for b in reply.content if b.type == "text")


def review(trader, candidates, llm=ask_claude):
    """Returns (approved, {symbol: reason}). Any failure vetoes everything (fail closed)."""
    keys = ("symbol", "action", "strategy", "entry", "stop_loss", "target", "quality_score",
            "confidence", "rsi", "volume_ratio", "market_regime")
    payload = json.dumps({
        "candidates": [{k: s.get(k) for k in keys} for s in candidates],
        "open_positions": [{k: p.get(k) for k in ("symbol", "action", "strategy")}
                           for p in trader.open_positions()],
        "day_pnl": round(trader.day_pnl(), 2)}, default=str)
    try:
        raw = llm(payload)
        vetoes = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["vetoes"]
        vetoed = {str(v["symbol"]): str(v["reason"]) for v in vetoes}
        if set(vetoed) - {s["symbol"] for s in candidates}:
            raise ValueError("veto names an unknown symbol")      # e.g. 'ABB' instead of 'ABB.NS'
    except Exception as e:
        return [], {s["symbol"]: f"AI review failed ({type(e).__name__}); not trading" for s in candidates}
    # The model can only remove items: approved is always a subset of what the rules allowed.
    return [s for s in candidates if s["symbol"] not in vetoed], vetoed


# ---------------------------------------------------------------- 6. JOURNAL + the agent
class Agent:
    def __init__(self, trader, use_ai=False, llm=ask_claude):
        self.trader, self.use_ai, self.llm = trader, use_ai, llm
        path = os.environ["TRADING_DB_PATH"]
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS agent_decisions "
                        "(ts TEXT, symbol TEXT, strategy TEXT, action TEXT, verdict TEXT, reason TEXT)")

    def note(self, s, verdict, reason):
        self.db.execute("INSERT INTO agent_decisions VALUES (?,?,?,?,?,?)",
                        (app.now_indian().isoformat(timespec="seconds"), s["symbol"],
                         s.get("strategy"), s["action"], verdict, reason))
        self.db.commit()
        print(f"  {verdict:<8} {s['action']:<4} {s['symbol']:<14} {reason}")

    def decide(self, signals):
        ranked = sorted(signals, key=lambda s: (s.get("quality_score") or 0, s.get("confidence") or 0),
                        reverse=True)
        passed, seen = [], set()
        for s in ranked:
            if s["symbol"] in seen:
                continue
            why, fresh = guard(self.trader, s)
            if why:
                self.note(s, "REJECT", why)
            else:
                seen.add(s["symbol"])
                passed.append(fresh)
        if passed and self.use_ai:
            passed, vetoed = review(self.trader, passed, self.llm)
            for s in ranked:
                if s["symbol"] in vetoed:
                    self.note(s, "VETO", vetoed.pop(s["symbol"]))
        if not passed:
            return []
        before = set(self.trader.positions)
        self.trader.auto_execute_signals(passed)          # your sizing and concentration limits
        held = 0
        for s in passed:
            if s["symbol"] in self.trader.positions and s["symbol"] not in before:
                p = self.trader.positions[s["symbol"]]
                self.note(s, "TRADE", f"qty {p['quantity']} @ {p['entry_price']:.2f} "
                                      f"stop {p['stop_loss']:.2f} target {p['target']:.2f}")
            else:
                held += 1
        if held:
            print(f"  HELD     {held} more passed but hit your entry/exposure/daily limits")
        return [s for s in passed if s["symbol"] in self.trader.positions]


# ---------------------------------------------------------------- live loop
def run(args):
    km = app.KiteConnectManager(app.KITE_API_KEY, app.KITE_API_SECRET)
    ok, msg = km.connect_with_access_token(os.getenv("KITE_ACCESS_TOKEN", ""))
    if not ok:
        sys.exit(f"Kite login failed: {msg}\nSet KITE_API_KEY, KITE_API_SECRET and today's KITE_ACCESS_TOKEN.")
    app.get_shared_kite_manager = lambda: km              # one logged-in manager, no browser session
    app.EnhancedDataManager._data_mode = lambda self: "kite"
    if args.ai and not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("--ai needs ANTHROPIC_API_KEY (API usage is billed separately)")

    trader = SafeTrader()
    agent = Agent(trader, use_ai=args.ai)
    print(f"{msg}. PAPER agent running (AI review {'on' if args.ai else 'off'}). Ctrl+C to stop.")
    cursor, found, last_scan = 0, [], 0.0
    while True:
        try:
            trader.update_positions_pnl()
            scanning = cursor or time.time() - last_scan > 120
            if trader.can_auto_trade() and scanning:
                found += trader.generate_quality_signals(args.universe, start_idx=cursor, time_budget=18)
                cursor = trader.scan_next_idx or 0
                if not cursor:                            # whole universe covered
                    print(f"{app.now_indian():%H:%M:%S} scan done: {len(found)} signals")
                    agent.decide(found)
                    found, last_scan = [], time.time()
            elif not trader.can_auto_trade():
                cursor, found = 0, []
        except Exception:
            log.exception("cycle failed; retrying")
        if args.once:
            break
        time.sleep(1 if cursor else 30)


# ---------------------------------------------------------------- report
def report(path):
    d = pd.read_csv(path)
    d = d[d["trade_id"].notna()].copy()
    d["charges"] = [charges(r.action, r.quantity, r.entry_price, r.exit_price) for r in d.itertuples()]
    d["net"] = d["pnl"] - d["charges"]
    held = (pd.to_datetime(d["exit_time"]) - pd.to_datetime(d["entry_time"])).dt.total_seconds() / 60
    flat = (d["exit_reason"] == "EOD_AUTO_CLOSE") & ((d["exit_price"] - d["entry_price"]).abs() < 1e-9)
    print(f"Trades {len(d)} | gross {d.pnl.sum():,.2f} | est. charges {d.charges.sum():,.2f} "
          f"| net {d.net.sum():,.2f}")
    table = d.groupby("strategy").agg(trades=("net", "size"), wins=("net", lambda x: int((x > 0).sum())),
                                      net=("net", "sum")).round(2).sort_values("net", ascending=False)
    print(table.to_string())
    print(f"\nSUSPECT: {int(flat.sum())} end-of-day exits priced exactly at entry: "
          f"{', '.join(d[flat].symbol) or 'none'}")
    late = d[held > app.MAX_HOLD_MINUTES + 5]
    print(f"SUSPECT: {len(late)} trades held past the {app.MAX_HOLD_MINUTES}-minute time stop: "
          f"{', '.join(late.symbol) or 'none'}")
    print(f"Sample size is {len(d)} trades; too small to rank strategies.")


# ---------------------------------------------------------------- demo (made-up prices)
def demo():
    os.environ["TRADING_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "demo.db")
    clock = {"now": app.IND_TZ.localize(datetime(2026, 11, 30, 11, 0))}
    app.now_indian = lambda: clock["now"]
    app.market_open = lambda: True
    trader = SafeTrader()
    prices, candles = {}, {}

    def fake_data(symbol, interval="15m"):
        if symbol in candles:
            return candles[symbol]
        if symbol not in prices:
            return None
        p = prices[symbol]
        df = pd.DataFrame({"Open": p, "High": p, "Low": p, "Close": p, "ATR": p * 0.005},
                          index=[clock["now"] - timedelta(minutes=5)])
        df.attrs = {"is_demo": False, "source": "kite"}
        return df
    trader.data_manager.get_stock_data = fake_data

    def signal(sym, strategy="EMA_VWAP_Confluence", action="BUY", entry=500.0, **extra):
        side = 1 if action == "BUY" else -1
        s = dict(symbol=sym, action=action, strategy=strategy, entry=entry,
                 stop_loss=entry - side * 5, target=entry + side * 12.75, quality_score=70,
                 confidence=0.8, risk_reward=2.55, data_source="kite")
        s.update(extra)
        return s

    print("\nLESSON 1 - a clean signal is traded")
    prices["AAA.NS"] = 500.0
    agent = Agent(trader)
    agent.decide([signal("AAA.NS")])

    print("\nLESSON 2 - bad inputs are refused")
    prices.update({"BBB.NS": 503.0, "CCC.NS": 500.0, "DDD.NS": 500.0})
    agent.decide([signal("BBB.NS"), signal("CCC.NS", data_source="demo", is_demo=True),
                  signal("DDD.NS", quality_score=55)])

    print("\nLESSON 3 - two stop-losses in a row pause a strategy")
    for sym in ("EEE.NS", "FFF.NS"):
        prices[sym] = 500.0
        agent.decide([signal(sym, "RSI_Overbought", "SELL")])
        clock["now"] += timedelta(minutes=5)
        trader.close_position(sym, exit_price=505.0, reason="STOP_LOSS")
    prices["GGG.NS"] = 500.0
    agent.decide([signal("GGG.NS", "RSI_Overbought", "SELL")])

    print("\nLESSON 4 - the AI can veto, and a broken AI means no trade (replies here are SIMULATED)")
    prices.update({"HHH.NS": 500.0, "III.NS": 500.0})
    stub = lambda _: '{"vetoes":[{"symbol":"III.NS","reason":"same sector and direction as HHH"}]}'
    Agent(trader, use_ai=True, llm=stub).decide([signal("HHH.NS"), signal("III.NS")])

    def broken(_):
        raise TimeoutError
    Agent(trader, use_ai=True, llm=broken).decide([signal("III.NS")])

    print("\nLESSON 5 - end of day: replay candles before closing")
    entry_time = trader.positions["AAA.NS"]["timestamp"]
    idx = pd.date_range(entry_time + timedelta(minutes=5), periods=3, freq="5min")
    candles["AAA.NS"] = pd.DataFrame({"Open": [500, 501, 500], "High": [502, 514, 501],
                                      "Low": [499, 500, 499], "Close": [501, 500, 499.0]}, index=idx)
    candles["AAA.NS"].attrs = {"is_demo": False, "source": "kite"}
    prices.pop("HHH.NS")                                  # data feed lost for this stock
    clock["now"] = app.IND_TZ.localize(datetime(2026, 11, 30, 15, 48))
    trader.update_positions_pnl()
    done = [t for t in trader.trade_log if t["symbol"] == "AAA.NS"][0]
    print(f"  AAA.NS  closed @ {done['exit_price']:.2f} ({done['exit_reason']}) P&L {done['closed_pnl']:+,.0f}"
          f"  <- target was touched earlier; last price was only 499")
    print(f"  HHH.NS  still open: {'HHH.NS' in trader.positions}  <- no price, so no made-up 0 P&L")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--universe", default="F&O Stocks")
    r.add_argument("--ai", action="store_true")
    r.add_argument("--once", action="store_true")
    sub.add_parser("demo")
    sub.add_parser("report").add_argument("--csv", required=True)
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "demo":
        demo()
    else:
        report(a.csv)


if __name__ == "__main__":
    main()
