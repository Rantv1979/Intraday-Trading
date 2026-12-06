"""
Replay backtest of the momentum option-call strategy on Kite Connect history (PAPER only, no orders).

What it does
  For each past trading day it replays 5-minute bars of the index and of the option contracts, and runs the SAME code the live
  scanner uses: momentum_view -> analyze -> intraday levels -> research -> SignalBook.maybe_issue / update. So the entries,
  stop (25% of premium), T1 (+1R, stop to cost), T2 (+2R), index stop, reversal exits, 3:00 PM exit, daily caps and costs are
  the live rules, not a re-implementation.

What Kite can and cannot give (read this before trusting the numbers)
  * Kite lists only LIVE option contracts. Contracts of expiries that are already over are gone, so a past day is replayed on
    the nearest still-listed expiry (`expiry_rank`), which is further from expiry than the live scanner would have used on
    that day. The `dte` column shows the distance; `max_dte` skips days that are too far from expiry. Far-dated premiums
    move less, so results are NOT the same as live trading.
  * Strikes NSE added later did not exist earlier; a missing ATM contract means no call on that bar (counted in coverage).
  * No historical bid/ask: an assumed spread (`assumed_spread_pct`) is used for the spread check.
  * Bars, not ticks: with `intrabar=True` stops/targets use each bar's high/low (if one bar touches both the stop and the
    target the STOP is assumed first). Fills are at the stop/target price, gap-downs at the bar open, plus the SignalBook's
    slippage and statutory charges.
  * The 60 s confirmation becomes one extra 5-minute bar (`confirm="next-bar"`) or none (`"immediate"`).
  * Futures build-up, VIX and quote extras are NOT replayed (expired futures are not available): they are forward-test only.
  * The sample is whatever Kite still lists (typically days to a few weeks): treat win-rate as indicative, not proven.
"""
import datetime as dt
import os
import time

import pandas as pd

import option_chain as oc

IST = oc.IST
BAR_S = 300
WINDOW_STRIKES = 12          # chain window around ATM at each bar (same as the live scan)
FETCH_MARGIN_STRIKES = 12    # contract history fetched for [day low, day high] +/- this many strikes
FIRST_BAR = dt.time(9, 15)


def _naive(ts):
    t = pd.Timestamp(ts)
    return t.tz_localize(None) if t.tzinfo is not None else t


def _aware(naive_ts):
    return naive_ts.to_pydatetime().replace(tzinfo=IST)


def _sleep_pace(state, pause=0.36):
    wait = pause - (time.time() - state.get("t", 0.0))
    if wait > 0:
        time.sleep(wait)
    state["t"] = time.time()


def _contract_history(kite, token, start, end, pace):
    """All 5-minute candles with OI of one contract between start and end -> DataFrame indexed by naive bar start."""
    _sleep_pace(pace)
    rows = kite.historical_data(int(token), start, end, "5minute", oi=True) or []
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"], index=pd.DatetimeIndex([]))
    df = pd.DataFrame(rows)
    df["ts"] = [_naive(d) for d in df["date"]]
    df = df.set_index("ts").sort_index()
    for c in ("open", "high", "low", "close", "volume", "oi"):
        if c not in df:
            df[c] = None
    return df[["open", "high", "low", "close", "volume", "oi"]]


def _day_frame(hist, day, starts):
    """One contract's bars for `day` aligned to the index bar starts; empty bars carry the last price forward (volume 0)."""
    if hist is None or hist.empty or not isinstance(hist.index, pd.DatetimeIndex):
        return None
    d = hist[hist.index.date == day]
    if d.empty:
        return None
    f = d.reindex(starts)
    f["close"] = f["close"].ffill()
    f["oi"] = f["oi"].ffill()
    for c in ("open", "high", "low"):
        f[c] = f[c].fillna(f["close"])
    f["volume"] = f["volume"].fillna(0)
    return f


def _last_of_day(hist, day):
    if hist is None or hist.empty or not isinstance(hist.index, pd.DatetimeIndex):
        return (None, None)
    d = hist[hist.index.date == day]
    d = d.dropna(subset=["close"])
    return (None, None) if d.empty else (float(d["close"].iloc[-1]), None if pd.isna(d["oi"].iloc[-1]) else float(d["oi"].iloc[-1]))


def run_backtest(kite, indices=("NIFTY", "SENSEX"), days=10, max_dte=7, expiry_rank=0, confirm="next-bar", intrabar=True,
                 assumed_spread_pct=0.5, slippage_per_unit=None, cost_per_lot=None, progress=None, now=None, stop=None):
    """Returns {'trades': DataFrame, 'summary': dict, 'by_index', 'by_exit', 'by_day': DataFrames, 'coverage': DataFrame,
    'notes': [str], 'params': dict}. `progress(text)` is called with status text; `stop()` -> True cancels (partial result)."""
    say = progress or (lambda s: None)
    now = now or dt.datetime.now(IST)
    pace = {}
    notes, cover_rows = [], []
    saved_confirm = oc.CALL_CONFIRM_S
    oc.CALL_CONFIRM_S = BAR_S if confirm == "next-bar" else 0
    try:
        return _run(kite, indices, days, max_dte, expiry_rank, intrabar, assumed_spread_pct, slippage_per_unit, cost_per_lot,
                    say, now, pace, notes, cover_rows, stop, dict(indices=list(indices), days=days, max_dte=max_dte,
                                                                  expiry_rank=expiry_rank, confirm=confirm, intrabar=intrabar,
                                                                  assumed_spread_pct=assumed_spread_pct))
    finally:
        oc.CALL_CONFIRM_S = saved_confirm


def _run(kite, indices, days, max_dte, expiry_rank, intrabar, spread_pct, slip, cost_per_lot, say, now, pace, notes, cover_rows,
         stop, params):
    book = oc.SignalBook(None, estimated_cost_per_lot=cost_per_lot, slippage_per_unit=slip)
    book._save = lambda: None
    meta = {}
    for index in indices:
        cfg = oc.INDEX_CONFIG[index]
        say(f"{index}: loading contracts and index candles")
        _sleep_pace(pace)
        contracts = oc.load_contracts(kite, index)
        exps = oc.list_expiries(contracts, now.date(), expiry_rank + 1)
        if len(exps) <= expiry_rank:
            notes.append(f"{index}: no live expiry at rank {expiry_rank}; skipped")
            continue
        expiry = exps[expiry_rank]
        _sleep_pace(pace)
        spot_q = oc.fetch_spot(kite, index)
        if not spot_q.get("token"):
            notes.append(f"{index}: Kite sent no index token; skipped")
            continue
        _sleep_pace(pace)
        candles = oc.fetch_index_candles(kite, spot_q["token"], now, days=days * 2 + 6)
        rows = []
        for c in candles:
            if c.get("close") is None:
                continue
            st = _naive(c["date"])
            if st + pd.Timedelta(seconds=BAR_S) > pd.Timestamp(now.replace(tzinfo=None)):
                continue                                   # forming candle
            rows.append((st, c))
        by_day = {}
        for st, c in rows:
            by_day.setdefault(st.date(), []).append((st, c))
        all_days = sorted(by_day)
        use_days = all_days[1:][-days:]                    # each replayed day needs a previous day for prev close
        sub = contracts[contracts["expiry"] == expiry].copy()
        meta[index] = {"cfg": cfg, "contracts": sub, "expiry": expiry, "by_day": by_day, "all_days": all_days,
                       "use_days": use_days, "strikes": sorted(sub["strike"].unique()), "hist": {},
                       "candles": [c for _, c in rows]}
        notes.append(f"{index}: replaying {len(use_days)} day(s) on expiry {expiry:%d %b %Y} (rank {expiry_rank})")
    if not meta:
        return _finish(book, cover_rows, notes, params)

    # ---- contract history (one call per contract, cached for the whole run)
    for index, m in meta.items():
        need = set()
        for day in m["use_days"]:
            if (m["expiry"] - day).days > max_dte or (m["expiry"] - day).days < 0:
                continue
            closes = [float(c["close"]) for _, c in m["by_day"][day]]
            lo = min(closes) - FETCH_MARGIN_STRIKES * m["cfg"]["step"]
            hi = max(closes) + FETCH_MARGIN_STRIKES * m["cfg"]["step"]
            need |= set(m["contracts"][(m["contracts"]["strike"] >= lo) & (m["contracts"]["strike"] <= hi)]["instrument_token"].astype(int))
        first = min(m["all_days"])
        start = dt.datetime.combine(first, dt.time(9, 0))
        end = dt.datetime.combine(now.date(), dt.time(15, 30))
        for i, tok in enumerate(sorted(need), 1):
            if stop and stop():
                notes.append("stopped by user while loading history")
                return _finish(book, cover_rows, notes, params)
            say(f"{index}: option history {i}/{len(need)}")
            try:
                m["hist"][tok] = _contract_history(kite, tok, start, end, pace)
            except Exception as e:
                notes.append(f"{index}: history failed for token {tok}: {type(e).__name__}: {str(e)[:80]}")
    # ---- replay
    day_set = sorted({d for m in meta.values() for d in m["use_days"]})
    for n_day, day in enumerate(day_set, 1):
        if stop and stop():
            notes.append("stopped by user")
            break
        say(f"Replaying {day:%d %b %Y} ({n_day}/{len(day_set)})")
        _replay_day(book, meta, day, max_dte, intrabar, spread_pct, cover_rows, notes)
    return _finish(book, cover_rows, notes, params)


def _replay_day(book, meta, day, max_dte, intrabar, spread_pct, cover_rows, notes):
    live = {}
    for index, m in meta.items():
        if day not in m["use_days"]:
            continue
        dte = (m["expiry"] - day).days
        if dte > max_dte or dte < 0:
            cover_rows.append({"day": day, "index": index, "dte": dte, "bars": 0, "bars_with_atm": 0,
                               "note": f"skipped: {dte} days to expiry (max_dte {max_dte})"})
            continue
        bars = m["by_day"][day]
        prev_day = max(d for d in m["all_days"] if d < day)
        prev_close_idx = float(m["by_day"][prev_day][-1][1]["close"])
        starts = pd.DatetimeIndex([st for st, _ in bars])
        frames, prev_close, prev_oi = {}, {}, {}
        for tok, hist in m["hist"].items():
            f = _day_frame(hist, day, starts)
            if f is None:
                continue
            frames[tok] = f
            pc, po = _last_of_day(hist, prev_day)
            prev_close[tok], prev_oi[tok] = pc, po
        sub = m["contracts"]
        live[index] = {"m": m, "dte": dte, "bars": bars, "frames": frames, "prev_close": prev_close, "prev_oi": prev_oi,
                       "prev_close_idx": prev_close_idx, "snap": oc.SnapshotStore(), "n_atm": 0,
                       "meta_by_token": {int(r["instrument_token"]): r for _, r in sub.iterrows()}}
    if not live:
        return
    n_bars = max(len(v["bars"]) for v in live.values())
    for i in range(n_bars):
        moms = {}
        for index, v in live.items():
            if i >= len(v["bars"]):
                continue
            st, c = v["bars"][i]
            now_i = _aware(st + pd.Timedelta(seconds=BAR_S))
            hist_c = [cc for cc in v["m"]["candles"] if _naive(cc["date"]) <= st]
            v["now"], v["hist_c"] = now_i, hist_c
            moms[index] = oc.momentum_view(hist_c, now_i)
        for index, v in live.items():
            if i >= len(v["bars"]):
                continue
            _step(book, index, v, i, moms, intrabar, spread_pct)
    # anything still open at the end of the day is closed at its last price
    for index, v in live.items():
        for sig in book.open_calls(index):
            if sig["date"] == str(day):
                book._close(sig, "EOD (replay end)", sig.get("last_ltp"), v.get("now") or dt.datetime.now(IST))
        cover_rows.append({"day": day, "index": index, "dte": v["dte"], "bars": len(v["bars"]), "bars_with_atm": v["n_atm"], "note": ""})


def _step(book, index, v, i, moms, intrabar, spread_pct):
    m, cfg = v["m"], v["m"]["cfg"]
    st, c = v["bars"][i]
    now_i = v["now"]
    spot = float(c["close"])
    atm = oc.atm_strike(spot, m["strikes"])
    # ---- intrabar stops / targets from the bar's own high and low (before the bar-close logic)
    if intrabar:
        for sig in book.open_calls(index):
            row = v["meta_by_token"]
            tok = next((t for t, r in row.items() if r["tradingsymbol"] == sig["symbol"]), None)
            f = v["frames"].get(tok)
            if f is None or st not in f.index or pd.isna(f.at[st, "close"]):
                continue
            hi, lo, op = float(f.at[st, "high"]), float(f.at[st, "low"]), float(f.at[st, "open"])
            if lo <= sig["sl_now"]:
                fill = sig["sl_now"] if op >= sig["sl_now"] else op          # a gap through the stop fills at the open
                book._close(sig, "TRAIL EXIT (cost)" if sig["t1_hit"] else "SL HIT", fill, now_i)
            elif hi >= sig["t2"]:
                book._close(sig, "TARGET 2", sig["t2"], now_i)
            elif hi >= sig["t1"] and not sig["t1_hit"]:
                sig["t1_hit"], sig["sl_now"], sig["status"] = True, sig["entry"], "OPEN (T1 hit, SL at cost)"
            sig["high"] = max(sig["high"], hi)
    # ---- the chain at this bar
    quotes, win = {}, []
    for tok, r in v["meta_by_token"].items():
        if abs(float(r["strike"]) - atm) > WINDOW_STRIKES * cfg["step"] + 1e-9:
            continue
        f = v["frames"].get(tok)
        if f is None or pd.isna(f.at[st, "close"]) or pd.isna(f.at[st, "oi"]):
            continue
        ltp = float(f.at[st, "close"])
        half = ltp * spread_pct / 200.0
        quotes[f"{cfg['exchange']}:{r['tradingsymbol']}"] = {
            "last_price": ltp, "oi": float(f.at[st, "oi"]), "volume": float(f.at[st, "volume"]),
            "ohlc": {"close": v["prev_close"].get(tok)}, "timestamp": now_i,
            "depth": {"buy": [{"price": ltp - half, "quantity": 1}], "sell": [{"price": ltp + half, "quantity": 1}]}}
        win.append(r)
    if not win:
        return
    wdf = pd.DataFrame(win)
    prev = {int(t): v["prev_oi"].get(int(t)) for t in wdf["instrument_token"]}
    chain = oc.build_chain(wdf, quotes, cfg["exchange"], prev, v["snap"], atm, m["strikes"], now=now_i.timestamp())
    if chain.empty:
        return
    has_atm = {"CE", "PE"} <= set(chain[chain["strike"] == atm]["type"])
    v["n_atm"] += int(has_atm)
    change = (spot / v["prev_close_idx"] - 1) * 100
    view = oc.analyze(chain, spot, change, atm, cfg["step"], full_chain=None)
    oc.apply_levels(view, oc.intraday_levels(v["hist_c"], spot, now_i, view.get("support"), view.get("resistance")))
    mom = moms.get(index)
    peer = next((mm.get("direction") for k, mm in moms.items() if k != index), None)
    book.update(index, chain, spot, view, now_i, mom)
    if has_atm:
        book.maybe_issue(index, m["expiry"], view, chain, spot, atm, cfg["step"], now_i, mom, peer)


# ----------------------------------------------------------------------------------------------- results
def _group(df, col):
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(col)["pnl_net_per_lot"]
    out = pd.DataFrame({"trades": g.size(), "wins": g.apply(lambda s: int((s > 0).sum())),
                        "losses": g.apply(lambda s: int((s < 0).sum())), "net_pnl_per_lot": g.sum().round(0)})
    out["win_rate_pct"] = (out["wins"] / out["trades"] * 100).round(1)
    return out.reset_index()


def _finish(book, cover_rows, notes, params):
    sigs = [s for s in book.signals]
    df = pd.DataFrame(sigs).drop(columns=["checks"], errors="ignore")
    done = df[~df["status"].isin(oc._OPEN)] if not df.empty else df
    if not done.empty and "pnl_net_per_lot" in done:
        done = done[done["pnl_net_per_lot"].notna()].copy()
    summary = oc.simulation_performance(sigs) if sigs else {"trades": 0}
    summary["calls_issued"] = len(sigs)
    summary["scratch"] = int(((done["pnl_net_per_lot"] == 0).sum())) if not done.empty else 0
    if not done.empty:
        summary["avg_win"] = float(done.loc[done["pnl_net_per_lot"] > 0, "pnl_net_per_lot"].mean()) if (done["pnl_net_per_lot"] > 0).any() else None
        summary["avg_loss"] = float(done.loc[done["pnl_net_per_lot"] < 0, "pnl_net_per_lot"].mean()) if (done["pnl_net_per_lot"] < 0).any() else None
    cov = pd.DataFrame(cover_rows)
    by_day = _group(done.rename(columns={"date": "day"}), "day") if not done.empty else pd.DataFrame()
    return {"trades": df, "summary": summary, "by_index": _group(done, "index") if not done.empty else pd.DataFrame(),
            "by_exit": _group(done, "status") if not done.empty else pd.DataFrame(), "by_day": by_day,
            "by_direction": _group(done, "direction") if not done.empty else pd.DataFrame(),
            "coverage": cov, "notes": notes, "params": params}


def summary_text(res):
    s = res["summary"]
    if not s.get("trades"):
        return f"No completed calls. {s.get('calls_issued', 0)} issued. " + " | ".join(res["notes"][:3])
    pf = s["profit_factor"]
    return (f"{s['trades']} trades · {s['wins']} wins · {s['losses']} losses · win rate {s['win_rate_pct']:.1f}% · "
            f"net P&L/lot {s['net_pnl_per_lot']:+,.0f} · profit factor {'inf' if pf == float('inf') else f'{pf:.2f}'} · "
            f"max drawdown/lot {s['max_drawdown_per_lot']:,.0f}")


def save_csvs(res, folder, prefix="backtest"):
    """Writes <prefix>_trades.csv, <prefix>_summary.csv and <prefix>_coverage.csv; returns the three paths."""
    os.makedirs(folder, exist_ok=True)
    paths = {}
    res["trades"].to_csv(p := os.path.join(folder, f"{prefix}_trades.csv"), index=False)
    paths["trades"] = p
    rows = [("metric", "value")] + [(k, v) for k, v in res["summary"].items()] + [(f"param.{k}", v) for k, v in res["params"].items()]
    pd.DataFrame(rows[1:], columns=rows[0]).to_csv(p := os.path.join(folder, f"{prefix}_summary.csv"), index=False)
    paths["summary"] = p
    res["coverage"].to_csv(p := os.path.join(folder, f"{prefix}_coverage.csv"), index=False)
    paths["coverage"] = p
    return paths


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Replay backtest of the option-call strategy on Kite history (paper only)")
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--indices", default="NIFTY,SENSEX")
    ap.add_argument("--max-dte", type=int, default=7)
    ap.add_argument("--expiry-rank", type=int, default=0)
    ap.add_argument("--confirm", choices=["next-bar", "immediate"], default="next-bar")
    ap.add_argument("--no-intrabar", action="store_true")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    from kiteconnect import KiteConnect
    kite = KiteConnect(api_key=os.environ["KITE_API_KEY"])
    kite.set_access_token(os.environ["KITE_ACCESS_TOKEN"])
    res = run_backtest(kite, tuple(a.indices.split(",")), a.days, a.max_dte, a.expiry_rank, a.confirm, not a.no_intrabar,
                       progress=print)
    print(summary_text(res))
    for n in res["notes"]:
        print("note:", n)
    print(save_csvs(res, a.out))


if __name__ == "__main__":
    main()
