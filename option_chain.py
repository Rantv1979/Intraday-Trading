            self._pending[index] = (direction, ts)
            seen = self._pending[index]
        if not in_call_window(now) or self.open_calls(index):
            return None
        if self._blocked(index, expiry, now):
            return None
        if ts - seen[1] < CALL_CONFIRM_S:
            return None
        if ts - self._last_call_ts.get(index, 0) < CALL_COOLDOWN_S:
            return None
        opt_type = "CE" if direction == "BULLISH" else "PE"
        used = self.used_strikes(now.date(), index, expiry)
        row = None
        for k in STRIKE_PICK_ORDER:          # ATM, ITM-1, ITM-2 (ITM = lower strike for CE, higher for PE)
            strike = atm - k * step if opt_type == "CE" else atm + k * step
            if strike in used:
                continue
            r = chain[(chain["type"] == opt_type) & (chain["strike"] == strike)]
            if not r.empty and r.iloc[0]["ltp"]:
                row = r.iloc[0]
                break
        if row is None:
            return None
        entry = round(float(row["ltp"]), 2)
        r_amt = entry * SL_PCT
        roc = mom["roc_pct"]
        sig = {
            "id": f"{index}-{now:%Y%m%d-%H%M%S}", "date": str(now.date()), "time": f"{now:%H:%M:%S}",
            "index": index, "expiry": str(expiry), "direction": direction, "type": opt_type, "setup": "Momentum",
            "strike": float(row["strike"]), "symbol": row["symbol"], "zone": row["moneyness"], "lot": int(row["lot"] or 0),
            "entry": entry, "sl": round(entry - r_amt, 2),
            "t1": round(entry + T1_R * r_amt, 2), "t2": round(entry + T2_R * r_amt, 2),
            "spot_entry": round(float(spot), 2),
            "spot_invalid": round(_index_invalidation(direction, spot, view.get("support"), view.get("resistance")), 2),
            "basis": view["basis"], "strength": view["strength"], "mom_roc": round(float(roc), 2),
            "score": None if view["score"] is None else round(float(view["score"]), 2),
            "why": (f"Momentum {'up' if direction == 'BULLISH' else 'down'} {roc:+.2f}% in 15 min, "
                    f"{res['ok']}/{res['total']} checks passed; OI range {view.get('support') or 0:,.0f}-{view.get('resistance') or 0:,.0f}"),
            "checks": res["checks"],
            "checks_txt": " | ".join(f"{'OK' if c['ok'] else 'NO'} {c['label']}: {c['detail']}" for c in res["checks"]),
            "status": "OPEN", "t1_hit": False, "sl_now": round(entry - r_amt, 2),
            "high": entry, "last_ltp": entry, "exit_price": None, "exit_time": None, "pnl_per_lot": None,
        }
        self.signals.append(sig)
        self._last_call_ts[index] = ts
        self._save()
        return sig

    # ---- tracking open calls
    def _close(self, sig, status, price, now):
        sig["status"] = status
        sig["exit_price"] = None if price is None else round(float(price), 2)
        sig["exit_time"] = f"{now:%H:%M:%S}"
        if price is not None:
            gross = (float(price) - sig["entry"]) * sig["lot"]
            slippage_cost = self.slippage_per_unit * sig["lot"] * 2
            estimated_cost = self.estimated_cost_per_lot + slippage_cost
            sig["pnl_gross_per_lot"] = round(gross, 2)
            sig["estimated_cost_per_lot"] = round(estimated_cost, 2)
            sig["pnl_net_per_lot"] = round(gross - estimated_cost, 2)
            # Backward-compatible key now represents net P&L when costs are configured.
            sig["pnl_per_lot"] = sig["pnl_net_per_lot"]

    def update(self, index, chain, spot, view, now, mom=None):
        """Check the open calls of `index` against the latest prices. Returns the calls that changed."""
        changed = []
        for sig in self.open_calls(index):
            row = chain[chain["symbol"] == sig["symbol"]]
            ltp = float(row.iloc[0]["ltp"]) if not row.empty and row.iloc[0]["ltp"] else None
            if ltp is not None:
                sig["last_ltp"] = ltp
                sig["high"] = max(sig["high"], ltp)
            bear = sig["direction"] == "BEARISH"
            opposite = view["direction"] in ("BULLISH", "BEARISH") and view["direction"] != sig["direction"] \
                and view["strength"] in CALL_MIN_STRENGTH
            mom_flip = bool(mom) and mom.get("direction") in ("BULLISH", "BEARISH") and mom["direction"] != sig["direction"]
            before = (sig["status"], sig["sl_now"])
            if sig["date"] != str(now.date()):
                self._close(sig, "EOD (not tracked)", sig["last_ltp"], now)
            elif ltp is not None and ltp <= sig["sl_now"]:
                self._close(sig, "TRAIL EXIT (cost)" if sig["t1_hit"] else "SL HIT", ltp, now)
            elif ltp is not None and ltp >= sig["t2"]:
                self._close(sig, "TARGET 2", ltp, now)
            elif (spot >= sig["spot_invalid"]) if bear else (spot <= sig["spot_invalid"]):
                self._close(sig, "INDEX SL", ltp or sig["last_ltp"], now)
            elif mom_flip:
                self._close(sig, "MOMENTUM REVERSAL", ltp or sig["last_ltp"], now)
            elif opposite:
                self._close(sig, "BUILD-UP REVERSAL", ltp or sig["last_ltp"], now)
            elif now.time().replace(tzinfo=None) >= CALL_END:
                self._close(sig, "TIME EXIT 3:00 PM", ltp or sig["last_ltp"], now)
            elif ltp is not None and ltp >= sig["t1"] and not sig["t1_hit"]:
                sig["t1_hit"] = True
                sig["sl_now"] = sig["entry"]
                sig["status"] = "OPEN (T1 hit, SL at cost)"
            if (sig["status"], sig["sl_now"]) != before:
                changed.append(sig)
        if changed:
            self._save()
        return changed


# ----------------------------------------------------------------------------------------------- module contract
MODULE_VERSION = "2.0.0"
PAPER_ONLY = True
ORDER_EXECUTION_ENABLED = False

def module_health():
    """Static capability/operating-mode report for the host dashboard."""
    return {"version": MODULE_VERSION, "paper_only": PAPER_ONLY,
            "order_execution_enabled": ORDER_EXECUTION_ENABLED,
            "analytics": ["full_expiry_pcr", "max_pain", "oi_concentration", "data_quality",
                          "model_iv_greeks", "paper_performance"]}
