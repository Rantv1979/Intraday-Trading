import sys, datetime as dt, math
import pandas as pd, hedge as hg

# --- pricing sanity
assert abs(hg.bs_price(100, 100, 1, 0.2, "CE", 0.0) - 7.9656) < 0.01          # textbook value
assert abs(hg.bs_price(100, 100, 1, 0.2, "PE", 0.0) - 7.9656) < 0.01
for ty, k in (("CE", 105), ("PE", 95)):
    p = hg.bs_price(100, k, 0.3, 0.27, ty); iv = hg.implied_vol(p, 100, k, 0.3, ty); assert abs(iv - 0.27) < 1e-4, iv
assert hg.implied_vol(0.0, 100, 100, 1, "CE") is None and hg.implied_vol(500, 100, 100, 1, "CE") is None
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
now = dt.datetime(2026, 12, 3, 11, 0, tzinfo=IST)
t = hg.years_to(dt.date(2026, 12, 8), now); assert 0.0135 < t < 0.016
assert hg.years_to(dt.date(2026, 12, 2), now) == 0.0

# --- synthetic NIFTY chain: spot 25500, step 50, lot 65
spot, atm, step, lot = 25500.0, 25500.0, 50, 65
rows = []
for k in range(24800, 26201, 50):
    for ty in ("CE", "PE"):
        intr = hg.intrinsic(ty, k, spot)
        rows.append({"strike": float(k), "type": ty, "symbol": f"NIFTY26D08{k}{ty}", "lot": lot,
                     "ltp": round(intr + 150 * math.exp(-abs(k - spot) / 250), 2)})
ch = pd.DataFrame(rows)
support, resistance = 25200.0, 25900.0
cap = 200000

# long exposure
rws, pay = hg.build_structures(ch, spot, atm, step, support, resistance, "BEARISH", "long", cap)
names = [r["Structure"] for r in rws]; print(names)
assert "Protective PE (ATM)" in names and "Collar (PE support + CE resistance)" in names and "Bear call spread (credit)" in names
assert "Bull put spread (credit)" not in names and not any("Protective CE" in n for n in names)
by = {r["Structure"]: r for r in rws}
pe_atm = ch[(ch.type == "PE") & (ch.strike == atm)].ltp.iloc[0]
p = by["Protective PE (ATM)"]
assert p["Net premium / lot"] == round(pe_atm * lot, 0) and p["Max loss / lot (alone)"] == round(pe_atm * lot, 0)
assert p["Lots in capital"] == int(cap // (pe_atm * lot))
# protective PE with 1 lot long: worst case = premium (at ATM strike) ; limited
assert abs(p["Worst case with 1 lot exposure"] - round(pe_atm * lot, 0)) <= 1
# collar alone has unlimited loss (short CE), but is sized on the combined worst case
c = by["Collar (PE support + CE resistance)"]
assert c["Max loss / lot (alone)"] == "unlimited" and c["Risk basis"].startswith("worst case") and c["Lots in capital"] >= 0
assert c["Worst case with 1 lot exposure"] > 0
# collar combined floor: spot->support loss + net debit
pe_s = ch[(ch.type == "PE") & (ch.strike == support)].ltp.iloc[0]; ce_r = ch[(ch.type == "CE") & (ch.strike == resistance)].ltp.iloc[0]
expect = ((spot - support) + (pe_s - ce_r)) * lot
assert abs(c["Worst case with 1 lot exposure"] - expect) <= 1, (c["Worst case with 1 lot exposure"], expect)
# credit spread: defined risk = width - credit
bc = by["Bear call spread (credit)"]
ce_up = ch[(ch.type == "CE") & (ch.strike == resistance)].ltp.iloc[0]; ce_up2 = ch[(ch.type == "CE") & (ch.strike == resistance + 100)].ltp.iloc[0]
assert abs(bc["Max loss / lot (alone)"] - ((100 - (ce_up - ce_up2)) * lot)) <= 1 and bc["Net premium / lot"] < 0
# scenarios: protective PE + long exposure is flat-ish on a crash, and hedge alone gains
sc = hg.scenario_table(pay, spot, "long", lot); print(sc[["Structure", "-3%", "0%", "+3%"]].to_string())
r_ = sc[sc.Structure == "Protective PE (ATM)"].iloc[0]; assert r_["-3%"] > -1.1 * pe_atm * lot and r_["+3%"] > r_["0%"]
alone = hg.scenario_table(pay, spot, None, lot); assert alone[alone.Structure == "Protective PE (ATM)"]["-3%"].iloc[0] > 0

# short exposure mirrors
rws2, _ = hg.build_structures(ch, spot, atm, step, support, resistance, "BULLISH", "short", cap)
n2 = [r["Structure"] for r in rws2]; assert "Protective CE (ATM)" in n2 and "Bull put spread (credit)" in n2 and not any("Protective PE" in n for n in n2)
# no exposure + neutral: both families and both credit spreads
rws3, _ = hg.build_structures(ch, spot, atm, step, support, resistance, "NEUTRAL / RANGE", None, cap)
n3 = [r["Structure"] for r in rws3]; assert "Protective PE (ATM)" in n3 and "Protective CE (ATM)" in n3 and "Bull put spread (credit)" in n3 and "Bear call spread (credit)" in n3
assert [r for r in rws3 if r["Structure"].startswith("Collar")][0]["Lots in capital"] == 0     # unlimited alone and no exposure: cannot size
# wall too close to ATM falls back to 3 strikes
r4, _ = hg.build_structures(ch, spot, atm, step, 25480.0, 25520.0, "BEARISH", "long", cap)
assert "BUY 25350 PE" in [x for x in r4 if x["Structure"].startswith("Protective PE (at")][0]["Legs"]

# --- calendar
t_n, t_f = 0.015, 0.06
iv = 0.16
near = hg.bs_price(spot, 25500, t_n, iv, "PE"); far = hg.bs_price(spot, 25500, t_f, iv, "PE")
cal = hg.calendar_spread("PE", 25500, near, far, spot, t_n, t_f, lot, cap)
assert abs(cal["iv_far"] - 16.0) < 0.2 and abs(cal["iv_near"] - 16.0) < 0.2
assert abs(cal["debit"] - (far - near)) < 0.01 and cal["lots"] == int(cap // (cal["debit"] * lot))
sc = cal["scenarios"]; print(sc)
assert sc["0%"] > 0 and sc["0%"] > sc["-3%"] and sc["0%"] > sc["+3%"]               # best near the strike
assert sc["-3%"] >= -cal["max_loss_per_lot"] - 1 and sc["+3%"] >= -cal["max_loss_per_lot"] - 1   # loss capped near the debit
assert hg.calendar_spread("PE", 25500, near, far, spot, t_f, t_n, lot, cap) is None
print("HEDGE TESTS OK")

# --- recommend()
rws, pay = hg.build_structures(ch, spot, atm, step, support, resistance, "BEARISH", "long", cap)
notional = spot * lot
r1 = hg.recommend(rws, pay, spot, lot, "long", notional, 200000)
assert r1["status"] == "ok" and r1["hedge_lots"] == 1 and r1["name"] == "Protective PE (ATM)", r1.get("name")
assert r1["cost"] == round(pe_atm * lot, 0) and abs(r1["worst_hedged"] - r1["cost"]) <= 1
assert r1["worst_unhedged"] == round(notional * 0.10, 0) and r1["alt"] is not None and r1["alt"]["cost"] <= r1["cost"]
sc = r1["scenarios"]; assert list(sc.index) == ["Without hedge", "With hedge"] and sc.loc["With hedge", "-3%"] > sc.loc["Without hedge", "-3%"]
assert sc.loc["Without hedge", "0%"] == 0 and sc.loc["With hedge", "0%"] == -r1["cost"]
# smaller budget forces a cheaper hedge (collar has the smallest worst case among the cheap ones)
r2 = hg.recommend(rws, pay, spot, lot, "long", notional, 5000)
assert r2["status"] == "ok" and r2["name"].startswith("Collar") and r2["cost"] <= 5000, r2.get("name")
# 2 lakh exposure is a fraction of a lot: say so, do not build a trade
r3 = hg.recommend(rws, pay, spot, lot, "long", 200000, 200000)
assert r3["status"] == "too_small" and r3["coverage"] > 8 and r3["one_lot_cost"] > 0
# 3 lots of exposure -> 3 lots of hedge, cost x3
r4 = hg.recommend(rws, pay, spot, lot, "long", 3 * notional, 200000)
assert r4["hedge_lots"] == 3 and r4["cost"] == 3 * round(pe_atm * lot, 0) or abs(r4["cost"] - 3 * pe_atm * lot) <= 2
# nothing affordable
r5 = hg.recommend([x for x in rws if x["Structure"].startswith("Protective")], pay, spot, lot, "long", notional, 100)
assert r5["status"] == "over_budget" and r5["cheapest_cost"] > 100
# short exposure uses calls
rs, ps = hg.build_structures(ch, spot, atm, step, support, resistance, "BULLISH", "short", cap)
r6 = hg.recommend(rs, ps, spot, lot, "short", notional, 200000); assert r6["status"] == "ok" and "CE" in r6["legs"] and r6["scenarios"].loc["With hedge", "+3%"] > r6["scenarios"].loc["Without hedge", "+3%"]
assert hg.recommend(rws, pay, spot, lot, None, notional, 1000)["status"] == "no_exposure"
print("RECOMMEND TESTS OK")

# --- adjustment / kinds / wall strikes
dn, up = hg.wall_strikes(ch, spot, atm, step, support, resistance); assert (dn, up) == (25200.0, 25900.0)
rws, pay = hg.build_structures(ch, spot, atm, step, support, resistance, "NEUTRAL / RANGE", "long", cap)
for r in rws:
    k = hg.kind_of(r["Structure"]); assert k in hg.MARGIN_HINT, r["Structure"]
    txt = hg.adjustment(r["Structure"], r["_legs"], spot); assert "Index" in txt and "expiry" in txt.lower() and len(txt) > 40, txt
byn = {r["Structure"]: r for r in rws}
assert "26,000" not in hg.adjustment("Protective PE (ATM)", byn["Protective PE (ATM)"]["_legs"], spot)
assert "25,892" in hg.adjustment("Protective PE (ATM)", byn["Protective PE (ATM)"]["_legs"], spot) or "25,882" in hg.adjustment("Protective PE (ATM)", byn["Protective PE (ATM)"]["_legs"], spot)   # 25500*1.015 = 25,882.5
assert hg.kind_of("Calendar PE 25500") == "Calendar" and "25,245" in hg.adjustment("Calendar PE", [{"strike": 25500.0}], spot, 25500.0)
print("ADJUST TESTS OK")
