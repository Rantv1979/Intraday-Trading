import datetime as dt, random
import pandas as pd
import backtest_gate as bg, option_chain as oc

# ---------- gate ----------
mk = lambda rs: [{"net_r": r, "reason": "TARGET", "both_touched": False} for r in rs]
assert not bg.evaluate([]).passed
assert "only 3" in bg.evaluate(mk([1,1,1])).reason
good = bg.evaluate(mk([2.5,-1,2.5,-1,-1,2.5,-1,2.5]))
assert good.passed, good.reason
bad = bg.evaluate(mk([-1,-1,2.5,-1,-1,-1,-1]))
assert not bad.passed
oos_bad = bg.evaluate(mk([2.5,2.5,2.5,2.5,-1,2.5,-1,-1,-1]))   # edge positive overall but recent trades lose
print("oos case:", oos_bad.passed, oos_bad.reason)
pool = bg.evaluate(mk([2.5,-1,2.5,-1,-1,2.5,-1,2.5]), pool={"trades":80,"expectancy_r":-0.1})
assert not pool.passed and "across stocks" in pool.reason
print("gate ok:", good.expectancy_r, good.profit_factor)

# ---------- option chain ----------
assert oc.classify_buildup(2,3)=="Long Build-up" and oc.classify_buildup(-2,3)=="Short Build-up"
assert oc.classify_buildup(2,-3)=="Short Covering" and oc.classify_buildup(-2,-3)=="Long Unwinding"
assert oc.classify_buildup(0.1,3)=="No clear build"

today = dt.date(2026,12,2); exp = dt.date(2026,12,8)
rows=[]; tok=1000
for s in range(24000, 26001, 50):
    for t in ("CE","PE"):
        tok+=1
        rows.append({"instrument_token":tok,"tradingsymbol":f"NIFTY26D08{s}{t}","name":"NIFTY","strike":float(s),
                     "instrument_type":t,"expiry":exp,"lot_size":75})
class MockKite:
    def __init__(s): s.rows=rows
    def instruments(s, ex): return s.rows
    def quote(s, keys):
        out={}
        for k in keys:
            if k=="NSE:NIFTY 50": out[k]={"last_price":25012,"ohlc":{"close":24900}}; continue
            sym=k.split(":")[1]; r=next(x for x in s.rows if x["tradingsymbol"]==sym)
            strike=r["strike"]; intr=max(25012-strike,0) if r["instrument_type"]=="CE" else max(strike-25012,0)
            ltp=intr+60*max(0.1,1-abs(strike-25012)/800)
            # bullish scenario: puts short build-up (price down, OI up), calls long build-up
            if r["instrument_type"]=="PE": q={"last_price":ltp,"ohlc":{"close":ltp*1.1},"oi":1_200_000+(strike==24900)*900_000,"volume":1}
            else: q={"last_price":ltp,"ohlc":{"close":ltp*0.9},"oi":800_000+(strike==25200)*700_000,"volume":1}
            out[k]=q
        return out
    def historical_data(s, tok, f, t, interval, oi=False):
        return [{"date":dt.datetime(2026,12,1),"oi":800_000}, {"date":dt.datetime(2026,12,2),"oi":999}]

k=MockKite()
c=oc.load_contracts(k,"NIFTY"); assert len(c)==len(rows)
assert oc.list_expiries(c,today)==[exp]
spot=oc.fetch_spot(k,"NIFTY"); assert abs(spot["change_pct"]-0.4498)<0.01
win,atm=oc.select_window(c,exp,spot["ltp"],12); assert atm==25000
disp,_=oc.select_window(c,exp,spot["ltp"],6)
cache={}
prev=oc.fetch_prev_oi(k,disp["instrument_token"].tolist()[:4],cache,today,pause=0)
assert all(v==800000 for v in prev.values()), prev
prev=oc.fetch_prev_oi(k,win["instrument_token"].tolist(),cache,today,pause=0)
q=oc.fetch_quotes(k,"NFO",win["tradingsymbol"].tolist())
allstr=sorted(c[c.expiry==exp]["strike"].unique())
chain=oc.build_chain(win,q,"NFO",prev,oc.SnapshotStore(),atm,allstr)
print(chain[["strike","type","moneyness","buildup"]].query("strike in [24950,25000,25050]").to_string())
a=oc.analyze(chain,spot["ltp"],spot["change_pct"],atm,50)
print({k_:a[k_] for k_ in ("direction","strength","score","basis","pcr","max_pain","support","resistance")})
for i in a["ideas"]: print(i)
assert a["direction"]=="BULLISH"
assert chain[(chain.strike==25000)&(chain.type=="CE")].moneyness.iloc[0]=="ATM"
assert chain[(chain.strike==24950)&(chain.type=="CE")].moneyness.iloc[0]=="ITM-1"
assert chain[(chain.strike==24950)&(chain.type=="PE")].moneyness.iloc[0]=="OTM-1"
print(oc.wide_view(chain).shape)
# snapshot store: no reference until 10 min old
st_=oc.SnapshotStore(); st_.record(1,100,1000,now=0); assert st_.reference(1,now=300) is None
assert st_.reference(1,now=700)==(0,100,1000)
print("ALL OK")
