"""
Pre-trade backtest gate.

A signal may become a paper trade only if the SAME strategy, replayed on the SAME stock's recent history with
the live exit rules, charges and slippage, shows a positive edge. The gate is FAIL-CLOSED: no history, too few
simulated trades, or a negative edge all mean "no trade". (The old logic blended thin samples with a hard-coded
prior, which let untested strategies pass.)

This module is pure maths on a list of per-trade results, so it can be unit tested without Streamlit or Kite.
"""
from dataclasses import dataclass, field

# ---- gate thresholds (research gates, not guarantees of profit) ----
BT_LOOKBACK_DAYS = 60          # calendar days of 15m candles replayed per stock
BT_MIN_TRADES = 5              # simulated trades needed for this stock + strategy
BT_MIN_EXPECTANCY_R = 0.10     # average net R per trade (after charges and slippage)
BT_MIN_PROFIT_FACTOR = 1.20    # gross win R / gross loss R
BT_MIN_WIN_RATE = 0.38         # break-even is ~33% at a 2.55R target, so 38% leaves a margin
BT_OOS_FRACTION = 1 / 3        # the most recent third of trades is the hold-out (out-of-sample) part
BT_OOS_MIN_TRADES = 3          # hold-out check applies only when it has at least this many trades
POOL_MIN_TRADES = 50           # strategy-wide evidence (all stocks) is enforced once it has this many trades
POOL_MIN_EXPECTANCY_R = 0.0


@dataclass
class GateResult:
    passed: bool
    reason: str
    trades: int = 0
    wins: int = 0
    win_rate: float = 0.0
    expectancy_r: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_r: float = 0.0
    oos_trades: int = 0
    oos_expectancy_r: float = 0.0
    exits: dict = field(default_factory=dict)
    same_bar_collisions: int = 0
    insufficient: bool = False       # True only when the verdict is "too few simulated trades" (NOT a bad edge)

    def as_dict(self):
        return dict(self.__dict__)

    def status(self):
        """PASS, INSUFFICIENT (not enough trades to judge: show as watch-only, never trade) or BLOCKED (judged and failed)."""
        return "PASS" if self.passed else "INSUFFICIENT" if self.insufficient else "BLOCKED"


def profit_factor(net_rs):
    gain = sum(r for r in net_rs if r > 0)
    loss = -sum(r for r in net_rs if r < 0)
    if loss <= 0:
        return float("inf") if gain > 0 else 0.0
    return gain / loss


def max_drawdown_r(net_rs):
    peak = cum = dd = 0.0
    for r in net_rs:
        cum += r
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return dd


def evaluate(trades, pool=None):
    """trades: chronological list of dicts with net_r, reason, both_touched. pool: optional dict
    {'trades': n, 'expectancy_r': x} for the same strategy across all stocks. Returns a GateResult."""
    n = len(trades)
    if n == 0:
        return GateResult(False, "no simulated trades in the history window", insufficient=True)
    rs = [float(t["net_r"]) for t in trades]
    wins = sum(1 for r in rs if r > 0)
    exits = {}
    for t in trades:
        exits[t["reason"]] = exits.get(t["reason"], 0) + 1
    res = GateResult(
        passed=False, reason="", trades=n, wins=wins, win_rate=wins / n,
        expectancy_r=sum(rs) / n, profit_factor=profit_factor(rs), max_drawdown_r=max_drawdown_r(rs),
        exits=exits, same_bar_collisions=sum(1 for t in trades if t.get("both_touched")),
    )
    k = int(round(n * BT_OOS_FRACTION))
    oos = rs[n - k:] if k else []
    res.oos_trades = len(oos)
    res.oos_expectancy_r = (sum(oos) / len(oos)) if oos else 0.0

    if n < BT_MIN_TRADES:
        res.reason = f"only {n} simulated trades (need {BT_MIN_TRADES})"
        res.insufficient = True
    elif res.expectancy_r < BT_MIN_EXPECTANCY_R:
        res.reason = f"expectancy {res.expectancy_r:+.2f}R is below {BT_MIN_EXPECTANCY_R:+.2f}R"
    elif res.profit_factor < BT_MIN_PROFIT_FACTOR:
        res.reason = f"profit factor {res.profit_factor:.2f} is below {BT_MIN_PROFIT_FACTOR:.2f}"
    elif res.win_rate < BT_MIN_WIN_RATE:
        res.reason = f"win rate {res.win_rate:.0%} is below {BT_MIN_WIN_RATE:.0%}"
    elif res.oos_trades >= BT_OOS_MIN_TRADES and res.oos_expectancy_r <= 0:
        res.reason = f"recent hold-out trades lose money ({res.oos_expectancy_r:+.2f}R)"
    elif pool and pool.get("trades", 0) >= POOL_MIN_TRADES and pool.get("expectancy_r", 0) <= POOL_MIN_EXPECTANCY_R:
        res.reason = f"strategy has no edge across stocks ({pool['expectancy_r']:+.2f}R over {pool['trades']} trades)"
    else:
        res.passed = True
        res.reason = "passed"
    return res
