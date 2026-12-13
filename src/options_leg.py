import math
from functools import lru_cache
import numpy as np
import pandas as pd

from vollib.black_scholes.implied_volatility import implied_volatility
from vollib.black_scholes.greeks.analytical import delta as bs_delta

TZ = "America/New_York"
RISK = 200.0          # $ risk per trade (1R)
MAX_RISK_ONE = 300.0  # untradeable if one contract risks more
MAX_N = 10
MIN_MID = 5.00
COMMISSION = 0.65     # $ per contract per side
R_RATE = 0.04         # risk-free rate for implied vol


class DayQuotes:
    """Fast lookups into one day's option quotes."""

    def __init__(self, q):
        q = q.copy()
        q["valid"] = (q.bid > 0) & (q.ask > 0) & (q.bid_size > 0) & (q.ask_size > 0) & (q.bid <= q.ask)
        q["mid"] = (q.bid + q.ask) / 2
        self.by_time = {t: g for t, g in q.groupby("timestamp")}
        self.by_contract = {k: g.set_index("timestamp").sort_index()
                            for k, g in q.groupby(["right", "strike"])}

    @classmethod
    def load(cls, date, src="option_quotes"):
        """src: 'option_quotes' (nearest expiry >= 3 days) or e.g. 'option_quotes_dte7'."""
        return cls(pd.read_parquet(f"data/raw/{src}/{date}.parquet"))

    def select(self, t, spot, side, mode="first_itm", target_delta=0.80):
        """Rule-chosen ITM contract at instant t, or None.
        mode='first_itm': the ITM strike closest to the money with mid >= MIN_MID (default).
        mode='delta':     among valid ITM strikes with mid >= MIN_MID, the one whose |delta| is closest
                          to target_delta (deeper ITM = fewer contracts, less time value)."""
        chain = self.by_time.get(t)
        if chain is None:
            return None
        if side == 1:
            c = chain[(chain.right == "CALL") & (chain.strike < spot)].sort_values("strike", ascending=False)
        else:
            c = chain[(chain.right == "PUT") & (chain.strike > spot)].sort_values("strike")
        c = c[c.valid & (c.mid >= MIN_MID)]
        if c.empty:
            return None
        if mode == "first_itm":
            return c.iloc[0]
        c = c.head(15)
        d = np.array([abs_delta(r.mid, spot, r.strike, t, r.expiration, side) for r in c.itertuples()])
        if np.all(np.isnan(d)):
            return c.iloc[0]
        return c.iloc[int(np.nanargmin(np.abs(d - target_delta)))]

    def quote_at(self, right, strike, t):
        """First valid quote of this contract at or after t: (row, is_late) or (None, None)."""
        g = self.by_contract.get((right, strike))
        if g is None:
            return None, None
        later = g.loc[t:]
        later = later[later.valid]
        if later.empty:
            return None, None
        return later.iloc[0], later.index[0] > t


def year_frac(t, expiration):
    expiry = pd.Timestamp(expiration).tz_localize(TZ) + pd.Timedelta(hours=16)
    return max((expiry - t).total_seconds(), 60) / (365 * 24 * 3600)


@lru_cache(maxsize=200_000)
def abs_delta(mid, spot, strike, t, expiration, side):
    flag = "c" if side == 1 else "p"
    T = year_frac(t, expiration)
    try:
        iv = implied_volatility(mid, spot, strike, T, R_RATE, flag)
        return abs(bs_delta(flag, spot, strike, T, R_RATE, iv))
    except Exception:
        return np.nan


def option_trade(trade, dq, side, atr, mode="first_itm", fill="askbid", target_delta=0.80):
    """trade: dict from simulate_trade. dq: DayQuotes for that day. atr: frozen at the decision.
    mode: contract rule (see DayQuotes.select). fill: 'askbid' (buy ask, sell bid) or 'mid' (both at mid)."""
    t_in, spot = trade["entry_ts"], trade["entry_px"]
    c = dq.select(t_in, spot, side, mode, target_delta)
    if c is None:
        return {"tradeable": False, "why": "no_valid_contract"}

    d = abs_delta(c.mid, spot, c.strike, t_in, c.expiration, side)
    delta_missing = np.isnan(d)
    d_used = 1.0 if delta_missing else d

    risk_one = atr * d_used * 100
    if risk_one > MAX_RISK_ONE:
        return {"tradeable": False, "why": "one_contract_too_risky", "risk_one": risk_one}
    n = int(min(MAX_N, max(1, math.floor(RISK / risk_one))))

    right = "CALL" if side == 1 else "PUT"
    q_out, late = dq.quote_at(right, c.strike, trade["exit_instant"])
    if q_out is None:
        return {"tradeable": False, "why": "no_exit_quote"}

    if fill == "mid":
        ask_in, bid_out = c.mid, q_out.mid
    else:
        ask_in, bid_out = c.ask, q_out.bid
    pnl = n * 100 * (bid_out - ask_in) - 2 * COMMISSION * n
    return {
        "tradeable": True, "right": right, "strike": c.strike, "expiration": c.expiration,
        "n": n, "delta": d, "delta_missing": delta_missing,
        "planned_risk": n * risk_one,
        "ask_in": ask_in, "bid_out": bid_out, "spread_in": c.ask - c.bid,
        "spread_out": q_out.ask - q_out.bid, "mid_in": c.mid, "mid_out": q_out.mid,
        "ask_size_short": c.ask_size < n, "exit_quote_late": bool(late),
        "pnl": pnl, "R": pnl / RISK, "ret_premium": pnl / (n * 100 * ask_in),
    }


def shares_trade(trade, atr, cost_bps=1.0):
    "The same trade on SPY shares with the same $200 risk."
    shares = math.floor(RISK / atr)
    gross = shares * trade["pnl_per_share"]
    cost = cost_bps / 1e4 * shares * (trade["entry_px"] + trade["exit_px"])
    pnl = gross - cost
    return {"shares": shares, "pnl": pnl, "R": pnl / RISK}