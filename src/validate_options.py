import glob
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from vollib.black_scholes.implied_volatility import implied_volatility
from vollib.black_scholes.greeks.analytical import delta as bs_delta
from src.options_leg import year_frac, MIN_MID

R = 0.0422          # average 3-month T-bill yield, Jun-Nov 2026
TZ = "America/New_York"

# load
q = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/raw/option_quotes/*.parquet"))])
q["date"] = q.timestamp.dt.date
bars = pd.read_parquet("data/raw/massive_1m.parquet").set_index("ts").sort_index()

cal = mcal.get_calendar("NYSE").schedule(start_date=str(q.date.min()), end_date=str(q.date.max()))
close_t = {d.date(): c.tz_convert(TZ) for d, c in cal.market_close.items()}
q["close_t"] = q.date.map(close_t)
after_close = q.timestamp > q.close_t
print(f"rows: {len(q):,}  after the session close (early-close days): {after_close.sum():,}")
q = q[~after_close].copy()

# 1. row quality
q["one_sided"] = (q.bid <= 0) | (q.ask <= 0) | (q.bid_size == 0) | (q.ask_size == 0)
q["zero_bid"] = q.bid <= 0
q["crossed"] = q.bid > q.ask
q["valid"] = ~(q.one_sided | q.crossed)
q["mid"] = (q.bid + q.ask) / 2
print("\n1. ROW QUALITY (session hours)")
print(q[["one_sided", "zero_bid", "crossed"]].mean().map("{:.3%}".format).to_string())

# 2. timestamp meaning (put-call parity vs Massive)
v = q[q.valid]
calls = v[v.right == "CALL"].set_index(["timestamp", "strike"]).mid
puts = v[v.right == "PUT"].set_index(["timestamp", "strike"]).mid
par = (calls - puts).dropna().reset_index(name="cmp")
par["S_impl"] = par.strike + par.cmp
par = par.merge(bars[["open", "close"]], left_on="timestamp", right_index=True, how="inner")
par["spot_open"] = par.open
# keep the strike closest to the money at each minute (most reliable parity)
par["dist"] = (par.strike - par.spot_open).abs()
par = par.sort_values("dist").groupby("timestamp").head(1).sort_values("timestamp")
par["day"] = par.timestamp.dt.date
d = par.groupby("day")[["S_impl", "open", "close"]].diff().dropna()
print("\n2. TIMESTAMP CHECK: correlation of 1-minute changes")
print(f"   implied SPY vs Massive OPEN of bar starting at T  (instant T):      {d.S_impl.corr(d.open):.3f}")
print(f"   implied SPY vs Massive CLOSE of bar starting at T (instant T+1m):  {d.S_impl.corr(d.close):.3f}")

# 3. tradability at decision points
def pick(chain, spot, right):
    if right == "CALL":
        c = chain[(chain.right == "CALL") & (chain.strike < spot)].sort_values("strike", ascending=False)
    else:
        c = chain[(chain.right == "PUT") & (chain.strike > spot)].sort_values("strike")
    c = c[c.valid & (c.mid >= MIN_MID)]
    return None if c.empty else c.iloc[0]

rows = []
for day, g in q.groupby("date"):
    slots = pd.date_range(f"{day} 09:35", f"{day} 15:30", freq="5min", tz=TZ)
    slots = slots[slots < close_t[day] - pd.Timedelta(minutes=30)]   # entry cutoff
    by_t = dict(tuple(g.groupby("timestamp")))
    for t in slots:
        entry_q = t + pd.Timedelta(minutes=1)        # quote at the close of the entry minute
        if entry_q not in by_t or t not in bars.index:
            rows.append({"t": t, "side": "both", "found": False}); continue
        spot = bars.loc[t, "open"]
        chain = by_t[entry_q]
        for right, side in [("CALL", "long"), ("PUT", "short")]:
            c = pick(chain, spot, right)
            if c is None:
                rows.append({"t": t, "side": side, "found": False}); continue
            T = year_frac(entry_q, c.expiration)
            flag = "c" if right == "CALL" else "p"
            try:
                iv = implied_volatility(c.mid, spot, c.strike, T, R, flag)
                dl = bs_delta(flag, spot, c.strike, T, R, iv)
            except Exception:
                iv, dl = np.nan, np.nan
            rows.append({"t": t, "side": side, "found": True, "spot": spot, "strike": c.strike,
                         "itm": abs(spot - c.strike), "mid": c.mid, "spread": c.ask - c.bid,
                         "spread_pct": (c.ask - c.bid) / c.mid, "ask_size": c.ask_size,
                         "dte_days": T * 365, "iv": iv, "delta": dl})

dp = pd.DataFrame(rows)
dp.to_parquet("data/processed/decision_contracts.parquet", index=False)
f = dp[dp.found]
print(f"\n3. DECISION POINTS: {dp.t.nunique():,} slots")
print(dp.groupby("side").found.mean().map("{:.2%}".format).to_string())
print(f.groupby("side")[["itm", "mid", "spread", "spread_pct", "ask_size", "dte_days", "delta"]]
      .describe(percentiles=[.05, .5, .95]).T.round(3).to_string())
print(f"\ndelta could not be computed: {f.delta.isna().mean():.2%}")
print(f"ask_size < 3 contracts: {(f.ask_size < 3).mean():.2%}")