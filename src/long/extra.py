"""Study 2b (exploratory, test days reused): extra features suggested by a literature review.

  implied move : 7-day ATM straddle from our own chain -> iv_atm, impl40_atr, iv_chg_day
  VIX family   : Cboe daily history -> prior close and today's open for VIX / VIX9D / VIX1D,
                 term ratios, VIX-implied 40-min move / ATR, ATM IV minus prior VIX9D
  time         : minutes since 09:30, :00/:30 slot flag, day return so far, overnight gap (ATR units)
  macro        : FOMC decision day (+ after 14:00), CPI day, jobs-report day (BLS / Fed calendars)

Everything is known at the decision instant (recv). Writes data/processed/long_grid_x.parquet.
Needs data/raw/cboe/{VIX,VIX9D,VIX1D}_History.csv.
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd

TZ = "America/New_York"
SRC = Path("data/raw/option_quotes_dte7")
MOVE40 = math.sqrt(40 / (252 * 390))          # 40 trading minutes as a fraction of a year

# release / decision dates (BLS schedule incl. 2025-26 shutdown revisions; Fed FOMC calendar)
FOMC = ["2024-12-18", "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17",
        "2025-10-29", "2025-12-10", "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29",
        "2026-09-16", "2026-10-28"]
CPI = ["2024-12-11", "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10", "2025-05-13", "2025-06-11",
       "2025-07-15", "2025-08-12", "2025-09-11", "2025-10-24", "2025-12-18", "2026-01-13", "2026-02-13",
       "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10", "2026-07-14", "2026-08-12", "2026-09-11",
       "2026-10-14", "2026-11-10"]
NFP = ["2024-12-06", "2025-01-10", "2025-02-07", "2025-03-07", "2025-04-04", "2025-05-02", "2025-06-06",
       "2025-07-03", "2025-08-01", "2025-09-05", "2025-11-20", "2025-12-16", "2026-01-09", "2026-02-11",
       "2026-03-06", "2026-04-03", "2026-05-08", "2026-06-05", "2026-07-02", "2026-08-07", "2026-09-04",
       "2026-10-02", "2026-11-06"]

EXTRA = ["iv_atm", "impl40_atr", "iv_chg_day",
         "vix_prev", "vix_open", "vix9d_prev", "vix1d_prev", "vix1d_open", "term_9d", "term_1d",
         "vix_move40_atr", "iv_minus_vix9d",
         "mins", "half_hour", "day_ret_atr", "gap_atr",
         "fomc", "fomc_post", "cpi", "nfp"]


def cboe(name):
    df = pd.read_csv(f"data/raw/cboe/{name}_History.csv")
    df.columns = [c.strip().upper() for c in df.columns]
    df["day"] = pd.to_datetime(df["DATE"]).dt.date
    df = df.set_index("day").sort_index()
    out = pd.DataFrame({"open": df["OPEN"], "close": df["CLOSE"]}).astype(float)
    out["prev"] = out.close.shift(1)
    return out


def straddle_iv(q, t, spot):
    """ATM implied vol from the 7-day straddle at minute t (straddle ~ 0.8 * S * iv * sqrt(T))."""
    m = q[q.timestamp == t]
    m = m[(m.bid > 0) & (m.ask > m.bid)]
    if m.empty:
        return np.nan
    k = m.strike.iloc[(m.strike - spot).abs().argsort().iloc[0]]
    c, p = m[(m.strike == k) & (m.right == "CALL")], m[(m.strike == k) & (m.right == "PUT")]
    if c.empty or p.empty:
        return np.nan
    strad = (c.bid.iloc[0] + c.ask.iloc[0]) / 2 + (p.bid.iloc[0] + p.ask.iloc[0]) / 2
    exp = pd.Timestamp(c.expiration.iloc[0]).tz_localize(TZ) + pd.Timedelta(hours=16)
    T = (exp - t).total_seconds() / (365 * 86400)
    return strad / (0.8 * spot * math.sqrt(T)) if T > 0 else np.nan


def main():
    g = pd.read_parquet("data/processed/long_grid.parquet")
    m1 = pd.read_parquet("data/raw/massive_1m_long.parquet").set_index("ts").sort_index()
    rth = m1[(m1.index.time >= pd.Timestamp("09:30").time()) & (m1.index.time < pd.Timestamp("16:00").time())]
    day_open = rth.groupby(rth.index.date).open.first()
    day_close = rth.groupby(rth.index.date).close.last()
    prev_close = day_close.shift(1)

    # implied move from our own chain
    iv = []
    for day, rows in g.groupby("day"):
        q = pd.read_parquet(SRC / f"{day}.parquet")
        for r in rows.itertuples():
            iv.append((r.Index, straddle_iv(q, r.recv.ceil("min"), r.close)))
    g["iv_atm"] = pd.Series(dict(iv))
    g["impl40_atr"] = g.iv_atm * g.close * MOVE40 / g.atr
    g["iv_chg_day"] = g.iv_atm - g.groupby("day").iv_atm.transform("first")

    # VIX family (prior close, today's open: both known before 09:45)
    vix, v9, v1 = cboe("VIX"), cboe("VIX9D"), cboe("VIX1D")
    g["vix_prev"], g["vix_open"] = g.day.map(vix.prev), g.day.map(vix.open)
    g["vix9d_prev"] = g.day.map(v9.prev)
    g["vix1d_prev"], g["vix1d_open"] = g.day.map(v1.prev), g.day.map(v1.open)
    g["term_9d"] = g.vix9d_prev / g.vix_prev
    g["term_1d"] = g.vix1d_open / g.vix_open
    g["vix_move40_atr"] = g.vix_open / 100 * g.close * MOVE40 / g.atr
    g["iv_minus_vix9d"] = 100 * g.iv_atm - g.vix9d_prev

    # time
    t930 = pd.to_datetime(g.day.astype(str)).dt.tz_localize(TZ) + pd.Timedelta(hours=9, minutes=30)
    g["mins"] = (g.slot - t930).dt.total_seconds() / 60
    g["half_hour"] = g.slot.dt.minute.isin([0, 30]).astype(float)
    g["day_ret_atr"] = (g.close - g.day.map(day_open)) / g.atr
    g["gap_atr"] = (g.day.map(day_open) - g.day.map(prev_close)) / g.atr

    # macro calendar
    d = lambda xs: {pd.Timestamp(x).date() for x in xs}
    g["fomc"] = g.day.isin(d(FOMC)).astype(float)
    g["fomc_post"] = (g.fomc.astype(bool) & (g.slot.dt.hour >= 14)).astype(float)
    g["cpi"] = g.day.isin(d(CPI)).astype(float)
    g["nfp"] = g.day.isin(d(NFP)).astype(float)

    g.to_parquet("data/processed/long_grid_x.parquet", index=False)
    pd.set_option("display.width", 200)
    print(f"{len(g):,} decisions, {len(EXTRA)} extra features")
    print(g[EXTRA].describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string())
    print("macro days:", int(g.groupby("day").fomc.first().sum()), "FOMC,",
          int(g.groupby("day").cpi.first().sum()), "CPI,", int(g.groupby("day").nfp.first().sum()), "NFP")


if __name__ == "__main__":
    main()
