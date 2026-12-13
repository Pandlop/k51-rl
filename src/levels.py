import numpy as np
import pandas as pd

TZ = "America/New_York"
MIN_ATR, MAX_ATR, MERGE = 0.25, 3.0, 0.05
SNAP_LEVELS = ["high_1h", "low_1h", "high_4h", "low_4h", "pm_high", "pm_low"]


def boundary_snapshots(snaps):
    """First snapshot of each :00/:15/:30/:45 minute = the just-completed 15-min bar."""
    s = snaps.sort_values("recv")
    m = s.recv.dt.floor("min")
    first = ~m.duplicated()
    return s[first & (m.dt.minute % 15 == 0)][["recv", "ma20", "ma40"]].rename(
        columns={"recv": "b_recv", "ma20": "ma20_done", "ma40": "ma40_done"})


def prior_day_hl(bars):
    """Previous session's regular-hours high/low, keyed by session date."""
    rth = bars.between_time("09:30", "15:59")
    daily = rth.groupby(rth.index.date).agg(pdh=("high", "max"), pdl=("low", "min"))
    return daily.shift(1)


def add_level_inputs(grid, snaps, bars):
    """Attach the completed-bar MAs and prior-day high/low to each decision row."""
    b = boundary_snapshots(snaps)
    g = pd.merge_asof(grid.sort_values("recv"), b.sort_values("b_recv"),
                      left_on="recv", right_on="b_recv", direction="backward")
    pd_hl = prior_day_hl(bars)
    g["pdh"] = g.day.map(pd_hl.pdh)
    g["pdl"] = g.day.map(pd_hl.pdl)
    stale = (g.recv - g.b_recv) > pd.Timedelta(minutes=16)
    g.loc[stale, ["ma20_done", "ma40_done"]] = np.nan
    return g


def targets(row, side):
    """Target distances ($) for T1/T2/T3 at one decision. None = unavailable."""
    price, atr = row["close"], row["atr"]
    levels = [row[c] for c in SNAP_LEVELS + ["ma20_done", "ma40_done", "pdh", "pdl"]]
    levels = np.array([x for x in levels if pd.notna(x)], dtype=float)
    d = side * (levels - price)                          # distance in the trade direction
    d = np.sort(d[(d >= MIN_ATR * atr) & (d <= MAX_ATR * atr)])
    merged = []
    for x in d:                                          # merge levels closer than $0.05
        if not merged or x - merged[-1] > MERGE:
            merged.append(x)
    return {"T1": atr,
            "T2": merged[0] if len(merged) > 0 else None,
            "T3": merged[1] if len(merged) > 1 else None}