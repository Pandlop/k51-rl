"""Decision-grid steps shared by build_grid (long study) and build_grid3 (Study 3)."""
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from src.levels import targets, prior_day_hl
from src.options_leg import DayQuotes

TZ = "America/New_York"
LAST_DAY = pd.Timestamp("2026-11-30").date()
WARMUP_SESSIONS = 10
SRC = "option_quotes_dte7"


def session_closes(first_day):
    cal = mcal.get_calendar("NYSE").schedule(start_date=str(first_day), end_date=str(LAST_DAY))
    return {d.date(): c.tz_convert(TZ) for d, c in cal.market_close.items()}


def decision_grid(g, bars, closes):
    """One decision per regular-hours 15-min bar close, 09:45 .. close-30min, with side, green starts and T2/T3."""
    g = g.copy()
    g["slot"] = g.index + pd.Timedelta(minutes=15)                 # decision at the bar close
    g["recv"] = g.slot + pd.Timedelta(seconds=2)
    g["day"] = g.index.date
    g = g[g.day.isin(set(closes)) & (g.day <= LAST_DAY)]
    close_t = g.day.map(closes)
    g = g[(g.index.time >= pd.Timestamp("09:30").time()) & (g.slot <= close_t - pd.Timedelta(minutes=30))].copy()
    sessions = sorted(g.day.unique())[WARMUP_SESSIONS:]
    g = g[g.day.isin(set(sessions))]

    g["sideK"] = np.where(g.side == "LONG", 1, -1)
    g["green"] = g.color == "green"
    g["start"] = g.green & ~g.groupby("day").green.shift(1, fill_value=False)
    g["bar_progress_pct"] = 100.0                                    # bar-close values
    g["ma20_done"], g["ma40_done"] = g.ma20, g.ma40                  # completed-bar MAs
    pd_hl = prior_day_hl(bars)
    g["pdh"], g["pdl"] = g.day.map(pd_hl.pdh), g.day.map(pd_hl.pdl)
    for side, s in [(1, "L"), (-1, "S")]:
        t = g.apply(lambda r: targets(r, side), axis=1, result_type="expand")
        g[f"T2{s}"], g[f"T3{s}"] = t["T2"], t["T3"]
    return g


def add_contract_costs(g):
    """Spread and premium/ATR of the contract each side would buy; drops sessions without option quotes."""
    cols = {k: [] for k in ["spr_L", "prem_L", "spr_S", "prem_S"]}
    have, cache = [], {}
    for r in g.itertuples():
        if r.day not in cache:
            try:
                cache = {r.day: DayQuotes.load(r.day, SRC)}
            except FileNotFoundError:
                cache = {r.day: None}
        q = cache[r.day]
        have.append(q is not None)
        for side, s in [(1, "L"), (-1, "S")]:
            c = q.select(r.recv.ceil("min"), r.close, side) if q is not None else None
            cols[f"spr_{s}"].append(np.nan if c is None else (c.ask - c.bid) / c.mid)
            cols[f"prem_{s}"].append(np.nan if c is None else c.mid / r.atr)
    for k, v in cols.items():
        g[k] = v
    g["has_quotes"] = have
    miss = sorted(set(g.day[~g.has_quotes]))
    if miss:
        print(f"WARNING: {len(miss)} sessions without option quotes (dropped), e.g. {miss[:3]}")
    return g[g.has_quotes].reset_index(names="bar_open")


def walk_forward(sessions, first_test, n_folds, n_test, n_val):
    """Expanding training window, n_val validation sessions, 1-session embargo before each test block."""
    folds = []
    for k in range(n_folds):
        ts = first_test + k * n_test
        train_all = sessions[:ts - 1]
        folds.append({"fold": k + 1, "train": [str(d) for d in train_all[:-n_val]],
                      "val": [str(d) for d in train_all[-n_val:]],
                      "test": [str(d) for d in sessions[ts:ts + n_test]]})
    return folds


def print_folds(folds):
    for f in folds:
        print(f"  fold {f['fold']}: train {len(f['train'])} ({f['train'][0]}..{f['train'][-1]}), "
              f"val {f['val'][0]}..{f['val'][-1]}, test {f['test'][0]}..{f['test'][-1]}")
