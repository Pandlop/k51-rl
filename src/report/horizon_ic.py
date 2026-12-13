"""Direction predictability of SPY from the K51 (and TECH) state at horizons from 15 minutes to 5 days.

Walk-forward gradient boosting per horizon on the Study 3 grid; entry at the open of the first minute after
the decision; 60-session test blocks from session 300, purge = horizon in sessions + 1. Reported:
  IC      Spearman(prediction, forward return) on all out-of-sample decisions, CI by day-block bootstrap
  timing  mean of sign(pred) x (fwd return - its training-period mean), in bp: skill net of market drift
  raw     mean of sign(pred) x fwd return, in bp (includes riding the drift)
  long    mean fwd return, in bp (always-long benchmark)
  cost    round-trip cost in bp of SPY: shares $0.02/share; options 0.13R x 15-min ATR (ask/bid, 7-DTE ITM)
Usage: python3 -m src.report.horizon_ic
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr
from src.features import FEATURES
from src.tech.port import FEATURES as TECH

TZ = "America/New_York"
HORIZONS = {"15m": 15, "40m": 40, "2h": 120, "close": "close", "1d": 1, "3d": 3, "5d": 5}


def forward_returns(g, bars):
    b = bars.set_index("ts").sort_index()
    rth = b[(b.index.time >= pd.Timestamp("09:30").time()) & (b.index.time < pd.Timestamp("16:00").time())]
    op = rth.open
    cl = rth.close
    day_close = rth.groupby(rth.index.date).close.last()
    days = list(day_close.index)
    pos = {d: i for i, d in enumerate(days)}
    entry_t = pd.DatetimeIndex(g.slot)                        # bar starting at the slot (tz-aware)
    entry = op.reindex(pd.DatetimeIndex(entry_t)).values
    out = {}
    for name, h in HORIZONS.items():
        if isinstance(h, int) and name.endswith("m") or name == "2h":
            t_exit = pd.DatetimeIndex(entry_t) + pd.Timedelta(minutes=h - 1)       # close of minute h
            ex = cl.reindex(t_exit).values
            last = np.array([day_close.get(d, np.nan) for d in g.day])
            late = t_exit.time >= pd.Timestamp("15:59").time()
            ex = np.where(late | np.isnan(ex), last, ex)                         # capped at the close
        elif h == "close":
            ex = np.array([day_close.get(d, np.nan) for d in g.day])
        else:
            ex = np.array([day_close.iloc[pos[d] + h] if pos[d] + h < len(days) else np.nan for d in g.day])
        out[name] = np.log(ex / entry) * 1e4                                       # bp
    return pd.DataFrame(out, index=g.index)


def block_ci(x, days, n=1000, seed=0):
    """Day-block bootstrap of the mean of x."""
    df = pd.DataFrame({"x": x, "d": days}).groupby("d").x.agg(["sum", "count"])
    s, c = df["sum"].values, df["count"].values
    rng = np.random.default_rng(seed)
    m = [s[i].sum() / c[i].sum() for i in (rng.integers(0, len(s), len(s)) for _ in range(n))]
    return np.percentile(m, [2.5, 97.5])


def ic_ci(p, y, days, n=500, seed=0):
    ud = np.unique(days); idx = {d: np.where(days == d)[0] for d in ud}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        ii = np.concatenate([idx[d] for d in rng.choice(ud, len(ud))])
        vals.append(spearmanr(p[ii], y[ii]).correlation)
    return np.percentile(vals, [2.5, 97.5])


def main():
    g = pd.read_parquet("data/processed/s3_grid.parquet")
    g = g[g.day <= pd.Timestamp("2026-11-30").date()].reset_index(drop=True)
    bars = pd.read_parquet("data/raw/bars_1m/SPY.parquet")
    Y = forward_returns(g, bars)
    S = sorted(g.day.unique())
    cost_sh = 0.02 / g.close * 1e4
    cost_op = 0.13 * g.atr / g.close * 1e4
    sets = {"K51": FEATURES + ["sideK"], "K51+TECH": FEATURES + ["sideK"] + TECH}
    rows = []
    for fs, cols in sets.items():
        X = g[cols].astype(float).fillna(0.0).values
        for name, h in HORIZONS.items():
            hd = h if isinstance(h, int) and not name.endswith(("m", "h")) else 0
            y = Y[name].values
            pred = np.full(len(g), np.nan); train_mean = np.full(len(g), np.nan)
            for start in range(300, len(S), 60):
                test_days = set(S[start:start + 60])
                train_days = set(S[:max(0, start - hd - 1)])
                tr = g.day.isin(train_days).values & ~np.isnan(y)
                te = g.day.isin(test_days).values & ~np.isnan(y)
                if tr.sum() < 1000 or te.sum() == 0:
                    continue
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                  min_samples_leaf=200, l2_regularization=1.0, random_state=0)
                m.fit(X[tr], y[tr])
                pred[te] = m.predict(X[te]); train_mean[te] = y[tr].mean()
            ok = ~np.isnan(pred)
            p, yy, dd = pred[ok], y[ok], g.day.values[ok]
            timing = np.sign(p) * (yy - train_mean[ok])
            raw = np.sign(p) * yy
            ic = spearmanr(p, yy).correlation
            lo, hi = ic_ci(p, yy, dd)
            tl, th = block_ci(timing, dd)
            rows.append({"features": fs, "horizon": name, "n_days": len(np.unique(dd)), "IC": ic, "IC_lo": lo, "IC_hi": hi,
                         "timing_bp": timing.mean(), "timing_lo": tl, "timing_hi": th, "raw_bp": raw.mean(),
                         "long_bp": yy.mean(), "share_long_pred": (p > 0).mean(),
                         "cost_shares_bp": cost_sh[ok].mean(), "cost_options_bp": cost_op[ok].mean()})
            print(rows[-1]["features"], name, f"IC {ic:+.3f} [{lo:+.3f},{hi:+.3f}]  timing {timing.mean():+.2f}bp "
                  f"[{tl:+.2f},{th:+.2f}]  raw {raw.mean():+.2f}  long {yy.mean():+.2f}  "
                  f"cost sh {cost_sh[ok].mean():.2f} op {cost_op[ok].mean():.2f}", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("report/figs/horizon_ic.csv", index=False)
    pd.set_option("display.width", 220)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
