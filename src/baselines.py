import json
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from src.engine import simulate_trade
from src.options_leg import DayQuotes, option_trade, shares_trade
from src.levels import add_level_inputs, targets

TZ = "America/New_York"
SIDE_MAP = {"LONG": 1, "SHORT": -1}
rng = np.random.default_rng(0)


def load(window=True):
    snaps = pd.read_parquet("data/raw/snapshots.parquet")
    snaps["recv"] = pd.to_datetime(snaps.ingested_at.astype("int64"), unit="ms", utc=True).dt.tz_convert(TZ)
    grid = pd.read_parquet("data/processed/grid_5min.parquet")
    grid["recv"] = pd.to_datetime(grid.ingested_at.astype("int64"), unit="ms", utc=True).dt.tz_convert(TZ)
    grid["day"] = grid.slot.dt.date
    bars = pd.read_parquet("data/raw/massive_1m.parquet").set_index("ts").sort_index()

    cal = mcal.get_calendar("NYSE").schedule(start_date=str(grid.day.min()), end_date=str(grid.day.max()))
    closes = {d.date(): c.tz_convert(TZ) for d, c in cal.market_close.items()}

    g = add_level_inputs(grid, snaps, bars).sort_values("slot")
    g["di_diff"] = g.plus_di - g.minus_di
    g["atr_bps"] = g.atr / g.close * 1e4
    g["sideK"] = g.side.map(SIDE_MAP)
    g["green"] = g.color == "green"
    g["start"] = g.green & ~g.groupby("day").green.shift(1, fill_value=False)

    g = g[g.slot.dt.time >= pd.Timestamp("09:35").time()].copy()
    if window:
        g = g[g.slot <= g.day.map(closes) - pd.Timedelta(minutes=30)].copy()

    for side, s in [(1, "L"), (-1, "S")]:
        t = g.apply(lambda r: targets(r, side), axis=1, result_type="expand")
        g[f"T2{s}"], g[f"T3{s}"] = t["T2"], t["T3"]

    bars_by_day = {d: b for d, b in bars.groupby(bars.index.date)}
    cols = {k: [] for k in ["spr_L", "prem_L", "spr_S", "prem_S"]}
    for r in g.itertuples():
        q = quotes(r.day)
        t = r.recv.ceil("min")
        for side, s in [(1, "L"), (-1, "S")]:
            c = q.select(t, r.close, side)
            cols[f"spr_{s}"].append(np.nan if c is None else (c.ask - c.bid) / c.mid)
            cols[f"prem_{s}"].append(np.nan if c is None else c.mid / r.atr)
    for k, v in cols.items():
        g[k] = v
    return g, bars_by_day, closes


_Q = {}


def quotes(day):
    if day not in _Q:
        _Q[day] = DayQuotes.load(day)
    return _Q[day]


def target_dist(r, side, key):
    if key == "T1":
        return r.atr
    v = getattr(r, f"{key}{'L' if side == 1 else 'S'}")
    return None if pd.isna(v) else v


def run_policy(g, bars_by_day, closes, days, entry_rule, target_key="T1", hold=False):
    """entry_rule(row) -> +1, -1 or 0. One position at a time. Returns trades."""
    out = []
    for day in days:
        rows = g[g.day == day]
        if rows.empty:
            continue
        busy = None
        for r in rows.itertuples():
            if busy is not None and r.recv < busy:
                continue
            side = entry_rule(r)
            if not side:
                continue
            if hold:
                dist, stop, mins = 1e6, 1e6, 600
            else:
                dist, stop, mins = target_dist(r, side, target_key), r.atr, 40
                if dist is None:
                    continue
            tr = simulate_trade(bars_by_day[day], r.recv, side, dist, stop, closes[day], max_minutes=mins)
            if tr is None:
                continue
            busy = tr["exit_instant"]
            opt = option_trade(tr, quotes(day), side, r.atr)
            sh = shares_trade(tr, r.atr)
            out.append({"day": day, "slot": r.slot, "side": side, "target": target_key,
                        "reason": tr["reason"], "opt_R": opt.get("R", np.nan),
                        "opt_pnl": opt.get("pnl", np.nan), "tradeable": opt["tradeable"],
                        "sh_R": sh["R"]})
    return pd.DataFrame(out)


def daily(trades, days, col="opt_R"):
    """Daily net R on every day, including days with no trades (= 0)."""
    if trades.empty:
        return pd.Series(0.0, index=days)
    return trades.groupby("day")[col].sum().reindex(days, fill_value=0.0).fillna(0.0)


def block_ci(x, block=5, n=5000):
    x = np.asarray(x, dtype=float)
    k = int(np.ceil(len(x) / block))
    means = []
    for _ in range(n):
        starts = rng.integers(0, len(x) - block + 1, size=k)
        means.append(np.concatenate([x[s:s + block] for s in starts])[:len(x)].mean())
    return np.percentile(means, [2.5, 97.5])


def b1_rule(r):
    return r.sideK if r.start else 0


def b2_rule(thr):
    return lambda r: r.sideK if r.atr >= thr else 0


def b3_rule(r):
    return 1 if r.slot.time() == pd.Timestamp("09:35").time() else 0


def main():
    g, bars_by_day, closes = load()
    folds = json.load(open("data/processed/folds.json"))
    D = lambda xs: [pd.Timestamp(x).date() for x in xs]

    test_trades, test_daily, chosen = [], {k: [] for k in ["B0", "B1", "B2", "B3"]}, []
    for f in folds:
        tr_days, va_days, te_days = D(f["train"]), D(f["val"]), D(f["test"])

        # B1: choose the target on validation
        val = {k: daily(run_policy(g, bars_by_day, closes, va_days, b1_rule, k), va_days).mean()
               for k in ["T1", "T2", "T3"]}
        k1 = max(val, key=val.get)

        # B2: choose ATR threshold (training percentiles) and target on validation
        atr_tr = g[g.day.isin(tr_days)].atr
        grid2 = {(q, k): daily(run_policy(g, bars_by_day, closes, va_days,
                                          b2_rule(atr_tr.quantile(q)), k), va_days).mean()
                 for q in [0.5, 0.7, 0.9] for k in ["T1", "T2", "T3"]}
        q2, k2 = max(grid2, key=grid2.get)
        thr2 = atr_tr.quantile(q2)

        chosen.append({"fold": f["fold"], "B1_target": k1, "B2_q": q2, "B2_thr": round(thr2, 3), "B2_target": k2})
        print(f"fold {f['fold']}: B1 target {k1} (val {val[k1]:+.2f}R/day) | "
              f"B2 ATR>={thr2:.2f} (q{q2}) target {k2} (val {grid2[(q2, k2)]:+.2f}R/day)")

        # run on test days
        for name, rule, key, hold in [("B1", b1_rule, k1, False), ("B2", b2_rule(thr2), k2, False),
                                      ("B3", b3_rule, "T1", True)]:
            t = run_policy(g, bars_by_day, closes, te_days, rule, key, hold)
            t["baseline"], t["fold"] = name, f["fold"]
            test_trades.append(t)
            test_daily[name].append(daily(t, te_days))
        test_daily["B0"].append(pd.Series(0.0, index=te_days))

    trades = pd.concat(test_trades, ignore_index=True)
    trades.to_parquet("data/processed/baseline_test_trades.parquet", index=False)
    pd.DataFrame(chosen).to_csv("data/processed/baseline_choices.csv", index=False)

    print(f"\nTEST DAYS (all folds concatenated): {sum(len(s) for s in test_daily['B0'])}")
    print(f"{'':4} {'mean R/day':>11} {'95% CI (block 5)':>20} {'trades/day':>11} {'share R/day':>12}")
    for name in ["B0", "B1", "B2", "B3"]:
        d = pd.concat(test_daily[name])
        ci = block_ci(d.values) if d.abs().sum() > 0 else (0.0, 0.0)
        t = trades[trades.baseline == name]
        sh = daily(t, list(d.index), "sh_R").mean() if len(t) else 0.0
        print(f"{name:4} {d.mean():>+11.3f}   [{ci[0]:+.3f}, {ci[1]:+.3f}] {len(t) / len(d):>11.2f} {sh:>+12.3f}")


if __name__ == "__main__":
    main()