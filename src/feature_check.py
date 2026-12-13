import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TZ = "America/New_York"
rng = np.random.default_rng(0)

folds = json.load(open("data/processed/folds.json"))
days = set(pd.to_datetime(folds[0]["train"] + folds[0]["val"]).date)   # fold 1 train + val only
print(f"days used: {len(days)} ({min(days)} .. {max(days)})")

grid = pd.read_parquet("data/processed/grid_5min.parquet")
grid["day"] = grid.slot.dt.date
grid = grid[grid.day.isin(days)]
grid["recv"] = pd.to_datetime(grid.ingested_at.astype("int64"), unit="ms", utc=True).dt.tz_convert(TZ)

# candidate features: numeric/bool, not timestamps, not raw price levels
drop_words = ["ms", "time", "ingest", "send", "slot", "ts", "ttl", "date"]
feats = []
for c in grid.columns:
    s = grid[c]
    if any(w in c.lower() for w in drop_words):
        continue
    if s.dtype == bool:
        grid[c] = s.astype(float)
    elif not pd.api.types.is_numeric_dtype(s):
        continue
    v = grid[c].astype(float)
    if v.nunique() < 2 or v.isna().mean() > 0.2:
        continue
    if v.abs().median() > 100:          # raw SPY price levels (close, high_4h, ma20...) -> skip
        continue
    feats.append(c)
print(f"features tested: {len(feats)}")

def day_shift(y, groups):
    """Pair each day's features with another day's labels (shift by k days, circularly)."""
    days_u = sorted(groups.unique())
    k = rng.integers(1, len(days_u))
    shifted = {d: days_u[(i + k) % len(days_u)] for i, d in enumerate(days_u)}
    out = np.empty(len(y))
    for d in days_u:
        src = y[groups == shifted[d]].values
        n = (groups == d).sum()
        out[(groups == d).values] = np.resize(src, n)   # trim/repeat if day lengths differ
    return out

def auc_table(X, y, n_perm=200, groups=None):
    """AUC per feature + the 95th percentile of the best |AUC-0.5| under shuffled labels."""
    res = {}
    for c in feats:
        m = X[c].notna()
        if y[m].nunique() == 2:
            res[c] = roc_auc_score(y[m], X.loc[m, c])
    res = pd.Series(res)
    best_noise = []
    Xf = X[res.index].astype(float)
    for _ in range(n_perm):
        yp = rng.permutation(y.values) if groups is None else day_shift(y, groups)
        a = [roc_auc_score(yp[Xf[c].notna()], Xf[c].dropna()) for c in res.index]
        best_noise.append(np.max(np.abs(np.array(a) - 0.5)))
    thr = np.percentile(best_noise, 95)
    out = pd.DataFrame({"auc": res, "edge": (res - 0.5).abs()}).sort_values("edge", ascending=False)
    return out, thr


# (A) B1 trade outcomes
t = pd.read_parquet("data/processed/b1_t1_trades.parquet")
t = t.loc[t.day.isin(days), ["slot", "opt_R"]].merge(grid[["slot"] + feats], on="slot", how="left")
yA = (t.opt_R > 0).astype(int)
tabA, thrA = auc_table(t, yA, n_perm=200)
print(f"\n(A) B1 trades: n={len(t)}, winners {yA.mean():.1%}. Luck line: |AUC-0.5| > {thrA:.3f}")
print(tabA.head(15).round(3).to_string())

# (B) direction of the next 40 minutes at every decision point
bars = pd.read_parquet("data/raw/massive_1m.parquet").set_index("ts").sort_index()
g = grid[(grid.slot.dt.time >= pd.Timestamp("09:35").time()) &
         (grid.slot.dt.time <= pd.Timestamp("15:30").time())].copy()
idx = bars.index
i_in = idx.searchsorted(g.recv, side="right")
i_out = idx.searchsorted(g.recv + pd.Timedelta(minutes=41), side="right")
ok = (i_out < len(idx))
g = g[ok]; i_in, i_out = i_in[ok], i_out[ok]
same_day = idx[i_out].date == idx[i_in].date
g = g[same_day]; i_in, i_out = i_in[same_day], i_out[same_day]
yB = pd.Series((bars.open.values[i_out] > bars.open.values[i_in]).astype(int), index=g.index)
tabB, thrB = auc_table(g, yB, n_perm=100, groups=g.day)
print(f"\n(B) direction, next 40 min: n={len(g)}, up {yB.mean():.1%}. Luck line: |AUC-0.5| > {thrB:.3f}")
print(tabB.head(15).round(3).to_string())

tabA.to_csv("data/processed/feature_check_trades.csv")
tabB.to_csv("data/processed/feature_check_direction.csv")