"""Walk-forward model of SPY's 40-minute range (ATR units) at every decision point; no direction.

Fit per fold on that fold's training days only; training-day predictions are out-of-fold (5 day blocks).
Output: data/processed/move_pred.parquet, one row per (fold, slot).
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from src.baselines import load

HORIZON = 40
SNAP = ["atr_bps", "adx", "di_diff", "z_val1", "zSlope", "cvd_slope_k", "inst_delta_pct",
        "rev_gplus", "rev_gminus", "campo_pos", "kif", "vw_bps", "bar_progress_pct",
        "trend_slope_bps", "kal_accel"]


def bar_features(g, bars_by_day):
    """Point-in-time features from 1-minute bars that closed before the decision, plus the label."""
    out = []
    for day, rows in g.groupby("day"):
        b = bars_by_day[day]
        t, H, L, C = b.index, b.high.to_numpy(), b.low.to_numpy(), b.close.to_numpy()
        lr = np.diff(np.log(C), prepend=np.log(C[0]))
        for r in rows.itertuples():
            k = t.searchsorted(r.recv - pd.Timedelta(minutes=1), side="right")   # bars closed by recv
            e = t.searchsorted(r.recv, side="right")                              # entry bar
            atr = r.atr
            f = {"slot": r.slot}
            for w in (15, 30, 60):
                s = max(0, k - w)
                f[f"range{w}"] = (H[s:k].max() - L[s:k].min()) / atr if k > s else np.nan
            f["rv15"] = np.sqrt(np.sum(lr[max(0, k - 15):k] ** 2)) * 1e4 if k > 1 else np.nan
            f["ret30"] = (C[k - 1] - C[max(0, k - 31)]) / atr if k > 1 else np.nan
            m = (r.slot - r.slot.normalize() - pd.Timedelta(hours=9, minutes=30)).total_seconds() / 60
            f["tod"], f["tod_sin"], f["tod_cos"] = m, np.sin(2 * np.pi * m / 390), np.cos(2 * np.pi * m / 390)
            end = t.searchsorted(t[e] + pd.Timedelta(minutes=HORIZON), side="left") if e < len(t) else e
            f["y_move"] = (H[e:end].max() - L[e:end].min()) / atr if end > e else np.nan
            out.append(f)
    return pd.DataFrame(out)


def fit(X, y):
    m = HistGradientBoostingRegressor(max_depth=4, max_iter=300, learning_rate=0.05,
                                      l2_regularization=1.0, random_state=0)
    return m.fit(X, y)


def main():
    g, bars_by_day, closes = load(window=True)
    bf = bar_features(g, bars_by_day)
    d = g[["slot", "day"] + SNAP].merge(bf, on="slot")
    feats = SNAP + ["range15", "range30", "range60", "rv15", "ret30", "tod", "tod_sin", "tod_cos"]
    folds = json.load(open("data/processed/folds.json"))
    preds = []
    for f in folds:
        tr = set(pd.to_datetime(f["train"]).date)
        ev = set(pd.to_datetime(f["val"] + f["test"]).date)
        dtr = d[d.day.isin(tr) & d.y_move.notna()].copy()
        # out-of-fold predictions on training days: 5 contiguous day blocks
        tdays = sorted(tr)
        blocks = np.array_split(np.array(tdays), 5)
        dtr["pred_move"] = np.nan
        for blk in blocks:
            inb = dtr.day.isin(set(blk))
            m = fit(dtr.loc[~inb, feats], dtr.loc[~inb, "y_move"])
            dtr.loc[inb, "pred_move"] = m.predict(dtr.loc[inb, feats])
        m = fit(dtr[feats], dtr.y_move)
        dev = d[d.day.isin(ev)].copy()
        dev["pred_move"] = m.predict(dev[feats])
        va = set(pd.to_datetime(f["val"]).date)
        dva = dev[dev.day.isin(va) & dev.y_move.notna()]
        rho_oof = spearmanr(dtr.pred_move, dtr.y_move).correlation
        rho_va = spearmanr(dva.pred_move, dva.y_move).correlation
        print(f"fold {f['fold']}: Spearman train-OOF {rho_oof:.3f}   validation {rho_va:.3f}   "
              f"median actual move {dtr.y_move.median():.2f} ATR")
        part = pd.concat([dtr, dev])[["slot", "pred_move", "y_move"]]
        part["fold"] = f["fold"]
        preds.append(part)
    pd.concat(preds).to_parquet("data/processed/move_pred.parquet", index=False)
    print("saved data/processed/move_pred.parquet")


if __name__ == "__main__":
    main()
