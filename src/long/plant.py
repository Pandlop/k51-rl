"""Planted-signal check: does the pipeline find an edge when one really exists?

Takes the real candidate outcomes and adds a known edge of `delta` R:
    R' = R + delta * side * sign(f)   on decisions where |f| is in its top 30%   (f = zSlope)
Everything downstream (train, tune, test)
runs unchanged with STUDY=plant<delta>.

Usage: python3 -m src.long.plant 0.3
"""
import sys
import numpy as np
import pandas as pd

FEAT, TOP = "zSlope", 0.30


def main(delta):
    g = pd.read_parquet("data/processed/long_grid.parquet")[["slot", FEAT]]
    oc = pd.read_parquet("data/processed/long_outcomes.parquet")
    thr = g[FEAT].abs().quantile(1 - TOP)
    g["sgn"] = np.where(g[FEAT].abs() >= thr, np.sign(g[FEAT]), 0.0)
    d = oc.merge(g[["slot", "sgn"]], on="slot", how="left").fillna({"sgn": 0.0})
    bump = delta * d.side * d.sgn
    for c in ("R_askbid", "R_mid"):
        d[c] = d[c] + bump
    out = f"data/processed/long_outcomes_plant{delta}.parquet"
    d.drop(columns="sgn").to_parquet(out, index=False)

    w = d[(d.sgn != 0) & (d.side == d.sgn)]
    print(f"planted delta={delta} on |{FEAT}| >= {thr:.3f} ({(g.sgn != 0).mean():.0%} of decisions)")
    print(f"  with-signal candidates: R_askbid {w.R_askbid.mean():+.3f}  R_mid {w.R_mid.mean():+.3f} per trade")
    print(f"  all other candidates:   R_askbid {d[~d.index.isin(w.index)].R_askbid.mean():+.3f} per trade")
    print(f"  -> {out}")


if __name__ == "__main__":
    main(float(sys.argv[1]))
