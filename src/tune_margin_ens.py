import json, csv, time
import numpy as np
import pandas as pd
from src.baselines import load
from src.env import SessionEnv, run_agent
from src.dqn import EnsembleAgent, load_agent

MARGINS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
SEEDS = [0, 1, 2, 3, 4]

g_all, bars_by_day, closes = load(window=False)
env = SessionEnv(g_all, bars_by_day, closes)
folds = json.load(open("data/processed/folds.json"))


chosen = {}
with open("ledger.csv", "a", newline="") as fh:
    led = csv.writer(fh)
    for f in folds:
        va = [pd.Timestamp(x).date() for x in f["val"]]
        members = [load_agent(f["fold"], s) for s in SEEDS]
        res = []
        for m in MARGINS:
            ens = EnsembleAgent(members, margin=m)
            d, log = run_agent(env, ens, va)
            led.writerow([time.strftime("%Y-%m-%d %H:%M"), f["fold"], "ens5", "ens_margin", m,
                          "", "", "", "", "", round(d.mean(), 4)])
            res.append({"margin": m, "val_R_day": d.mean(), "trades_per_day": len(log) / len(va),
                        "R_per_trade": log.R.mean() if len(log) else np.nan,
                        "days_positive": int((d > 0).sum())})
        r = pd.DataFrame(res)
        best = r.loc[r.val_R_day.idxmax()]
        chosen[f["fold"]] = float(best.margin)
        print(f"\nfold {f['fold']}  (chosen margin {best.margin})")
        print(r.round(3).to_string(index=False))

json.dump(chosen, open("models/margins_ens.json", "w"), indent=1)
print("\nchosen margins (ensemble):", chosen)