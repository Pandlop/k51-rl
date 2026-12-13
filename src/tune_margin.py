import json, csv, time
import numpy as np
import pandas as pd
from src.baselines import load
from src.env import SessionEnv, run_agent
from src.dqn import load_agent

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
        res = []
        for m in MARGINS:
            vals, tpd = [], []
            for s in SEEDS:
                d, log = run_agent(env, load_agent(f["fold"], s, m), va)
                vals.append(d.mean()); tpd.append(len(log) / len(va))
                led.writerow([time.strftime("%Y-%m-%d %H:%M"), f["fold"], s, "margin", m, "", "", "", "", "",
                              round(d.mean(), 4)])
            res.append({"margin": m, "val_mean": np.mean(vals), "val_min": np.min(vals),
                        "val_max": np.max(vals), "trades_per_day": np.mean(tpd)})
        r = pd.DataFrame(res)
        best = r.loc[r.val_mean.idxmax()]
        chosen[f["fold"]] = float(best.margin)
        print(f"\nfold {f['fold']}  (chosen margin {best.margin})")
        print(r.round(3).to_string(index=False))

json.dump(chosen, open("models/margins.json", "w"), indent=1)
print("\nchosen margins:", chosen)