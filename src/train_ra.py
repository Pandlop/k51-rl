import json, csv, os, time
import numpy as np
import pandas as pd
import torch
from src.baselines import load
from src.env import SessionEnv, run_agent
from src.dqn import train

CFG = {"steps": 60_000, "batch": 512, "lr": 1e-3, "tau": 0.005, "hidden": 64, "eval_every": 5000}
SEEDS = [0, 1, 2, 3, 4]

z = np.load("data/processed/transitions.npz", allow_pickle=True)
S, S2, M2, A, R, D = z["S"], z["S2"], z["M2"], z["a"], z["r"], z["done"]
tday = pd.to_datetime(z["day"]).date

g_all, bars_by_day, closes = load(window=False)
env = SessionEnv(g_all, bars_by_day, closes)
folds = json.load(open("data/processed/folds.json"))
os.makedirs("models", exist_ok=True)
new_ledger = not os.path.exists("ledger.csv")

with open("ledger.csv", "a", newline="") as fh:
    led = csv.writer(fh)
    if new_ledger:
        led.writerow(["time", "fold", "seed", *CFG.keys(), "best_step", "best_val_R_per_day"])
    for f in folds:
        tr_days = set(pd.to_datetime(f["train"]).date)
        va_days = [pd.Timestamp(x).date() for x in f["val"]]
        m = np.isin(tday, list(tr_days))
        print(f"\n=== fold {f['fold']}: {m.sum():,} training transitions, {len(va_days)} validation days")

        def val_score(agent):
            daily, _ = run_agent(env, agent, va_days)
            return daily.mean()

        for seed in SEEDS:
            t0 = time.time()
            agent, hist = train(S[m], A[m], R[m], S2[m], M2[m], D[m], steps=CFG["steps"],
                                batch=CFG["batch"], lr=CFG["lr"], tau=CFG["tau"], hidden=CFG["hidden"], seed=seed,
                                eval_fn=val_score, eval_every=CFG["eval_every"], verbose=False)
            h = pd.DataFrame(hist)
            best = h.loc[h.val.idxmax()]
            torch.save({"state": agent.net.state_dict(), "mu": agent.mu, "sd": agent.sd,
                        "n_obs": S.shape[1], "cfg": CFG, "fold": f["fold"], "seed": seed},
                       f"models/ra_fold{f['fold']}_seed{seed}.pt")
            h.to_csv(f"models/ra_fold{f['fold']}_seed{seed}_hist.csv", index=False)
            led.writerow([time.strftime("%Y-%m-%d %H:%M"), f["fold"], seed, *CFG.values(),
                          int(best.step), round(best.val, 4)])
            fh.flush()
            print(f"  seed {seed}: best val {best.val:+.3f} R/day at step {int(best.step)}   "
                  f"({time.time() - t0:.0f}s)")