import json
import numpy as np
import pandas as pd
from src.baselines import load, run_policy, daily, b1_rule
from src.env import SessionEnv, run_agent
from src.dqn import load_agent

g_all, bars_by_day, closes = load(window=False)
g_win, _, _ = load(window=True)
env = SessionEnv(g_all, bars_by_day, closes)
folds = json.load(open("data/processed/folds.json"))
choices = pd.read_csv("data/processed/baseline_choices.csv")


for f, ch in zip(folds, choices.itertuples()):
    va = [pd.Timestamp(x).date() for x in f["val"]]
    ag = load_agent(f["fold"], 0)
    d, log = run_agent(env, ag, va)
    b1 = run_policy(g_win, bars_by_day, closes, va, b1_rule, ch.B1_target)

    # how far above "skip" the best entry looks, at every flat decision
    gaps = []
    for day in va:
        obs, mask = env.reset(day)
        rows = env.rows
        for i in range(len(rows)):
            env.i, env.pos, env.busy_until = i, None, None
            if not env._entry_allowed(rows.iloc[i]):
                continue
            q = ag.q(env._obs())[0]
            m = env._mask()
            gaps.append(np.max(q[1:7][m[1:7]]) - q[0])
    gaps = np.array(gaps)

    print(f"\nfold {f['fold']}  R-A: {d.mean():+.2f} R/day, {len(log)/len(va):.1f} trades/day, "
          f"{log.R.mean() if len(log) else 0:+.3f} R/trade | "
          f"B1: {daily(b1, va).mean():+.2f} R/day, {len(b1)/len(va):.1f} trades/day")
    if len(log):
        print("  R-A exits:", log.reason.value_counts(normalize=True).round(2).to_dict(),
              "| side mix:", log.side.value_counts().to_dict(),
              "| targets:", log.target.value_counts().to_dict())
    print(f"  best entry Q minus skip Q at flat decisions: median {np.median(gaps):+.3f}, "
          f"share > 0: {(gaps > 0).mean():.0%}")