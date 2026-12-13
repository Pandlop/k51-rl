import json
import pandas as pd
from src.baselines import load, run_policy, daily, b1_rule
from src.env import SessionEnv, KEYS

g_win, bars_by_day, closes = load(window=True)
g_all, _, _ = load(window=False)
env = SessionEnv(g_all, bars_by_day, closes)
choices = pd.read_csv("data/processed/baseline_choices.csv")
folds = json.load(open("data/processed/folds.json"))

bad = 0
for f, ch in zip(folds, choices.itertuples()):
    key = ch.B1_target
    for d in [pd.Timestamp(x).date() for x in f["test"]]:
        ref = daily(run_policy(g_win, bars_by_day, closes, [d], b1_rule, key), [d]).iloc[0]
        obs, mask = env.reset(d)
        total, done = 0.0, False
        while not done:
            r = env.rows.iloc[env.i]
            if env.pos is not None:
                a = 7
            elif r.start:
                a = (1 if r.sideK == 1 else 4) + KEYS.index(key)
                if not mask[a]:
                    a = 0
            else:
                a = 0
            obs, rew, done = env.step(a)
            mask = env._mask() if not done else None
            total += rew
        if abs(total - ref) > 1e-9:
            bad += 1
            print(f"MISMATCH {d}: env {total:+.4f} vs run_policy {ref:+.4f}")
print("mismatched days:", bad)