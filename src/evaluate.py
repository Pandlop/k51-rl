"""Test-day evaluation of R-A (DQN ensemble + validation margin) vs baselines. Run ONCE after freeze."""
import json
import numpy as np
import pandas as pd
from src.baselines import load, daily, block_ci
from src.env import SessionEnv, run_agent
from src.dqn import EnsembleAgent, load_agent

SEEDS = [0, 1, 2, 3, 4]
g_all, bars_by_day, closes = load(window=False)
env = SessionEnv(g_all, bars_by_day, closes)
folds = json.load(open("data/processed/folds.json"))
m_ens = {int(k): v for k, v in json.load(open("models/margins_ens.json")).items()}
base = pd.read_parquet("data/processed/baseline_test_trades.parquet")


ra_daily, ra_logs, seed_daily = [], [], {s: [] for s in SEEDS}
for f in folds:
    te = [pd.Timestamp(x).date() for x in f["test"]]
    members = [load_agent(f["fold"], s) for s in SEEDS]
    d, log = run_agent(env, EnsembleAgent(members, margin=m_ens[f["fold"]]), te)
    log["fold"] = f["fold"]
    ra_daily.append(d); ra_logs.append(log)
    for s, ag in zip(SEEDS, members):
        ag.margin = m_ens[f["fold"]]
        seed_daily[s].append(run_agent(env, ag, te)[0])
    print(f"fold {f['fold']}: R-A {d.mean():+.3f} R/day, {len(log)/len(te):.2f} trades/day")

ra = pd.concat(ra_daily).sort_index()
logs = pd.concat(ra_logs, ignore_index=True)
days = list(ra.index)
series = {"R-A": ra, **{b: daily(base[base.baseline == b], days) for b in ["B1", "B2", "B3"]},
          "B0": pd.Series(0.0, index=days)}
pd.DataFrame(series).to_parquet("data/processed/test_daily.parquet")
logs.to_parquet("data/processed/ra_test_trades.parquet", index=False)

print(f"\nTEST: {len(days)} days (R-A trades 3-day options at ask/bid, as trained)")
for name, s in series.items():
    ci = block_ci(s.values) if s.abs().sum() > 0 else (0, 0)
    print(f"  {name:4} {s.mean():+.3f} R/day  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
diff = ra - series["B1"]
ci = block_ci(diff.values)
print(f"\n  R-A minus B1: {diff.mean():+.3f} R/day  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
print(f"  R-A trades: {len(logs)} ({len(logs)/len(days):.2f}/day)"
      + (f", R/trade {logs.R.mean():+.3f}, win rate {(logs.R > 0).mean():.1%}" if len(logs) else ""))
print(f"  single seeds (same margins): {np.round([pd.concat(v).mean() for v in seed_daily.values()], 3).tolist()}")
