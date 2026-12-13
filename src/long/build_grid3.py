"""Study 3 decision grid: K51 port + TECH breadth port on Alpaca 1-minute bars, 2022-06 .. 2026-11.

Same decision rules as build_grid.py plus the 45 TECH features. Every test block ends before 2024-12-04,
on days no earlier part of the project used; as many 60-session blocks as fit after 250 training sessions.
Output: data/processed/s3_grid.parquet, data/processed/s3_folds.json, data/processed/tech_15m.parquet
"""
import json
import pandas as pd
from src.k51 import core, full
from src.long.grid import session_closes, decision_grid, add_contract_costs, walk_forward, print_folds
from src.tech import port as tech

UNTOUCHED_END = pd.Timestamp("2024-12-03").date()
MIN_TRAIN, N_TEST, N_VAL = 250, 60, 20
BARS = "data/raw/bars_1m"


def main():
    m1 = pd.read_parquet(f"{BARS}/SPY.parquet")
    print("porting K51 ...")
    port = full.compute(core.bars_15m(m1))
    print("porting TECH ...")
    tb = {s: pd.read_parquet(f"{BARS}/{s}.parquet") for s in tech.SYMS}
    tb["SPY"], tb["VIX"] = m1, pd.read_parquet(f"{BARS}/VXX.parquet")
    tdf = tech.compute(tb)
    tdf.to_parquet("data/processed/tech_15m.parquet")

    bars = m1.set_index("ts").sort_index()
    closes = session_closes(min(port.index.date))
    g = add_contract_costs(decision_grid(port.join(tdf, how="left"), bars, closes))
    g.to_parquet("data/processed/s3_grid.parquet", index=False)

    S = sorted(g.day.unique())
    U = [d for d in S if d <= UNTOUCHED_END]
    n_folds = (len(U) - MIN_TRAIN - N_VAL - 1) // N_TEST
    folds = walk_forward(U, len(U) - n_folds * N_TEST, n_folds, N_TEST, N_VAL)
    json.dump(folds, open("data/processed/s3_folds.json", "w"), indent=1)

    print(f"grid: {len(g):,} decisions over {len(S)} sessions ({S[0]} .. {S[-1]}); untouched sessions {len(U)}; "
          f"{g.green.mean():.1%} green, {g.start.sum()/len(S):.1f} green starts/day")
    print(f"TECH features non-missing: {g[tech.FEATURES].notna().mean().mean():.1%}")
    print_folds(folds)


if __name__ == "__main__":
    main()
