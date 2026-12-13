"""Two-year decision grid from the K51 Python port (15-minute bar-close decisions).

Stops at 2026-11-30 (Dec 1-3, 2026 (the last sessions of bar data)). are held out). Walk-forward folds: 5 test blocks of
60 sessions, 20 validation sessions, 1-session embargo.
Output: data/processed/long_grid.parquet, data/processed/long_folds.json
"""
import json
import pandas as pd
from src.k51 import core, full
from src.long.grid import session_closes, decision_grid, add_contract_costs, walk_forward, print_folds


def main():
    m1 = pd.read_parquet("data/raw/massive_1m_long.parquet")
    print("porting K51 ...")
    port = full.compute(core.bars_15m(m1))
    port.to_parquet("data/processed/k51_port_long_15m.parquet")

    bars = m1.set_index("ts").sort_index()
    closes = session_closes(min(port.index.date))
    g = add_contract_costs(decision_grid(port, bars, closes))
    g.to_parquet("data/processed/long_grid.parquet", index=False)

    S = sorted(g.day.unique())
    n_test, n_folds = 60, 5
    folds = walk_forward(S, len(S) - n_folds * n_test, n_folds, n_test, n_val=20)
    json.dump(folds, open("data/processed/long_folds.json", "w"), indent=1)

    print(f"grid: {len(g):,} decisions over {len(S)} sessions ({S[0]} .. {S[-1]}); "
          f"{g.green.mean():.1%} green, {g.start.sum():,} green starts ({g.start.sum()/len(S):.1f}/day)")
    print_folds(folds)


if __name__ == "__main__":
    main()
