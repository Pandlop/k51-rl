"""Study 3, H2: paired daily comparison of arm 3B (K51 + TECH) against arm 3A (K51 only), plus the
H1a/H1b summary for both arms, on the untouched 2023-09 .. 2024-12 test days.
Usage (after both arms' test runs): python3 -m src.long.s3_compare"""
import pandas as pd
from src.baselines import block_ci

for fill in ("askbid", "mid"):
    a = pd.read_parquet(f"data/processed/long3A_test_daily_{fill}.parquet")
    b = pd.read_parquet(f"data/processed/long3B_test_daily_{fill}.parquet")
    print(f"[{fill}] {len(a)} test days")
    for name, s in [("3A entry", a.entry), ("3B entry", b.entry), ("B1", a.B1),
                    ("3A - B1", a.entry - a.B1), ("3B - B1", b.entry - b.B1), ("H2: 3B - 3A", b.entry - a.entry)]:
        lo, hi = block_ci(s.values)
        print(f"  {name:12s} {s.mean():+.3f} R/day  CI [{lo:+.3f}, {hi:+.3f}]")
