"""Cost decomposition of the same SPY trades under different option vehicles.

Uses only days before the first test day (fold 1 train + validation, Jun 1 - Jul 28),
so the vehicle is chosen without looking at any test day. The criterion is friction
(cost per trade in R), not P&L.

Vehicles = expiry set x contract rule x fill:
  expiry: option_quotes (>=3 days), option_quotes_dte7, option_quotes_dte14 (if downloaded)
  rule:   first ITM with mid >= $5 (default)  |  |delta| closest to 0.80 (deep ITM)
  fill:   ask/bid (worst case)  |  mid (best case, e.g. working limit orders)
"""
import json
import os
import pandas as pd
from src.engine import simulate_trade
from src.options_leg import DayQuotes, option_trade, RISK, COMMISSION
from src.baselines import load, b1_rule

SOURCES = ["option_quotes", "option_quotes_dte7", "option_quotes_dte14"]
RULES = [("first_itm", 0.80), ("delta", 0.80)]
FILLS = ["askbid", "mid"]

g, bars_by_day, closes = load(window=True)
folds = json.load(open("data/processed/folds.json"))
first_test = min(pd.Timestamp(x).date() for f in folds for x in f["test"])
days = sorted(d for d in g.day.unique() if d < first_test)
print(f"choice days: {len(days)} ({days[0]} .. {days[-1]}), first test day {first_test}")

# 1. the SPY trades (vehicle-independent): B1 with target T1, one position at a time
trades = []
for day in days:
    busy = None
    for r in g[g.day == day].itertuples():
        if busy is not None and r.recv < busy:
            continue
        side = b1_rule(r)
        if not side:
            continue
        tr = simulate_trade(bars_by_day[day], r.recv, side, r.atr, r.atr, closes[day])
        if tr is None:
            continue
        busy = tr["exit_instant"]
        trades.append((day, side, r.atr, tr))
print(f"SPY trades: {len(trades)}")

# 2. price every trade under every vehicle
rows = []
for src in SOURCES:
    if not os.path.isdir(f"data/raw/{src}"):
        print(f"  (skipping {src}: not downloaded)")
        continue
    cache = {}
    for mode, td in RULES:
        for fill in FILLS:
            for day, side, atr, tr in trades:
                if day not in cache:
                    path = f"data/raw/{src}/{day}.parquet"
                    cache[day] = DayQuotes.load(day, src) if os.path.exists(path) else None
                dq = cache[day]
                if dq is None:
                    continue
                o = option_trade(tr, dq, side, atr, mode=mode, fill=fill, target_delta=td)
                if not o["tradeable"]:
                    rows.append({"src": src, "rule": mode, "fill": fill, "tradeable": False})
                    continue
                gross = tr["pnl_per_share"] / atr            # ideal R: 1 ATR of SPY = 1R
                spread = 0.0 if fill == "mid" else o["n"] * 100 * (o["spread_in"] + o["spread_out"]) / 2 / RISK
                comm = 2 * COMMISSION * o["n"] / RISK
                rows.append({"src": src, "rule": mode, "fill": fill, "tradeable": True,
                             "n": o["n"], "delta": o["delta"], "premium": o["mid_in"],
                             "gross_R": gross, "net_R": o["R"], "friction_R": gross - o["R"],
                             "spread_R": spread, "comm_R": comm,
                             "lag_R": gross - o["R"] - spread - comm,
                             "ask_size_short": o["ask_size_short"]})

df = pd.DataFrame(rows)
df.to_parquet("data/processed/vehicle_sweep.parquet", index=False)
ok = df[df.tradeable == True]
summ = ok.groupby(["src", "rule", "fill"]).agg(
    trades=("net_R", "size"), contracts=("n", "mean"), delta=("delta", "mean"), premium=("premium", "mean"),
    friction_R=("friction_R", "mean"), spread_R=("spread_R", "mean"), comm_R=("comm_R", "mean"),
    lag_R=("lag_R", "mean"), net_R=("net_R", "mean"), size_short=("ask_size_short", "mean"))
untr = df.groupby(["src", "rule", "fill"]).tradeable.apply(lambda s: (~s.astype(bool)).mean()).rename("untradeable")
summ = summ.join(untr).sort_values("friction_R")
pd.set_option("display.width", 200)
print("\nFRICTION PER TRADE (R), lower is better. Chosen by friction, not by net_R.")
print(summ.round(3).to_string())
print("\nfriction_R = gross (1 ATR = 1R) - net option R = spread + commission + lag (decay, IV, delta mismatch)")
