# K51 semaforo calls on the 5-minute decision grid
import pandas as pd
import pandas_market_calendars as mcal

NY = "America/New_York"
snap = pd.read_parquet("data/raw/snapshots.parquet")
snap["ts"] = pd.to_datetime(snap["send_ms"], unit="ms", utc=True).dt.tz_convert(NY)

# regular hours only (calendar-aware, includes early closes)
sched = mcal.get_calendar("NYSE").schedule("2026-05-29", "2026-11-27")
hours = pd.DataFrame({"mkt_open": sched["market_open"].dt.tz_convert(NY),
                      "mkt_close": sched["market_close"].dt.tz_convert(NY)})
hours.index = hours.index.date
snap["date"] = snap["ts"].dt.date
snap = snap.join(hours, on="date")
rth = snap[(snap["ts"] >= snap["mkt_open"]) & (snap["ts"] < snap["mkt_close"])].copy()

# 5-minute grid: the first snapshot sent in each slot is the freshest information at that decision
rth["slot"] = rth["ts"].dt.floor("5min")
rth = rth.sort_values("ts")
grid = rth.groupby("slot", as_index=False).first()
grid["delay_s"] = (grid["ts"] - grid["slot"]).dt.total_seconds()
late = grid["delay_s"] > 60                      # first snapshot not in the slot's first minute
print(f"Slots with a snapshot: {len(grid)} | first snapshot >60 s late (missing minute): {late.sum()}")
grid = grid[~late].copy()

# parse semaforo into colour and side
s = grid["semaforo"].fillna("").str.strip()
grid["color"] = s.str[:1].map({"🟢": "green", "🟡": "yellow", "🔴": "red"}).fillna("none")
grid["side"] = s.str.contains("LONG").map({True: "LONG", False: None})
grid.loc[s.str.contains("SHORT"), "side"] = "SHORT"

# counts
per_day = grid.groupby("date").size()
print(f"\nDecision points: {len(grid)} over {per_day.size} days")
print(f"Per day: median {per_day.median():.0f} | min {per_day.min()} | max {per_day.max()}")

print("\nColour x side:")
print(pd.crosstab(grid["color"], grid["side"].fillna("—"), margins=True).to_string())

# blank semaforo = snapshot in the first 2% of a 15-min bar (K51 only fills it after that)
blank = grid["color"] == "none"
print(f"\nBlank semaforo: {blank.sum()} ({blank.mean():.1%}) | "
      f"of which at a 15-min bar start: {(blank & (grid['slot'].dt.minute % 15 == 0)).sum()}")

# runs: consecutive slots with the same green call
grid["call"] = grid["color"] + "_" + grid["side"].fillna("")
new_run = (grid["call"] != grid.groupby("date")["call"].shift()) | \
          (grid["slot"] - grid.groupby("date")["slot"].shift() != pd.Timedelta("5min"))
grid["run_id"] = new_run.cumsum()
runs = grid.groupby("run_id").agg(call=("call", "first"), length=("call", "size"))
green = runs[runs["call"].str.startswith("green")]
print(f"\nGreen runs: {len(green)} ({(green['call'] == 'green_LONG').sum()} long, "
      f"{(green['call'] == 'green_SHORT').sum()} short)")
print(f"Run length in 5-min slots: median {green['length'].median():.0f} | "
      f"p90 {green['length'].quantile(0.9):.0f} | max {green['length'].max()}")
print(f"Green runs per day (average): {len(green) / per_day.size:.1f}")

grid.to_parquet("data/processed/grid_5min.parquet", index=False)
print("\nSaved data/processed/grid_5min.parquet")

# Which 15-min bar do snapshots at a bar boundary belong to?
b = grid[grid["slot"].dt.minute % 15 == 0]
bar_open = pd.to_datetime(b["time_ms"], unit="ms", utc=True).dt.tz_convert(NY)
print("\nAt 15-min boundaries:")
print("  snapshot's bar == new bar:     ", (bar_open == b["slot"]).mean().round(3))
print("  snapshot's bar == previous bar:", (bar_open == b["slot"] - pd.Timedelta("15min")).mean().round(3))
print("  bar_progress_pct:", b["bar_progress_pct"].describe()[["min", "50%", "max"]].round(1).to_dict())

# Delay from TradingView send to AWS receipt
d = (grid["ingested_at"] - grid["send_ms"]) / 1000
print("\nAWS receipt delay (s):", d.describe(percentiles=[.5, .9, .99])[["50%", "90%", "99%", "max"]].round(2).to_dict())