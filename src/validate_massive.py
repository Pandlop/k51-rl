import pandas as pd
import pandas_market_calendars as mcal

NY = "America/New_York"
bars = pd.read_parquet("data/raw/massive_1m.parquet")
snap = pd.read_parquet("data/raw/snapshots.parquet")
snap["ts"] = pd.to_datetime(snap["send_ms"], unit="ms", utc=True).dt.tz_convert(NY)

sched = mcal.get_calendar("NYSE").schedule("2026-05-29", "2026-11-27")
sched["mkt_open"] = sched["market_open"].dt.tz_convert(NY)
sched["mkt_close"] = sched["market_close"].dt.tz_convert(NY)

# Part A: missing regular-hours minutes in Massive
problems = []
for day, s in sched.iterrows():
    expected = int((s["mkt_close"] - s["mkt_open"]).total_seconds() // 60)
    got = ((bars["ts"] >= s["mkt_open"]) & (bars["ts"] < s["mkt_close"])).sum()
    if got < expected:
        problems.append((day.date(), expected, got, expected - got))
print(f"Trading days: {len(sched)} | days with missing minutes: {len(problems)}")
for p in problems:
    print("  ", p[0], "expected", p[1], "got", p[2], "missing", p[3])

# Part B: snapshot close vs. the Massive bar that just finished
snap["date"] = snap["ts"].dt.date
hours = sched.set_index(sched.index.date)[["mkt_open", "mkt_close"]]
snap = snap.join(hours, on="date")
rth = snap[(snap["ts"] >= snap["mkt_open"] + pd.Timedelta(minutes=1)) & (snap["ts"] <= snap["mkt_close"])].copy()
rth["bar_ts"] = rth["ts"].dt.floor("min") - pd.Timedelta(minutes=1)

lh = bars[["ts", "low", "high"]].rename(columns={"ts": "bar_ts", "low": "m_low", "high": "m_high"})
m = rth.merge(lh, on="bar_ts", how="inner")
tol = 0.01
m["inside"] = (m["close"] >= m["m_low"] - tol) & (m["close"] <= m["m_high"] + tol)

print(f"\nRTH snapshots: {len(rth)} | matched to a bar: {len(m)}")
print(f"Inside the bar's range: {m['inside'].mean():.1%}")
print("Worst 5 days (share inside):")
print(m.groupby("date")["inside"].mean().sort_values().head(5).round(3).to_string())

# the snapshot may also carry the forming bar: accept the previous or the current minute
cur = rth.assign(bar_ts=rth["ts"].dt.floor("min")).merge(lh, on="bar_ts", how="inner")
assert (m["send_ms"].values == cur["send_ms"].values).all()
in_cur = (cur["close"] >= cur["m_low"] - tol) & (cur["close"] <= cur["m_high"] + tol)
print(f"inside the previous or the current bar: {(m['inside'].values | in_cur.values).mean():.1%}")

for col in ["crt_exec", "semaforo", "entry_txt", "trade_class", "crt_state", "fam_setup", "market_phase"]:
    print(f"\n=== {col} ===")
    print(rth[col].value_counts().head(15).to_string())