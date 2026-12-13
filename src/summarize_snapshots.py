# quick overview of the exported K51 snapshots
import pandas as pd

PATH = "data/raw/snapshots.parquet"

df = pd.read_parquet(PATH)
ts = pd.to_datetime(df["send_ms"], unit="ms", utc=True).dt.tz_convert("America/New_York")

print("Rows, columns:", df.shape)
print("First snapshot:", ts.min())
print("Last snapshot: ", ts.max())
print("Distinct dates:", ts.dt.date.nunique())

# Snapshots per date: shows partial days and gaps
per_day = ts.dt.date.value_counts().sort_index()
print("\nSnapshots per date (first 10 and last 5):")
print(per_day.head(10).to_string())
print("...")
print(per_day.tail(5).to_string())
print("Median per day:", int(per_day.median()), "| min:", int(per_day.min()), "| max:", int(per_day.max()))

# Duplicate sends (same timestamp twice)
print("\nDuplicate send_ms:", int(df["send_ms"].duplicated().sum()))

# Column names, with type and % missing
print("\nColumns (name | type | % missing):")
info = pd.DataFrame({
    "type": df.dtypes.astype(str),
    "missing_%": (df.isna().mean() * 100).round(1),
})
print(info.to_string())