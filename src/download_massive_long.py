"""Two years of SPY 1-minute bars (Massive free tier limit) for the K51 Python port.
Output: data/raw/massive_1m_long.parquet (timestamps America/New_York, all sessions incl. pre-market)."""
import os, time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from massive import RESTClient
from src.download_massive_bars import fetch_month

START, END = "2024-12-01", "2026-12-03"


def main():
    load_dotenv()
    client = RESTClient(api_key=os.getenv("MASSIVE_API_KEY"))
    parts = []
    for start in pd.date_range(START, END, freq="MS"):
        end = min(start + pd.offsets.MonthEnd(0), pd.Timestamp(END))
        for _ in range(3):
            try:
                parts.append(fetch_month(client, "SPY", start, end))
                break
            except Exception as e:
                print(start.strftime("%Y-%m"), "retry:", e)
                time.sleep(30)
        print(start.strftime("%Y-%m"), "bars so far:", sum(len(p) for p in parts))
        time.sleep(13)

    df = pd.concat([p for p in parts if len(p)]).drop_duplicates("ts").sort_values("ts")
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    df.to_parquet("data/raw/massive_1m_long.parquet", index=False)
    print(f"{len(df):,} bars, {df.ts.dt.date.nunique()} dates, {df.ts.min()} .. {df.ts.max()}")


if __name__ == "__main__":
    main()
