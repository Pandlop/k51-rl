"""1-minute bars from Massive for any tickers and date range (all sessions, America/New_York).

  python3 -m src.download_massive_bars --tickers NVDA AAPL MSFT AMZN GOOG META AMD AVGO VXX \
        --start 2024-12-01 --end 2026-12-03
  python3 -m src.download_massive_bars --tickers SPY --start 2023-06-01 --end 2023-06-30 --check

Output: data/raw/bars_1m/<TICKER>.parquet (merged with what is already there; months already
complete are skipped, so the script can be re-run after an interruption).
--check: fetch the first month only and print what came back (to test how far back the plan goes).
"""
import argparse, os, time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from massive import RESTClient

OUT = Path("data/raw/bars_1m")


def fetch_month(client, ticker, start, end):
    rows = []
    for a in client.list_aggs(ticker=ticker, multiplier=1, timespan="minute", from_=start.date(),
                              to=end.date(), adjusted=True, sort="asc", limit=50000):
        rows.append({"ts": a.timestamp, "open": a.open, "high": a.high, "low": a.low,
                     "close": a.close, "volume": a.volume, "vwap": a.vwap, "trades": a.transactions})
    df = pd.DataFrame(rows)
    if len(df):
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert("America/New_York")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pause", type=float, default=13.0, help="seconds between calls (free tier: 5/min)")
    a = ap.parse_args()
    load_dotenv()
    client = RESTClient(api_key=os.getenv("MASSIVE_API_KEY"))
    OUT.mkdir(parents=True, exist_ok=True)

    for t in a.tickers:
        path = OUT / f"{t}.parquet"
        have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        done = set(have.ts.dt.strftime("%Y-%m")) if len(have) else set()
        parts = [have] if len(have) else []
        months = pd.date_range(a.start, a.end, freq="MS")
        if a.check:
            months = months[:1]
        for start in months:
            key = start.strftime("%Y-%m")
            last = start + pd.offsets.MonthEnd(0) < pd.Timestamp(a.end)
            if key in done and last and not a.check:
                continue
            end = min(start + pd.offsets.MonthEnd(0), pd.Timestamp(a.end))
            df = pd.DataFrame()
            for _ in range(3):
                try:
                    df = fetch_month(client, t, start, end)
                    break
                except Exception as e:
                    print(t, key, "retry:", e)
                    time.sleep(30)
            if a.check:
                print(f"{t} {key}: {len(df):,} bars" + (f", {df.ts.min()} .. {df.ts.max()}" if len(df) else " (nothing: outside plan history?)"))
                break
            parts.append(df)
            print(f"{t} {key}: {len(df):,} bars")
            time.sleep(a.pause)
        if a.check:
            continue
        out = pd.concat([p for p in parts if len(p)]).drop_duplicates("ts").sort_values("ts")
        out.to_parquet(path, index=False)
        print(f"== {t}: {len(out):,} bars, {out.ts.dt.date.nunique()} dates, {out.ts.min()} .. {out.ts.max()}")


if __name__ == "__main__":
    main()
