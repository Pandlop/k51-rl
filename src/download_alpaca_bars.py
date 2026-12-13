"""1-minute bars from Alpaca (free plan: full SIP history since 2016), all sessions, split-adjusted.

  python3 -m src.download_alpaca_bars --check
  python3 -m src.download_alpaca_bars --tickers SPY NVDA AAPL MSFT AMZN GOOG META AMD AVGO VXX \
        --start 2022-06-01 --end 2026-12-03

Needs ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (pip install alpaca-py).
Output: data/raw/bars_1m/<TICKER>.parquet with columns ts (America/New_York), open, high, low, close,
volume, vwap, trades -- the same layout as the Massive files. Months already on disk are skipped.
"""
import argparse, os, time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment, DataFeed

OUT = Path("data/raw/bars_1m")
TZ = "America/New_York"


def fetch(client, ticker, start, end):
    req = StockBarsRequest(symbol_or_symbols=ticker, timeframe=TimeFrame.Minute,
                           start=start.tz_localize(TZ), end=end.tz_localize(TZ),
                           adjustment=Adjustment.SPLIT, feed=DataFeed.SIP)
    df = client.get_stock_bars(req).df
    if df.empty:
        return pd.DataFrame()
    df = df.reset_index()
    df = df.rename(columns={"timestamp": "ts", "trade_count": "trades"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(TZ)
    return df[["ts", "open", "high", "low", "close", "volume", "vwap", "trades"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=["SPY"])
    ap.add_argument("--start", default="2022-06-01")
    ap.add_argument("--end", default="2026-12-03")
    ap.add_argument("--check", action="store_true", help="fetch SPY on 2023-06-01 and print it")
    a = ap.parse_args()
    load_dotenv()
    client = StockHistoricalDataClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"))

    if a.check:
        d = fetch(client, "SPY", pd.Timestamp("2023-06-01"), pd.Timestamp("2023-06-02"))
        rth = d[(d.ts.dt.time >= pd.Timestamp("09:30").time()) & (d.ts.dt.time < pd.Timestamp("16:00").time())]
        print(f"SPY 2023-06-01: {len(d)} bars ({len(rth)} regular-hours), {d.ts.min()} .. {d.ts.max()}")
        print(d.head(3).to_string()); return

    OUT.mkdir(parents=True, exist_ok=True)
    end_all = pd.Timestamp(a.end) + pd.Timedelta(days=1)
    for t in a.tickers:
        path = OUT / f"{t}.parquet"
        have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        done = set(have.ts.dt.strftime("%Y-%m")) if len(have) else set()
        parts = [have] if len(have) else []
        for start in pd.date_range(a.start, a.end, freq="MS"):
            end = min(start + pd.offsets.MonthBegin(1), end_all)
            key = start.strftime("%Y-%m")
            if key in done and end < end_all:
                continue
            df = pd.DataFrame()
            for _ in range(3):
                try:
                    df = fetch(client, t, start, end)
                    break
                except Exception as e:
                    print(t, key, "retry:", e)
                    time.sleep(10)
            parts.append(df)
            print(f"{t} {key}: {len(df):,} bars")
        out = pd.concat([p for p in parts if len(p)]).drop_duplicates("ts").sort_values("ts")
        out.to_parquet(path, index=False)
        print(f"== {t}: {len(out):,} bars, {out.ts.dt.date.nunique()} dates, {out.ts.min()} .. {out.ts.max()}")


if __name__ == "__main__":
    main()
