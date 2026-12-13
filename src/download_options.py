import argparse, io, math, time
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests

BASE = "http://127.0.0.1:25503/v3/option"
KEEP = ["expiration", "strike", "right", "timestamp", "bid", "bid_size", "ask", "ask_size"]


def eligible_expiration(session_date, expirations, min_dte=3):
    """First expiration at least `min_dte` calendar days after session_date."""
    for expiration in expirations:
        if expiration >= session_date + timedelta(days=min_dte):
            return expiration
    return None


def get_expirations():
    r = requests.get(f"{BASE}/list/expirations", params={"symbol": "SPY"}, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return sorted(pd.to_datetime(df["expiration"]).dt.date)


def day_range(bars, d):
    """SPY regular-hours low/high on date d, from Massive bars."""
    day = bars[(bars.ts.dt.date == d)
               & (bars.ts.dt.time >= pd.Timestamp("09:30").time())
               & (bars.ts.dt.time < pd.Timestamp("16:00").time())]
    return day.low.min(), day.high.max()


def download_day(d, exp, lo, hi, band):
    params = {"symbol": "SPY", "expiration": exp.strftime("%Y%m%d"), "strike": "*",
              "right": "both", "date": d.strftime("%Y%m%d"), "interval": "1m"}
    r = requests.get(f"{BASE}/history/quote", params=params, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df[(df.strike >= math.floor(lo) - band) & (df.strike <= math.ceil(hi) + band)]
    df = df[KEEP].copy()
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("America/New_York")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", help="YYYY-MM-DD; default = all sessions in the grid")
    ap.add_argument("--min-dte", type=int, default=3, help="nearest expiry at least this many calendar days out")
    ap.add_argument("--band", type=int, default=15, help="$ beyond the day's range to keep (deep ITM needs more)")
    ap.add_argument("--bars", default="data/raw/massive_1m.parquet", help="1-min bars used for dates and day ranges")
    ap.add_argument("--all-bar-dates", action="store_true", help="download every regular session in --bars")
    ap.add_argument("--check", action="store_true", help="availability check only: no bars needed, nothing saved")
    args = ap.parse_args()

    out = Path("data/raw/option_quotes" + (f"_dte{args.min_dte}" if args.min_dte != 3 else ""))
    out.mkdir(parents=True, exist_ok=True)
    if args.check:
        expirations = get_expirations()
        print(f"expirations listed: {len(expirations)}, first {expirations[0]}, last {expirations[-1]}")
        for x in args.dates:
            d = pd.Timestamp(x).date()
            exp = eligible_expiration(d, expirations, args.min_dte)
            try:
                df = download_day(d, exp, -1e9, 1e9, args.band)
                ok = df[(df.bid > 0) & (df.ask > df.bid)]
                print(f"{d} exp={exp} rows={len(df):,} valid={len(ok):,} strikes={df.strike.nunique()} "
                      f"[{df.strike.min():.0f}-{df.strike.max():.0f}] minutes={df.timestamp.nunique()}")
            except Exception as e:
                print(d, "FAILED:", e)
        return
    bars = pd.read_parquet(args.bars)
    if args.all_bar_dates:
        rth = bars[(bars.ts.dt.time >= pd.Timestamp("09:30").time()) & (bars.ts.dt.time < pd.Timestamp("16:00").time())]
        cnt = rth.groupby(rth.ts.dt.date).size()
        dates = sorted(cnt[cnt >= 200].index)          # full or half regular sessions
    elif args.dates:
        dates = [pd.Timestamp(x).date() for x in args.dates]
    else:
        grid = pd.read_parquet("data/processed/grid_5min.parquet")
        dates = sorted(pd.to_datetime(grid["date"]).dt.date.unique())

    expirations = get_expirations()
    print(f"{len(dates)} sessions, {len(expirations)} expirations listed")

    for d in dates:
        path = out / f"{d}.parquet"
        if path.exists():
            continue
        exp = eligible_expiration(d, expirations, args.min_dte)
        if exp is None:
            print(d, "no eligible expiration"); continue
        lo, hi = day_range(bars, d)
        t0 = time.time()
        try:
            df = download_day(d, exp, lo, hi, args.band)
        except Exception as e:
            print(d, "FAILED:", e); continue
        df.to_parquet(path, index=False)
        print(f"{d} exp={exp} rows={len(df):,} strikes={df.strike.nunique()} "
              f"[{df.strike.min():.0f}-{df.strike.max():.0f}] SPY {lo:.2f}-{hi:.2f} "
              f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()