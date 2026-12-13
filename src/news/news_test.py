"""Does news sentiment predict SPY's next-day return?  (pre-registered in models/prereg_news.json)

STATUS: pre-registered, not run. The download step works, but the free Alpaca news feed only returns
headlines from 2026-04-29 on (3,834 for these symbols), so the 2016-2026 test window cannot be filled.

  python3 -m src.news.news_test download   # Alpaca/Benzinga headlines 2016-2026 for SPY + 8 mega-caps, SPY daily bars
  python3 -m src.news.news_test score      # FinBERT (ProsusAI/finbert) on every headline -> P(pos) - P(neg)
  python3 -m src.news.news_test test       # the one pre-registered test

Signal for day t: mean FinBERT score of all headlines published in (15:50 on day t-1, 15:50 on day t],
standardised by its trailing 60-day mean and std (only past data). Trade: SPY from the close of t to the
close of t+1, long if z > 0, short if z < 0. Headlines published after 15:50 belong to the next day, so
nothing after the entry time is used.
Primary metrics (2016-01 .. 2026-11, ~2,700 days): Spearman IC of z vs next-day return, and drift-adjusted
timing return sign(z) x (r - trailing 250-day mean r), with 5-day block-bootstrap 95% CIs. Secondary: the
same restricted to |z| > 1, and by sub-period (2016-20, 2021-26). Cost: $0.02/share round trip.
Not run: the free Alpaca feed has no headlines before 2026-04-29.
"""
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats import circular_block_ci as block_ci, circular_block_ic_ci as ic_ci

SYMS = ["SPY", "NVDA", "AAPL", "MSFT", "AMZN", "GOOG", "GOOGL", "META", "AMD", "AVGO"]
START, END = "2016-01-01", "2026-11-30"
D = Path("data/raw/news_v2")
SPY_DAILY = Path("data/raw/news/spy_daily.parquet")
TZ = "America/New_York"


def download():
    """Alpaca news REST endpoint, explicit start/end, oldest first, following next_page_token."""
    import requests
    from dotenv import load_dotenv
    load_dotenv()
    H = {"APCA-API-KEY-ID": os.getenv("ALPACA_API_KEY"), "APCA-API-SECRET-KEY": os.getenv("ALPACA_SECRET_KEY")}
    url = "https://data.alpaca.markets/v1beta1/news"
    D.mkdir(parents=True, exist_ok=True)
    for start in pd.date_range(START, END, freq="MS"):
        path = D / f"{start:%Y-%m}.parquet"
        if path.exists():
            continue
        end = start + pd.offsets.MonthBegin(1)
        params = {"symbols": ",".join(SYMS), "start": f"{start:%Y-%m-%d}T00:00:00Z", "end": f"{end:%Y-%m-%d}T00:00:00Z",
                  "limit": 50, "sort": "asc", "include_content": "false"}
        rows, token = [], None
        while True:
            if token:
                params["page_token"] = token
            for _ in range(5):
                r = requests.get(url, headers=H, params=params, timeout=30)
                if r.status_code != 429:
                    break
                time.sleep(5)
            r.raise_for_status()
            js = r.json()
            for n in js.get("news", []):
                rows.append({"id": n["id"], "created_at": n["created_at"], "headline": n.get("headline", ""),
                             "summary": n.get("summary", ""), "symbols": ",".join(n.get("symbols") or []),
                             "source": n.get("source", "")})
            token = js.get("next_page_token")
            if not token:
                break
            time.sleep(0.3)                                    # stay under 200 requests/minute
        df = pd.DataFrame(rows).drop_duplicates("id") if rows else pd.DataFrame(columns=["id", "created_at", "headline"])
        if len(df):
            ts = pd.to_datetime(df.created_at, utc=True)
            assert ts.min() >= pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=1), "date filter not applied"
        df.to_parquet(path, index=False)
        print(f"{start:%Y-%m}: {len(df):,} headlines" + (f" ({df.created_at.min()} .. {df.created_at.max()})" if len(df) else ""), flush=True)
    print("SPY daily bars already in", SPY_DAILY, "(kept from the first run)")


def score(batch=64):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mdl = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    lab = {v.lower(): k for k, v in mdl.config.id2label.items()}
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    mdl.to(dev)
    df = pd.concat([pd.read_parquet(p) for p in sorted(D.glob("20*.parquet"))]).drop_duplicates("id")
    out = D / "scored.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["id", "s"])
    todo = df[~df.id.isin(set(done.id))]
    print(f"{len(df):,} headlines, {len(todo):,} to score on {dev}")
    res, t0 = [], time.time()
    texts, ids = todo.headline.fillna("").tolist(), todo.id.tolist()
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            p = torch.softmax(mdl(**enc).logits, -1).cpu().numpy()
            res.extend(zip(ids[i:i + batch], p[:, lab["positive"]] - p[:, lab["negative"]]))
            if (i // batch) % 200 == 0:
                print(f"  {i + batch:,}/{len(texts):,}  {time.time() - t0:.0f}s", flush=True)
                pd.concat([done, pd.DataFrame(res, columns=["id", "s"])]).to_parquet(out, index=False)
    pd.concat([done, pd.DataFrame(res, columns=["id", "s"])]).to_parquet(out, index=False)
    print("scored")


def test():
    from scipy.stats import spearmanr
    news = pd.concat([pd.read_parquet(p) for p in sorted(D.glob("20*.parquet"))]).drop_duplicates("id")
    sc = pd.read_parquet(D / "scored.parquet")
    news = news.merge(sc, on="id")
    t = pd.to_datetime(news.created_at, utc=True).dt.tz_convert(TZ)
    # headline belongs to day d if published in (15:50 of the previous session, 15:50 of d]
    shifted = t + pd.Timedelta(hours=24) - pd.Timedelta(hours=15, minutes=50)    # 15:50 -> next calendar day
    news["cal"] = (shifted - pd.Timedelta(seconds=1)).dt.date
    spy = pd.read_parquet(SPY_DAILY).sort_values("day").reset_index(drop=True)
    sess = pd.Index(spy.day)
    # map calendar day -> the first session on/after it (weekend/holiday news rolls forward)
    pos = sess.searchsorted(pd.Index(news.cal))
    news = news[pos < len(sess)].copy(); news["day"] = sess[pos[pos < len(sess)]]
    daily = news.groupby("day").agg(sent=("s", "mean"), n=("s", "size"))
    spy["r_next"] = np.log(spy.close.shift(-1) / spy.close) * 1e4                 # close(t) -> close(t+1), bp
    spy["drift"] = spy.r_next.shift(1).rolling(250, min_periods=120).mean()       # trailing, past only
    d = spy.set_index("day").join(daily, how="inner")
    d["z"] = (d.sent - d.sent.shift(1).rolling(60, min_periods=40).mean()) / d.sent.shift(1).rolling(60, min_periods=40).std()
    d = d[(d.index >= pd.Timestamp(START).date()) & (d.index <= pd.Timestamp(END).date())].dropna(subset=["z", "r_next", "drift"])
    cost = 0.02 / d.close * 1e4
    print(f"{len(news):,} scored headlines -> {len(d):,} trading days ({d.index.min()} .. {d.index.max()}); "
          f"median {d.n.median():.0f} headlines/day; mean cost {cost.mean():.2f} bp")

    def report(x, label):
        ic = spearmanr(x.z, x.r_next).correlation; lo, hi = ic_ci(x.z.values, x.r_next.values)
        timing = np.sign(x.z) * (x.r_next - x.drift); tl, th = block_ci(timing.values)
        net = np.sign(x.z) * x.r_next - 0.02 / x.close * 1e4; nl, nh = block_ci(net.values)
        print(f"  {label:22s} n={len(x):5d}  IC {ic:+.3f} [{lo:+.3f},{hi:+.3f}]  timing {timing.mean():+.2f}bp "
              f"[{tl:+.2f},{th:+.2f}]  long-short net {net.mean():+.2f}bp [{nl:+.2f},{nh:+.2f}]  "
              f"always-long {x.r_next.mean():+.2f}bp")
    report(d, "PRIMARY all days")
    report(d[d.z.abs() > 1], "secondary |z|>1")
    report(d[d.index < pd.Timestamp("2021-01-01").date()], "secondary 2016-2020")
    report(d[d.index >= pd.Timestamp("2021-01-01").date()], "secondary 2021-2026")
    d.to_parquet("data/processed/news_daily.parquet")


if __name__ == "__main__":
    {"download": download, "score": score, "test": test}[sys.argv[1]]()
