import pandas as pd
import pandas_market_calendars as mcal
from src.engine import simulate_trade
from src.options_leg import DayQuotes, option_trade, shares_trade

TZ = "America/New_York"
SIDE_MAP = {"LONG": 1, "SHORT": -1}

grid = pd.read_parquet("data/processed/grid_5min.parquet")
grid["recv"] = pd.to_datetime(grid.ingested_at.astype("int64"), unit="ms", utc=True).dt.tz_convert(TZ)
grid["day"] = grid.slot.dt.date
bars = pd.read_parquet("data/raw/massive_1m.parquet").set_index("ts").sort_index()
cal = mcal.get_calendar("NYSE").schedule(start_date=str(grid.day.min()), end_date=str(grid.day.max()))
closes = {d.date(): c.tz_convert(TZ) for d, c in cal.market_close.items()}

trades, events = [], []
for day, g in grid.groupby("day"):
    close = closes[day]
    g = g.sort_values("slot")
    g["green"] = g.color == "green"
    g["start"] = g.green & ~g.green.shift(1, fill_value=False)
    win = g[(g.slot.dt.time >= pd.Timestamp("09:35").time()) &
            (g.slot <= close - pd.Timedelta(minutes=30))]
    day_bars = bars[bars.index.date == day]
    dq = DayQuotes.load(day)
    busy_until = None
    for _, s in win[win.start].iterrows():
        side = SIDE_MAP[s.side]
        if busy_until is not None and s.recv < busy_until:
            events.append({"day": day, "slot": s.slot, "blocked": True})
            continue
        events.append({"day": day, "slot": s.slot, "blocked": False})
        tr = simulate_trade(day_bars, s.recv, side, s.atr, s.atr, close)
        if tr is None:
            continue
        busy_until = tr["exit_instant"]
        opt = option_trade(tr, dq, side, s.atr)
        sh = shares_trade(tr, s.atr)
        trades.append({"day": day, "slot": s.slot, "side": side, "atr": s.atr, **tr,
                       **{f"opt_{k}": v for k, v in opt.items()},
                       "sh_R": sh["R"], "sh_pnl": sh["pnl"]})

ev, tr = pd.DataFrame(events), pd.DataFrame(trades)
tr.to_parquet("data/processed/b1_t1_trades.parquet", index=False)

print(f"green starts in window: {len(ev):,}   blocked by an open trade: {ev.blocked.sum():,} "
      f"({ev.blocked.mean():.1%})   per day: {len(ev)/ev.day.nunique():.1f}")
ok = tr[tr.opt_tradeable == True]
print(f"trades: {len(tr):,}   option-tradeable: {len(ok):,}   untradeable: {(tr.opt_tradeable == False).sum()}")
print("\nexit reasons:\n", tr.reason.value_counts(normalize=True).round(3).to_string())
print("\nper trade:")
for name, col in [("option R", ok.opt_R), ("share  R", tr.sh_R)]:
    print(f"  {name}: mean {col.mean():+.3f}  median {col.median():+.3f}  win rate {(col > 0).mean():.1%}")
print("\nby side (option R):\n", ok.groupby("side").opt_R.agg(["count", "mean"]).round(3).to_string())
daily = ok.groupby("day").opt_R.sum()
print(f"\ndaily option R: mean {daily.mean():+.3f}  sd {daily.std():.3f}  days {len(daily)}")
print(f"ask size short: {ok.opt_ask_size_short.mean():.1%}   exit quote late: {ok.opt_exit_quote_late.mean():.1%}")