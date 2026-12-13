import pandas as pd
import pytest
from src.engine import simulate_trade

TZ = "America/New_York"


def ts(s):
    return pd.Timestamp(f"2026-11-03 {s}", tz=TZ)


def make_bars(start, n, overrides=None, px=100.0):
    """n flat 1-minute bars from `start` (open=close=px, range +/-0.2),
    with {i: (o, h, l, c)} overrides."""
    idx = pd.date_range(ts(start), periods=n, freq="1min")
    rows = [(px, px + 0.2, px - 0.2, px)] * n
    for i, r in (overrides or {}).items():
        rows[i] = r
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])


CLOSE = ts("16:00")


def test_long_target():
    b = make_bars("10:00", 10, {2: (100.3, 101.2, 100.2, 101.0)})
    r = simulate_trade(b, ts("09:59:30"), +1, 1.0, 1.0, CLOSE)
    assert r["reason"] == "target" and r["exit_px"] == 101.0
    assert r["exit_instant"] == ts("10:03") and r["pnl_per_share"] == pytest.approx(1.0)


def test_both_in_one_bar_is_stop():
    b = make_bars("10:00", 10, {1: (100.0, 101.1, 98.9, 100.0)})
    r = simulate_trade(b, ts("09:59:30"), +1, 1.0, 1.0, CLOSE)
    assert r["reason"] == "stop" and r["exit_px"] == 99.0


def test_short_gap_through_stop():
    b = make_bars("10:00", 10, {1: (101.5, 101.8, 101.3, 101.6)})
    r = simulate_trade(b, ts("09:59:30"), -1, 1.0, 1.0, CLOSE)
    assert r["reason"] == "stop" and r["exit_px"] == 101.5
    assert r["exit_instant"] == ts("10:01") and r["pnl_per_share"] == pytest.approx(-1.5)


def test_time_limit():
    b = make_bars("10:00", 50)
    r = simulate_trade(b, ts("09:59:30"), +1, 1.0, 1.0, CLOSE)
    assert r["reason"] == "time" and r["exit_instant"] == ts("10:40")


def test_forced_close():
    b = make_bars("15:40", 20)
    r = simulate_trade(b, ts("15:44:30"), +1, 1.0, 1.0, CLOSE)
    assert r["entry_ts"] == ts("15:45")
    assert r["reason"] == "forced" and r["exit_instant"] == ts("15:50")


def test_early_close_day():
    b = make_bars("12:30", 30)
    r = simulate_trade(b, ts("12:44:10"), +1, 1.0, 1.0, ts("13:00"))
    assert r["reason"] == "forced" and r["exit_instant"] == ts("12:50")


def test_agent_exit():
    b = make_bars("10:00", 30)
    r = simulate_trade(b, ts("09:59:30"), +1, 1.0, 1.0, CLOSE, exit_at_ts=ts("10:07:02"))
    assert r["reason"] == "agent" and r["exit_instant"] == ts("10:08")


def test_no_entry_after_forced_close():
    b = make_bars("15:40", 20)
    assert simulate_trade(b, ts("15:50:10"), +1, 1.0, 1.0, CLOSE) is None