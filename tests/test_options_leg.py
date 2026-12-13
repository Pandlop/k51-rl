import numpy as np
import pandas as pd
import pytest
import src.options_leg as ol
from src.options_leg import DayQuotes, option_trade, shares_trade

TZ = "America/New_York"
T0 = pd.Timestamp("2026-11-03 10:01", tz=TZ)
T1 = pd.Timestamp("2026-11-03 10:02", tz=TZ)
EXP = pd.Timestamp("2026-11-06").date()


def quotes(rows):
    """rows: (timestamp, right, strike, bid, ask, bid_size, ask_size)"""
    df = pd.DataFrame(rows, columns=["timestamp", "right", "strike", "bid", "ask", "bid_size", "ask_size"])
    df["expiration"] = EXP
    return DayQuotes(df)


def trade(exit_instant=T1, entry_px=100.0):
    return {"entry_ts": T0, "entry_px": entry_px, "exit_px": entry_px + 1, "reason": "target",
            "exit_instant": exit_instant, "pnl_per_share": 1.0}


@pytest.fixture
def fixed_delta(monkeypatch):
    monkeypatch.setattr(ol, "abs_delta", lambda *a, **k: 0.5)


def test_call_picks_first_itm_strike(fixed_delta):
    dq = quotes([(T0, "CALL", 99, 5.00, 5.10, 10, 10), (T0, "CALL", 98, 6.00, 6.10, 10, 10),
                 (T1, "CALL", 99, 5.50, 5.60, 10, 10)])
    r = option_trade(trade(), dq, +1, atr=1.0)
    assert r["strike"] == 99 and r["right"] == "CALL"


def test_put_for_short(fixed_delta):
    dq = quotes([(T0, "PUT", 101, 5.00, 5.10, 10, 10), (T1, "PUT", 101, 5.50, 5.60, 10, 10)])
    r = option_trade(trade(), dq, -1, atr=1.0)
    assert r["strike"] == 101 and r["right"] == "PUT"


def test_skips_crossed_and_cheap(fixed_delta):
    dq = quotes([(T0, "CALL", 99, 5.20, 5.10, 10, 10),   # crossed -> invalid
                 (T0, "CALL", 98, 4.00, 4.10, 10, 10),   # valid but mid < $5
                 (T0, "CALL", 97, 6.00, 6.10, 10, 10),   # first valid with mid >= $5
                 (T1, "CALL", 97, 6.50, 6.60, 10, 10)])
    assert option_trade(trade(), dq, +1, atr=1.0)["strike"] == 97


def test_no_contract_untradeable(fixed_delta):
    dq = quotes([(T0, "CALL", 99, 0.00, 5.10, 0, 10)])  # one-sided
    r = option_trade(trade(), dq, +1, atr=1.0)
    assert r == {"tradeable": False, "why": "no_valid_contract"}


def test_sizing_and_pnl(fixed_delta):
    # risk per contract = 1.0 * 0.5 * 100 = $50 -> n = 4
    dq = quotes([(T0, "CALL", 99, 5.00, 5.10, 10, 10), (T1, "CALL", 99, 5.50, 5.60, 10, 10)])
    r = option_trade(trade(), dq, +1, atr=1.0)
    assert r["n"] == 4 and r["planned_risk"] == pytest.approx(200)
    assert r["pnl"] == pytest.approx(4 * 100 * (5.50 - 5.10) - 2 * 0.65 * 4)
    assert r["R"] == pytest.approx(154.80 / 200)
    assert r["ret_premium"] == pytest.approx(154.80 / 2040)

def test_too_risky_untradeable(fixed_delta):
    # one contract = 7 * 0.5 * 100 = $350 > $300
    dq = quotes([(T0, "CALL", 99, 5.00, 5.10, 10, 10)])
    assert option_trade(trade(), dq, +1, atr=7.0)["why"] == "one_contract_too_risky"


def test_missing_delta_uses_one(monkeypatch):
    monkeypatch.setattr(ol, "abs_delta", lambda *a, **k: np.nan)
    dq = quotes([(T0, "CALL", 99, 5.00, 5.10, 10, 10), (T1, "CALL", 99, 5.50, 5.60, 10, 10)])
    r = option_trade(trade(), dq, +1, atr=1.0)       # 1.0 * 1.0 * 100 = $100 -> n = 2
    assert r["delta_missing"] and r["n"] == 2


def test_invalid_exit_quote_uses_next(fixed_delta):
    T2 = T1 + pd.Timedelta(minutes=1)
    dq = quotes([(T0, "CALL", 99, 5.00, 5.10, 10, 10),
                 (T1, "CALL", 99, 0.00, 5.60, 0, 10),    # bid missing at the exit instant
                 (T2, "CALL", 99, 5.40, 5.50, 10, 10)])
    r = option_trade(trade(), dq, +1, atr=1.0)
    assert r["bid_out"] == 5.40 and r["exit_quote_late"]


def test_ask_size_flag(fixed_delta):
    dq = quotes([(T0, "CALL", 99, 5.00, 5.10, 10, 2), (T1, "CALL", 99, 5.50, 5.60, 10, 10)])
    assert option_trade(trade(), dq, +1, atr=1.0)["ask_size_short"]   # n = 4 > ask size 2


def test_shares_trade():
    r = shares_trade(trade(), atr=1.0)   # 200 shares, +$1 each, 1 bp on 100 + 101
    assert r["shares"] == 200
    assert r["pnl"] == pytest.approx(200 * 1.0 - 0.0001 * 200 * 201)   # 195.98