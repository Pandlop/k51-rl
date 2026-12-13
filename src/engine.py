import pandas as pd

ONE_MIN = pd.Timedelta(minutes=1)


def simulate_trade(bars, decision_ts, side, target_dist, stop_dist,
                   session_close, max_minutes=40, exit_at_ts=None):
    """Simulate one SPY bracket trade on 1-minute bars.

    bars:          Massive 1-min bars, DatetimeIndex = bar start (America/New_York),
                   columns open/high/low/close, sorted.
    decision_ts:   AWS receipt time of the snapshot (tz-aware).
    side:          +1 long, -1 short.
    target_dist:   $ distance from the fill to the target.
    stop_dist:     $ distance from the fill to the stop.
    session_close: that day's close (tz-aware), e.g. 16:00 or 13:00.
    exit_at_ts:    optional receipt time of an agent exit decision.
    Returns a dict, or None if no entry is possible before the forced close.
    """
    idx = bars.index
    O = bars["open"].to_numpy()
    H = bars["high"].to_numpy()
    L = bars["low"].to_numpy()
    C = bars["close"].to_numpy()

    forced = session_close - pd.Timedelta(minutes=10)

    # entry: first bar starting strictly after the decision
    i0 = idx.searchsorted(decision_ts, side="right")
    if i0 >= len(idx) or idx[i0] >= forced:
        return None
    entry_ts, entry_px = idx[i0], O[i0]

    target = entry_px + side * target_dist
    stop = entry_px - side * stop_dist
    time_end = entry_ts + pd.Timedelta(minutes=max_minutes)
    agent_bar = None
    if exit_at_ts is not None:
        j = idx.searchsorted(exit_at_ts, side="right")
        agent_bar = idx[j] if j < len(idx) else None

    def out(px, reason, instant):
        return {"entry_ts": entry_ts, "entry_px": entry_px, "exit_px": px,
                "reason": reason, "exit_instant": instant,
                "pnl_per_share": side * (px - entry_px)}

    for i in range(i0, len(idx)):
        t = idx[i]

        if t >= time_end:                                   # time limit
            return out(C[i - 1], "time", time_end)
        if t >= forced:                                     # forced close
            return out(O[i], "forced", t)
        if agent_bar is not None and i > i0 and t >= agent_bar:   # agent exit
            return out(O[i], "agent", t)

        if i > i0:                                          # gap at the open
            if side * (O[i] - stop) <= 0:
                return out(O[i], "stop", t)
            if side * (O[i] - target) >= 0:
                return out(O[i], "target", t)

        hit_stop = L[i] <= stop if side == 1 else H[i] >= stop
        hit_target = H[i] >= target if side == 1 else L[i] <= target
        if hit_stop:                                        # stop first
            return out(stop, "stop", t + ONE_MIN)
        if hit_target:
            return out(target, "target", t + ONE_MIN)

    # Data ran out (should not happen in regular hours): exit at the last close
    return out(C[-1], "eod_data", idx[-1] + ONE_MIN)