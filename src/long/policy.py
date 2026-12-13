"""Torch-free policy evaluation shared by the long study and the report scripts."""
import pandas as pd

KAPPAS, MARGINS, REWARDS = (1.0, 2.0), (0.0, 0.065, 0.13), ("R", "down0.25")


def simulate(p, days, R, pick):
    """One position at a time. pick(p) -> the chosen candidate per slot (rows), already filtered."""
    best = pick(p[p.day.isin(set(days))]).sort_values("recv")
    daily, n = {d: 0.0 for d in days}, 0
    for day, rows in best.groupby("day"):
        busy = None
        for r in rows.itertuples():
            if busy is not None and r.recv < busy:
                continue
            daily[day] += getattr(r, R)
            n += 1
            busy = r.exit_instant
    return pd.Series(daily), n


def pick_entry(kappa, m):
    def f(p):
        p = p.assign(lcb=p.q_mean - kappa * p.q_std)
        b = p.loc[p.groupby("slot").lcb.idxmax()]
        return b[b.lcb > m]
    return f


def pick_b1(key):
    return lambda p: p[p.start & (p.side == p.sideK) & (p.tkey == key)]
