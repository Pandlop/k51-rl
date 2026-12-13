import numpy as np
import pandas as pd
from multiprocessing import Pool
from src.baselines import load
from src.env import SessionEnv

G = BARS = CLOSES = None


def _init():
    global G, BARS, CLOSES
    G, BARS, CLOSES = load(window=False)


def _try(env, saved, a):
    env.i, env.pos, env.busy_until = saved
    obs2, r, done = env.step(a)
    nm = env._mask() if not done else np.zeros(9, dtype=bool)
    return r, (obs2 if not done else np.zeros(env.n_obs, np.float32)), nm, done


def day_transitions(day):
    env = SessionEnv(G, BARS, CLOSES)
    env.reset(day)
    out = []

    def add(s, a, r, s2, m2, d):
        out.append((day, s, a, r, s2, m2, d))

    for i in range(len(env.rows)):
        env.i, env.pos, env.busy_until = i, None, None
        if not env._entry_allowed(env.rows.iloc[i]):
            continue
        s, m = env._obs(), env._mask()
        for a in np.flatnonzero(m):
            r, s2, m2, d = _try(env, (i, None, None), a)
            add(s, a, r, s2, m2, d)
            # follow an opened trade: hold/exit at each later decision point
            while env.pos is not None and not d:
                saved = (env.i, env.pos, env.busy_until)
                s_in = env._obs()
                r_x, s2_x, m2_x, d_x = _try(env, saved, 8)          # exit here
                add(s_in, 8, r_x, s2_x, m2_x, d_x)
                r_h, s2_h, m2_h, d_h = _try(env, saved, 7)          # hold
                add(s_in, 7, r_h, s2_h, m2_h, d_h)
                d = d_h                                              # continue along the hold path
    return out


if __name__ == "__main__":
    _init()
    days = sorted(G.day.unique())
    with Pool(4, initializer=_init) as pool:
        res = pool.map(day_transitions, days)
    rows = [t for day in res for t in day]
    df = pd.DataFrame({
        "day": [t[0] for t in rows],
        "a": np.array([t[2] for t in rows], np.int8),
        "r": np.array([t[3] for t in rows], np.float32),
        "done": np.array([t[6] for t in rows], bool)})
    S = np.stack([t[1] for t in rows]); S2 = np.stack([t[4] for t in rows]); M2 = np.stack([t[5] for t in rows])
    np.savez_compressed("data/processed/transitions.npz", S=S, S2=S2, M2=M2,
                        a=df.a.values, r=df.r.values, done=df.done.values,
                        day=df.day.astype(str).values)
    print(f"{len(df):,} transitions over {len(days)} days")
    print(df.groupby("a").r.agg(["count", "mean"]).round(3).to_string())