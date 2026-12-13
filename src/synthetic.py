import numpy as np
from src.dqn import train

T, H, DRIFT, NOISE, COST = 30, 3, 0.25, 0.3, 0.1
rng = np.random.default_rng(1)


def make_day():
    sig = rng.choice([-1, 0, 1], size=T, p=[0.15, 0.70, 0.15])
    inc = rng.normal(0, NOISE, size=T + H + 1)
    for t in range(T):
        inc[t + 1:t + 1 + H] += DRIFT * sig[t]
    return sig, inc


def obs(sig_t, t, in_trade=0, side=0, unreal=0.0, held=0, ent=0):
    return np.array([sig_t, rng.normal(), rng.normal(), in_trade, side, unreal, held,
                     (T - t) / T, ent], np.float32)


FLAT_MASK = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0], bool)    # skip, long, short
IN_MASK = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1], bool)       # hold, exit


def day_transitions(sig, inc):
    out = []  # (s, a, r, s2, m2, done)

    def flat_state(t):
        return (obs(sig[t], t), FLAT_MASK) if t < T else (np.zeros(9, np.float32), np.zeros(9, bool))

    for t in range(T):
        s, _ = flat_state(t)
        s2, m2 = flat_state(t + 1)
        out.append((s, 0, 0.0, s2, m2, t + 1 >= T))
        for a, side in [(1, 1), (4, -1)]:
            ent = side * sig[t]
            cum = side * inc[t + 1]
            s_in = obs(sig[t + 1] if t + 1 < T else 0, t + 1, 1, side, cum, 1, ent)
            out.append((s, a, 0.0, s_in, IN_MASK, False))
            for k in range(1, H):
                # exit now
                s2, m2 = flat_state(t + k)
                out.append((s_in, 8, cum - COST, s2, m2, t + k >= T))
                # hold
                cum2 = cum + side * inc[t + k + 1]
                if k + 1 < H:
                    s_next = obs(sig[t + k + 1] if t + k + 1 < T else 0, t + k + 1, 1, side, cum2, k + 1, ent)
                    out.append((s_in, 7, 0.0, s_next, IN_MASK, False))
                    s_in, cum = s_next, cum2
                else:                                   # natural close after H steps
                    s2, m2 = flat_state(t + H)
                    out.append((s_in, 7, cum2 - COST, s2, m2, t + H >= T))
    return out


def build(n_days):
    rows = [x for _ in range(n_days) for x in day_transitions(*make_day())]
    S, a, r, S2, M2, d = (np.array(z) for z in zip(*rows))
    return S.astype(np.float32), a, r.astype(np.float32), S2.astype(np.float32), M2, d.astype(bool)


def check(agent, n_days=200):
    """Share of decisions where the agent does the known-optimal thing."""
    entry_ok = skip_ok = hold_ok = n_sig = n_zero = n_hold = 0
    for _ in range(n_days):
        sig, inc = make_day()
        for t in range(T):
            a = agent.act(obs(sig[t], t), FLAT_MASK)
            if sig[t] == 0:
                n_zero += 1; skip_ok += a == 0
            else:
                n_sig += 1; entry_ok += a == (1 if sig[t] == 1 else 4)
                side = sig[t]
                h = agent.act(obs(0, t + 1, 1, side, DRIFT, 1, 1), IN_MASK)
                n_hold += 1; hold_ok += h == 7
    return entry_ok / n_sig, skip_ok / n_zero, hold_ok / n_hold


if __name__ == "__main__":
    agent, _ = train(*build(300), steps=20_000, eval_every=2000, eval_fn=lambda ag: np.mean(check(ag, 50)))
    e, s, h = check(agent)
    print(f"\ncorrect entry on a signal: {e:.1%}   skip with no signal: {s:.1%}   hold an aligned trade: {h:.1%}")
    print("PASS" if min(e, s, h) > 0.9 else "FAIL")