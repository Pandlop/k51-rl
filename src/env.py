import numpy as np
import pandas as pd
from src.engine import simulate_trade
from src.options_leg import option_trade
from src.baselines import quotes, target_dist
from src.features import FEATURES

ACTIONS = ["skip", "L_T1", "L_T2", "L_T3", "S_T1", "S_T2", "S_T3", "hold", "exit"]
N_ACTIONS = len(ACTIONS)
KEYS = ["T1", "T2", "T3"]



def decode(a):
    """entry action -> (side, target key)"""
    return (1 if a <= 3 else -1), KEYS[(a - 1) % 3]


class SessionEnv:
    def __init__(self, g, bars_by_day, closes, features=FEATURES):
        self.g, self.bars, self.closes, self.features = g, bars_by_day, closes, features
        self.n_obs = len(features) + 22

    # episode
    def reset(self, day):
        self.day, self.close = day, self.closes[day]
        self.forced = self.close - pd.Timedelta(minutes=10)
        self.rows = self.g[self.g.day == day].sort_values("slot").reset_index(drop=True)
        self.i, self.pos, self.busy_until, self.log = 0, None, None, []
        self._advance(skip_current=False)
        return self._obs(), self._mask()

    def _entry_allowed(self, r):
        return (r.slot.time() >= pd.Timestamp("09:35").time()
                and r.slot <= self.close - pd.Timedelta(minutes=30)
                and (self.busy_until is None or r.recv >= self.busy_until))

    def _close_pos(self, opt, tr, how):
        self.log.append({"day": self.day, "entry_slot": self.pos["slot"], "side": self.pos["side"],
                         "target": self.pos["key"], "reason": how, "R": opt["R"],
                         "exit_instant": tr["exit_instant"]})
        self.busy_until = tr["exit_instant"]
        self.pos = None
        return opt["R"]

    def _advance(self, skip_current=True):
        """Move to the next decision point; book any trade that closes on the way."""
        reward = 0.0
        if skip_current:
            self.i += 1
        while self.i < len(self.rows):
            r = self.rows.iloc[self.i]
            if self.pos is not None:
                if r.recv.ceil("min") >= self.pos["tr"]["exit_instant"]:   # closed before this decision
                    reward += self._close_pos(self.pos["opt"], self.pos["tr"], self.pos["tr"]["reason"])
                    continue                                              # re-check this row as flat
                return reward, False
            if self._entry_allowed(r):
                return reward, False
            self.i += 1
        if self.pos is not None:                                          # end of day: forced close
            reward += self._close_pos(self.pos["opt"], self.pos["tr"], self.pos["tr"]["reason"])
        return reward, True

    # step
    def step(self, a):
        r = self.rows.iloc[self.i]
        reward = 0.0
        assert self._mask()[a], f"invalid action {ACTIONS[a]}"
        if self.pos is None and 1 <= a <= 6:
            side, key = decode(a)
            dist = target_dist(r, side, key)
            tr = simulate_trade(self.bars[self.day], r.recv, side, dist, r.atr, self.close)
            if tr is not None:
                opt = option_trade(tr, quotes(self.day), side, r.atr)
                if opt["tradeable"]:
                    self.pos = {"slot": r.slot, "recv": r.recv, "side": side, "key": key,
                                "dist": dist, "atr": r.atr, "tr": tr, "opt": opt,
                                "ent": [float(side * r.sideK), float(r.score_semaforo), float(r.green)]}
        elif self.pos is not None and a == 8:
            p = self.pos
            tr = simulate_trade(self.bars[self.day], p["recv"], p["side"], p["dist"], p["atr"],
                                self.close, exit_at_ts=r.recv)
            opt = option_trade(tr, quotes(self.day), p["side"], p["atr"])
            reward += self._close_pos(opt, tr, tr["reason"])
        r2, done = self._advance()
        return (None if done else self._obs()), reward + r2, done

    # observation and mask
    def _mask(self):
        r = self.rows.iloc[self.i]
        if self.pos is not None:
            return np.array([0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
        return np.array([1, 1, pd.notna(r.T2L), pd.notna(r.T3L),
                         1, pd.notna(r.T2S), pd.notna(r.T3S), 0, 0], dtype=bool)

    def _obs(self):
        r = self.rows.iloc[self.i]
        f = [float(getattr(r, c)) if pd.notna(getattr(r, c)) else 0.0 for c in self.features]
        mins_to_forced = (self.forced - r.recv).total_seconds() / 60
        p = self.pos
        if p is None:
            pos = [0] * 12
        else:
            entry = p["tr"]["entry_px"]
            held = (r.recv - p["tr"]["entry_ts"]).total_seconds() / 60
            pos = [1, p["side"], *(np.array(KEYS) == p["key"]).astype(float),
                   p["side"] * (entry + p["side"] * p["dist"] - r.close) / r.atr,   # distance to target (ATR)
                   p["side"] * (r.close - (entry - p["side"] * p["atr"])) / r.atr,  # distance to stop (ATR)
                   p["side"] * (r.close - entry) / p["atr"],                        # unrealized, in stop units
                   held / 5, *p["ent"]]
        k51 = [r.sideK, float(r.green), float(pd.notna(r.T2L)), float(pd.notna(r.T3L)),
               float(pd.notna(r.T2S)), mins_to_forced / 60,
               *[0.0 if pd.isna(v) else float(v) for v in (r.spr_L, r.prem_L, r.spr_S, r.prem_S)]]
        return np.array(f + pos + k51, dtype=np.float32)


def run_agent(env, agent, days):
    """Play each day greedily with the agent. Returns (daily R series, trade log)."""
    daily, logs = {}, []
    for d in days:
        obs, mask = env.reset(d)
        total, done = 0.0, False
        while not done:
            a = agent.act(obs, mask)
            obs, rew, done = env.step(a)
            mask = None if done else env._mask()
            total += rew
        daily[d] = total
        logs.extend(env.log)
    return pd.Series(daily), pd.DataFrame(logs)