"""Two-year study: B0, B1 and the pessimistic entry model on the K51 port.

Pre-registered (Dec 4, before any long-history result):
  vehicle: 7-day first-ITM options; official = ask/bid fills, sensitivity = mid fills
  entry model: 10-network ensemble per fold, bracket-only, target as input (0.5-2.5 ATR + T2/T3)
  grid (12 per fill): kappa in {1, 2} x margin in {0, 0.065, 0.13} x reward in {R, down0.25};
                      gate = all decisions, targets = all
  choice = best mean daily R on the pooled validation days; test evaluated once per fill
  B1 = follow green starts, K51 side, target T1/T2/T3 chosen on validation per fold
addendum (Dec 4, after tune, before test): folds 4-5 test days (Jun 10-Nov 30, 2026) overlap
  days seen in the short study, so test also reports folds 1-3 alone (180 untouched days).
  An edge present in folds 4-5 but absent in folds 1-3 is treated as suspect.

Usage: python3 -m src.long.entry_long build | train | tune | test
"""
import csv, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import torch

from src.engine import simulate_trade
from src.options_leg import DayQuotes, option_trade, RISK
from src.features import FEATURES
from src.entry_model import candidates, train_member, stats
from src.baselines import block_ci
from src.long.policy import KAPPAS, MARGINS, REWARDS, simulate, pick_entry, pick_b1

TZ = "America/New_York"
SRC = "option_quotes_dte7"
K = 10
FILLS = ("askbid", "mid")
# VEHICLE=shares: the same trades in SPY shares, $0.02/share round trip (1c spread + 1c slippage)
VEHICLE = os.environ.get("VEHICLE", "")
SHARE_RT_COST = 0.02
if VEHICLE == "shares":
    FILLS = ("shares",)
OUTC = "data/processed/long_outcomes.parquet"
COLS = FEATURES + ["spr", "prem", "side", "dist_atr", "is_T2", "is_T3"]
G = BARS = CLOSES = None

# STUDY=2b -> exploratory extension: same outcomes, grid + extra features, separate model folder
STUDY = os.environ.get("STUDY", "")
XTRA = []
if STUDY == "2b":
    from src.long.extra import EXTRA as XTRA
    COLS = COLS + XTRA
GRID = "data/processed/long_grid_x.parquet" if STUDY == "2b" else "data/processed/long_grid.parquet"
MD = f"models/long{STUDY}"
if VEHICLE:
    MD = MD + f"_{VEHICLE}"
if STUDY.startswith("plant"):                       # planted-signal check: same grid, outcomes with a known edge
    OUTC = f"data/processed/long_outcomes_{STUDY}.parquet"
FOLDS = "data/processed/long_folds.json"
BARS_SRC = "data/raw/massive_1m_long.parquet"
BASE_GRID = "data/processed/long_grid.parquet"
if STUDY in ("3A", "3B"):                            # Study 3: untouched 2023-24 test blocks, Alpaca bars
    from src.tech.port import FEATURES as TECH_FEATURES
    BASE_GRID = GRID = "data/processed/s3_grid.parquet"
    OUTC, FOLDS, BARS_SRC = "data/processed/s3_outcomes.parquet", "data/processed/s3_folds.json", "data/raw/bars_1m/SPY.parquet"
    if STUDY == "3B":
        XTRA = list(TECH_FEATURES)
        COLS = COLS + XTRA


def _init():
    global G, BARS, CLOSES
    G = pd.read_parquet(BASE_GRID)
    m1 = pd.read_parquet(BARS_SRC).set_index("ts").sort_index()
    BARS = {d: b for d, b in m1.groupby(m1.index.date)}
    cal = mcal.get_calendar("NYSE").schedule(start_date=str(G.day.min()), end_date=str(G.day.max()))
    CLOSES = {d.date(): c.tz_convert(TZ) for d, c in cal.market_close.items()}


def _day(day):
    dq = DayQuotes.load(day, SRC)
    out = []
    for r in G[G.day == day].itertuples():
        for side, s in [(1, "L"), (-1, "S")]:
            for tkey, dist in candidates(r, s):
                tr = simulate_trade(BARS[day], r.recv, side, dist, r.atr, CLOSES[day])
                if tr is None:
                    continue
                oa = option_trade(tr, dq, side, r.atr, fill="askbid")
                if not oa["tradeable"]:
                    continue
                om = option_trade(tr, dq, side, r.atr, fill="mid")
                n_sh = math.floor(RISK / r.atr)
                out.append({"slot": r.slot, "day": day, "side": side, "tkey": tkey, "dist_atr": dist / r.atr,
                            "R_askbid": oa["R"], "R_mid": om["R"],
                            "R_shares": n_sh * (tr["pnl_per_share"] - SHARE_RT_COST) / RISK,
                            "R_gross": n_sh * tr["pnl_per_share"] / RISK, "exit_instant": tr["exit_instant"],
                            "reason": tr["reason"]})
    return out


def build():
    _init()
    t0 = time.time()
    with Pool(max(2, os.cpu_count() - 1), initializer=_init) as pool:
        res = pool.map(_day, sorted(G.day.unique()))
    df = pd.DataFrame([x for d in res for x in d])
    df.to_parquet(OUTC, index=False)
    print(f"{len(df):,} candidate trades in {time.time() - t0:.0f}s")
    print(df.groupby("tkey")[["R_gross", "R_shares", "R_askbid", "R_mid"]].mean().round(3).to_string())


def design(g, oc):
    st = g[["slot", "start", "recv", "sideK"] + FEATURES + ["spr_L", "prem_L", "spr_S", "prem_S"] + XTRA]
    d = oc.merge(st, on="slot", how="inner")
    d["spr"] = np.where(d.side == 1, d.spr_L, d.spr_S)
    d["prem"] = np.where(d.side == 1, d.prem_L, d.prem_S)
    d["is_T2"], d["is_T3"] = (d.tkey == "T2").astype(float), (d.tkey == "T3").astype(float)
    d[COLS] = d[COLS].astype(float).fillna(0.0)
    return d


def shape(y, rw):
    return y - 0.25 * np.minimum(y, 0) ** 2 if rw == "down0.25" else y


def train():
    g = pd.read_parquet(GRID)
    d = design(g, pd.read_parquet(OUTC))  # OUTC may be the planted copy
    folds = json.load(open(FOLDS))
    os.makedirs(MD, exist_ok=True)
    for f in folds:
        tr_days = sorted(set(pd.to_datetime(f["train"]).date))
        ev = d[d.day.isin(set(pd.to_datetime(f["val"] + f["test"]).date))].copy()
        dtr = d[d.day.isin(set(tr_days))]
        mu, sd = dtr[COLS].mean().values, dtr[COLS].std().values + 1e-6
        Xev = torch.as_tensor((ev[COLS].values - mu) / sd, dtype=torch.float32)
        for fill in FILLS:
            for rw in REWARDS:
                P = []
                for k in range(K):
                    rng = np.random.default_rng(100 + k)
                    boot = set(rng.choice(tr_days, size=len(tr_days), replace=True))
                    db = dtr[dtr.day.isin(boot)]
                    net = train_member((db[COLS].values - mu) / sd, shape(db[f"R_{fill}"].values, rw), seed=k)
                    with torch.no_grad():
                        P.append(net(Xev).numpy())
                P = np.stack(P)
                out = ev[["slot", "day", "side", "tkey", "exit_instant", "start", "recv", "sideK",
                          "R_askbid", "R_mid"] + (["R_shares"] if "R_shares" in ev else [])].copy()
                out["q_mean"], out["q_std"] = P.mean(0), P.std(0)
                out.to_parquet(f"{MD}/preds_fold{f['fold']}_{fill}_{rw}.parquet", index=False)
        print(f"fold {f['fold']}: {len(dtr):,} training candidates ({len(tr_days)} days), "
              f"{len(ev):,} val/test candidates, 4 ensembles x {K}")


def tune():
    folds = json.load(open(FOLDS))
    res, choice = [], {}
    for fill in FILLS:
        R = f"R_{fill}"
        for rw in REWARDS:
            P = {f["fold"]: pd.read_parquet(f"{MD}/preds_fold{f['fold']}_{fill}_{rw}.parquet") for f in folds}
            for kappa in KAPPAS:
                for m in MARGINS:
                    ser, n = [], 0
                    for f in folds:
                        s, k = simulate(P[f["fold"]], [pd.Timestamp(x).date() for x in f["val"]], R, pick_entry(kappa, m))
                        ser.append(s); n += k
                    s = pd.concat(ser)
                    res.append({"fill": fill, "reward": rw, "kappa": kappa, "m": m, "val_R_day": s.mean(),
                                "sharpe": stats(s)[0], "trades_day": n / len(s),
                                "folds_pos": int(sum(x.mean() > 0 for x in ser))})
        r = pd.DataFrame([x for x in res if x["fill"] == fill]).sort_values("val_R_day", ascending=False)
        choice[fill] = r.iloc[0][["reward", "kappa", "m", "val_R_day"]].to_dict()
    r = pd.DataFrame(res)
    with open("ledger.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        for x in r.itertuples():
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), f"long{STUDY}{VEHICLE}", f"entry_long_{x.fill}_{x.reward}", "kappa", x.kappa,
                        "m", x.m, "", "", "", round(x.val_R_day, 4)])
    pd.set_option("display.width", 200)
    print(r.sort_values(["fill", "val_R_day"], ascending=[True, False]).round(3).to_string(index=False))
    json.dump(choice, open(f"{MD}/choice.json", "w"), indent=1, default=float)
    print("\nchoice:", choice)


def test():
    folds = json.load(open(FOLDS))
    choice = json.load(open(f"{MD}/choice.json"))
    for fill in FILLS:
        R, ch = f"R_{fill}", choice[fill]
        ent, b1 = [], []
        for f in folds:
            va = [pd.Timestamp(x).date() for x in f["val"]]
            te = [pd.Timestamp(x).date() for x in f["test"]]
            p = pd.read_parquet(f"{MD}/preds_fold{f['fold']}_{fill}_{ch['reward']}.parquet")
            ent.append(simulate(p, te, R, pick_entry(ch["kappa"], ch["m"])))
            key = max(["1.0", "T2", "T3"], key=lambda k: simulate(p, va, R, pick_b1(k))[0].mean())
            b1.append(simulate(p, te, R, pick_b1(key)))
            print(f"  [{fill}] fold {f['fold']}: entry {ent[-1][0].mean():+.3f} R/day ({ent[-1][1]/len(te):.2f}/day) | "
                  f"B1 ({key}) {b1[-1][0].mean():+.3f} R/day ({b1[-1][1]/len(te):.2f}/day)")
        se, sb = pd.concat([x[0] for x in ent]).sort_index(), pd.concat([x[0] for x in b1]).sort_index()
        ne, nb = sum(x[1] for x in ent), sum(x[1] for x in b1)
        ce, cb, cd = block_ci(se.values), block_ci(sb.values), block_ci((se - sb).values)
        print(f"\nTEST [{fill}] {len(se)} days | choice {ch}")
        print(f"  entry model {se.mean():+.3f} R/day CI [{ce[0]:+.3f}, {ce[1]:+.3f}]  {ne/len(se):.2f} trades/day  "
              f"Sharpe {stats(se)[0]:.2f}")
        print(f"  B1          {sb.mean():+.3f} R/day CI [{cb[0]:+.3f}, {cb[1]:+.3f}]  {nb/len(sb):.2f} trades/day")
        print(f"  entry - B1  {(se - sb).mean():+.3f} R/day CI [{cd[0]:+.3f}, {cd[1]:+.3f}]")
        clean = {pd.Timestamp(x).date() for f in folds if f["fold"] <= 3 or STUDY.startswith("3") for x in f["test"]}
        ce1, ce2 = se[se.index.isin(clean)], sb[sb.index.isin(clean)]
        c1, c2 = block_ci(ce1.values), block_ci(ce2.values)
        print(f"  untouched folds 1-3 ({len(ce1)} days): entry {ce1.mean():+.3f} [{c1[0]:+.3f}, {c1[1]:+.3f}] | "
              f"B1 {ce2.mean():+.3f} [{c2[0]:+.3f}, {c2[1]:+.3f}]")
        pd.DataFrame({"entry": se, "B1": sb}).to_parquet(f"data/processed/long{STUDY}{'_' + VEHICLE if VEHICLE else ''}_test_daily_{fill}.parquet")


if __name__ == "__main__":
    {"build": build, "train": train, "tune": tune, "test": test}[sys.argv[1]]()
