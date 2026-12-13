"""Pessimistic bracket-only entry model (short study).

Every trade runs to its bracket (target, 1xATR stop, 40-min limit, forced close). An ensemble of K networks
predicts the net R of each candidate (side x target: 0.5-2.5 ATR or the T2/T3 levels); the policy enters the
candidate with the highest mean - kappa*std if that beats skip by a margin m, one position at a time.

Usage (in order):
  python3 -m src.entry_model build     # simulate every candidate trade once (slow, parallel)
  python3 -m src.entry_model train     # per fold: 10-member ensemble on training days
  python3 -m src.entry_model tune      # pre-registered grid on validation days only -> models/entry_choice.json
  python3 -m src.entry_model test      # run once, after freezing the choice
"""
import csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.engine import simulate_trade
from src.options_leg import DayQuotes, option_trade
from src.features import FEATURES

MULTS = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5]
K = 10
VEH = json.load(open("models/vehicle.json")) if os.path.exists("models/vehicle.json") else \
      {"src": "option_quotes", "mode": "first_itm", "fill": "askbid"}
VEH = {**VEH, **{k: os.environ[k.upper()] for k in ("src", "mode", "fill") if os.environ.get(k.upper())}}
TAG = f"{VEH['src']}_{VEH['mode']}_{VEH['fill']}"
OUTC = f"data/processed/entry_outcomes_{TAG}.parquet"
# training target only (policies are evaluated in net R): R, downX = R - X*min(R,0)^2, quadX = R - X*R^2
RW = os.environ.get("REWARD", "R")
MTAG = TAG if RW == "R" else f"{TAG}_{RW}"


def shape(y):
    if RW.startswith("down"):
        return y - float(RW[4:]) * np.minimum(y, 0) ** 2
    if RW.startswith("quad"):
        return y - float(RW[4:]) * y ** 2
    return y


G = BARS = CLOSES = None


def candidates(r, s):
    """(target key, $ distance) for one side at one decision: ATR multiples plus the T2/T3 levels."""
    cands = [(f"{m}", m * r.atr) for m in MULTS]
    for key in ("T2", "T3"):
        v = getattr(r, f"{key}{s}")
        if pd.notna(v):
            cands.append((key, v))
    return cands


def _init():
    global G, BARS, CLOSES
    from src.baselines import load
    G, BARS, CLOSES = load(window=True)


def _day(day):
    dq = DayQuotes.load(day, VEH["src"])
    out = []
    for r in G[G.day == day].itertuples():
        for side, s in [(1, "L"), (-1, "S")]:
            for tkey, dist in candidates(r, s):
                tr = simulate_trade(BARS[day], r.recv, side, dist, r.atr, CLOSES[day])
                if tr is None:
                    continue
                o = option_trade(tr, dq, side, r.atr, mode=VEH["mode"], fill=VEH["fill"])
                out.append({"slot": r.slot, "day": day, "side": side, "tkey": tkey,
                            "dist_atr": dist / r.atr, "tradeable": o["tradeable"],
                            "R": o.get("R", np.nan), "exit_instant": tr["exit_instant"],
                            "reason": tr["reason"]})
    return out


def build():
    _init()
    days = sorted(G.day.unique())
    t0 = time.time()
    with Pool(max(2, os.cpu_count() - 1), initializer=_init) as pool:
        res = pool.map(_day, days)
    df = pd.DataFrame([x for d in res for x in d])
    df.to_parquet(OUTC, index=False)
    print(f"{len(df):,} candidate trades for vehicle {TAG} in {time.time() - t0:.0f}s")
    print(df[df.tradeable].groupby("tkey").R.agg(["count", "mean"]).round(3).to_string())


def design(fold, g):
    oc = pd.read_parquet(OUTC)
    oc = oc[oc.tradeable].copy()
    mp = pd.read_parquet("data/processed/move_pred.parquet")
    mp = mp[mp.fold == fold][["slot", "pred_move"]]
    st = g[["slot", "start", "recv"] + FEATURES + ["spr_L", "prem_L", "spr_S", "prem_S"]].merge(mp, on="slot", how="left")
    d = oc.merge(st, on="slot", how="inner")
    d["spr"] = np.where(d.side == 1, d.spr_L, d.spr_S)
    d["prem"] = np.where(d.side == 1, d.prem_L, d.prem_S)
    d["is_T2"], d["is_T3"] = (d.tkey == "T2").astype(float), (d.tkey == "T3").astype(float)
    cols = FEATURES + ["spr", "prem", "pred_move", "side", "dist_atr", "is_T2", "is_T3"]
    d[cols] = d[cols].astype(float).fillna(0.0)
    return d, cols


class Net(nn.Module):
    def __init__(self, n, h=64, p=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Dropout(p),
                               nn.Linear(h, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def train_member(X, y, seed, epochs=15, bs=1024):
    torch.manual_seed(seed)
    net = Net(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(len(yt))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            loss = nn.functional.huber_loss(net(Xt[b]), yt[b], delta=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def train():
    from src.baselines import load
    g, _, _ = load(window=True)
    folds = json.load(open("data/processed/folds.json"))
    os.makedirs("models/entry", exist_ok=True)
    for f in folds:
        d, cols = design(f["fold"], g)
        tr_days = sorted(set(pd.to_datetime(f["train"]).date))
        ev_days = set(pd.to_datetime(f["val"] + f["test"]).date)
        dtr = d[d.day.isin(set(tr_days))]
        mu, sd = dtr[cols].mean().values, dtr[cols].std().values + 1e-6
        dev = d[d.day.isin(ev_days)].copy()
        Xev = torch.as_tensor((dev[cols].values - mu) / sd, dtype=torch.float32)
        preds = []
        for k in range(K):
            rng = np.random.default_rng(100 + k)
            boot = set(rng.choice(tr_days, size=len(tr_days), replace=True))   # bag by day
            db = dtr[dtr.day.isin(boot)]
            net = train_member((db[cols].values - mu) / sd, shape(db.R.values), seed=k)
            with torch.no_grad():
                preds.append(net(Xev).numpy())
        P = np.stack(preds)
        dev["q_mean"], dev["q_std"] = P.mean(0), P.std(0)
        keep = ["slot", "day", "side", "tkey", "dist_atr", "R", "exit_instant", "start", "recv", "pred_move",
                "q_mean", "q_std"]
        dev[keep].to_parquet(f"models/entry/preds_fold{f['fold']}_{MTAG}.parquet", index=False)
        print(f"fold {f['fold']}: trained {K} members on {len(dtr):,} candidate trades "
              f"({len(tr_days)} days); predicted {len(dev):,} validation/test candidates")


def run(p, days, kappa, m, gate, tset, thr=None):
    """One position at a time over `days`. Returns (daily R series, number of trades, scores taken).
    thr: confidence sizing -- full size (1R) if the trade's LCB >= thr, else half size (0.5R)."""
    p = p[p.day.isin(set(days))]
    if tset == "3":
        p = p[p.tkey.isin(["1.0", "T2", "T3"])]
    elif tset == "move":
        tgt = (0.6 * p.pred_move).clip(0.5, 2.5)
        near = np.array(MULTS)[np.abs(np.array(MULTS)[None, :] - tgt.values[:, None]).argmin(1)]
        p = p[(p.tkey.isin(["T2", "T3"])) | (p.tkey == pd.Series(near, index=p.index).astype(str))]
    if gate == "green":
        p = p[p.start]
    p = p.assign(lcb=p.q_mean - kappa * p.q_std)
    best = p.loc[p.groupby("slot").lcb.idxmax()].sort_values("recv")
    best = best[best.lcb > m]
    daily, n, taken = {d: 0.0 for d in days}, 0, []
    for day, rows in best.groupby("day"):
        busy = None
        for r in rows.itertuples():
            if busy is not None and r.recv < busy:
                continue
            w = 1.0 if (thr is None or r.lcb >= thr) else 0.5
            daily[day] += w * r.R; n += 1; busy = r.exit_instant; taken.append(r.lcb)
    return pd.Series(daily), n, taken


def conf_threshold(p, val_days, cfg):
    """Confidence-sizing threshold for one fold: median score of the trades the policy takes on
    that fold's validation days (never test days)."""
    _, _, taken = run(p, val_days, *cfg)
    return float(np.median(taken)) if taken else None


def stats(sr):
    sh = sr.mean() / sr.std() * np.sqrt(252) if sr.std() > 0 else 0.0
    cum = sr.cumsum()
    return sh, float((cum.cummax() - cum).max())


GRID = [(k, m, g, t) for k in (0.0, 0.5, 1.0, 2.0) for m in (0.0, 0.065, 0.13, 0.2)
        for g in ("all", "green") for t in ("3", "all", "move")]


def tune():
    folds = json.load(open("data/processed/folds.json"))
    P = {f["fold"]: pd.read_parquet(f"models/entry/preds_fold{f['fold']}_{MTAG}.parquet") for f in folds}
    res = []
    for cfg in GRID:
        per, ser, ntr = [], [], 0
        for f in folds:
            va = [pd.Timestamp(x).date() for x in f["val"]]
            s, n, _ = run(P[f["fold"]], va, *cfg)
            per.append(s.mean()); ser.append(s); ntr += n
        allv = pd.concat(ser)
        sh, dd = stats(allv)
        res.append({"kappa": cfg[0], "m": cfg[1], "gate": cfg[2], "targets": cfg[3],
                    "val_R_day": allv.mean(), "sharpe": sh, "maxdd": dd, "trades_day": ntr / len(allv),
                    "folds_pos": int(sum(x > 0 for x in per)), **{f"f{i+1}": v for i, v in enumerate(per)}})
    r = pd.DataFrame(res).sort_values("val_R_day", ascending=False)
    with open("ledger.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        for x in r.itertuples():
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), "all", f"entry_{MTAG}", "kappa", x.kappa, "m", x.m,
                        "gate", x.gate, x.targets, round(x.val_R_day, 4)])
    pd.set_option("display.width", 200)
    print(f"model {MTAG}: {len(GRID)} configs on {len(allv)} validation days (5 folds x 10)")
    print(r.head(15).round(3).to_string(index=False))
    best = r.iloc[0]
    cfg = (best.kappa, best.m, best.gate, best.targets)
    sized = []
    for f in folds:
        va = [pd.Timestamp(x).date() for x in f["val"]]
        thr = conf_threshold(P[f["fold"]], va, cfg)
        sized.append(run(P[f["fold"]], va, *cfg, thr=thr)[0])
    sz = pd.concat(sized)
    print(f"\nchosen config with confidence sizing on validation (in-sample threshold, optimistic): "
          f"{sz.mean():+.3f} R/day, Sharpe {stats(sz)[0]:.2f}")
    choice = {"vehicle": VEH, "kappa": float(best.kappa), "m": float(best.m), "gate": best.gate,
              "targets": best.targets, "val_R_day": float(best.val_R_day), "n_configs": len(GRID)}
    json.dump(choice, open(f"models/entry_choice_{MTAG}.json", "w"), indent=1)
    print("\nchoice:", choice)


def test():
    """Run once per frozen configuration. Optional args: kappa m gate targets (to test a second,
    explicitly labeled configuration instead of the validation-chosen one)."""
    from src.baselines import daily, block_ci
    folds = json.load(open("data/processed/folds.json"))
    ch = json.load(open(f"models/entry_choice_{MTAG}.json"))
    if len(sys.argv) == 6:
        ch = {**ch, "kappa": float(sys.argv[2]), "m": float(sys.argv[3]), "gate": sys.argv[4],
              "targets": sys.argv[5], "label": "explicit override (post hoc)"}
    print("testing:", {k: ch[k] for k in ("kappa", "m", "gate", "targets")}, ch.get("label", "validation choice"))
    # for mid fills: also price the same decisions at partial spread capture (f=0 mid ... f=1 ask/bid)
    ab_path = OUTC.replace("_mid.parquet", "_askbid.parquet")
    ab = pd.read_parquet(ab_path)[["slot", "side", "tkey", "R"]].rename(columns={"R": "R_ab"}) \
        if VEH["fill"] == "mid" and os.path.exists(ab_path) else None
    F = [0.0, 0.25, 0.5, 0.75, 1.0] if ab is not None else [0.0]
    ser = {f: [] for f in F}
    ser_conf = []
    ntr = 0
    for fo in folds:
        te = [pd.Timestamp(x).date() for x in fo["test"]]
        p = pd.read_parquet(f"models/entry/preds_fold{fo['fold']}_{MTAG}.parquet")
        if ab is not None:
            p = p.merge(ab, on=["slot", "side", "tkey"], how="left")
            p["R_ab"] = p.R_ab.fillna(p.R)
        for f in F:
            pf = p.assign(R=p.R - f * (p.R - p.R_ab)) if ab is not None else p
            cfg = (ch["kappa"], ch["m"], ch["gate"], ch["targets"])
            s, n, _ = run(pf, te, *cfg)
            if f == 0.0:
                va = [pd.Timestamp(x).date() for x in fo["val"]]
                thr = conf_threshold(p, va, cfg)
                sc, _, _ = run(pf, te, *cfg, thr=thr)
                ser_conf.append(sc)
            ser[f].append(s)
            if f == 0.0:
                ntr += n
                print(f"fold {fo['fold']}: {s.mean():+.3f} R/day, {n/len(te):.2f} trades/day")
    s = pd.concat(ser[0.0]).sort_index()
    base = pd.read_parquet("data/processed/baseline_test_trades.parquet")
    b1 = daily(base[base.baseline == "B1"], list(s.index))
    ci, cid = block_ci(s.values), block_ci((s - b1).values)
    print(f"\nTEST ({len(s)} days): entry model {s.mean():+.3f} R/day  CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  "
          f"{ntr/len(s):.2f} trades/day, sd {s.std():.3f} R/day")
    print(f"  minus B1: {(s - b1).mean():+.3f} R/day  CI [{cid[0]:+.3f}, {cid[1]:+.3f}]")
    sh, dd = stats(s)
    print(f"  annualized Sharpe of daily R {sh:.2f}, max drawdown {dd:.2f} R")
    scf = pd.concat(ser_conf).sort_index()
    cc = block_ci(scf.values)
    print(f"  with confidence sizing (1R / 0.5R, threshold = validation median): {scf.mean():+.3f} R/day  "
          f"CI [{cc[0]:+.3f}, {cc[1]:+.3f}]  Sharpe {stats(scf)[0]:.2f}")
    if ab is not None:
        print("\n  execution quality (share of the half-spread paid on each side; 0 = mid, 1 = ask/bid):")
        for f in F:
            sf = pd.concat(ser[f]).sort_index()
            c = block_ci(sf.values)
            print(f"    f={f:.2f}: {sf.mean():+.3f} R/day  CI [{c[0]:+.3f}, {c[1]:+.3f}]")
    tag = MTAG + ("_override" if len(sys.argv) == 6 else "")
    s.to_frame("entry").to_parquet(f"data/processed/test_daily_entry_{tag}.parquet")


if __name__ == "__main__":
    {"build": build, "train": train, "tune": tune, "test": test}[sys.argv[1]]()
