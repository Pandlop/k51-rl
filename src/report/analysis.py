"""Numbers and figures for the report (no torch needed; reads saved predictions).

  fig_dqn_curves.pdf      R-A (offline DDQN, short study): TD loss and validation R/day vs step, 5 folds x 5 seeds
  fig_val_test.pdf        long study: validation vs test R/day for every grid setting (winner's curse)
  fig_cum_test.pdf        long study: cumulative test R, entry model vs B1 vs B0, both fills
  fig_b1_failure.pdf      B1 per-trade R vs random entries, by time of day and by prior move
  report_numbers.json     every number quoted in the report
Usage: python3 -m src.report.analysis   (from the repo root)
"""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.long.policy import KAPPAS, MARGINS, REWARDS, simulate, pick_entry
from src.stats import circular_block_ci as block_ci

OUT = "report/figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "lines.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C = {"entry": "#2a6fdb", "B1": "#d1495b", "B0": "#555555", "rand": "#aaaaaa"}
N = {}

FILLS = ("askbid", "mid")
folds = json.load(open("data/processed/long_folds.json"))
D = lambda xs: [pd.Timestamp(x).date() for x in xs]


# 1. DQN learning curves (first study)
H = []
for f in sorted(glob.glob("models/ra_fold*_seed*_hist.csv")):
    h = pd.read_csv(f); fo, se = os.path.basename(f).split("_")[1:3]
    h["fold"], h["seed"] = int(fo[4:]), int(se[4:]); H.append(h)
H = pd.concat(H)
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.55))
for fo, g in H.groupby("fold"):
    s = g.groupby("step")
    for a, col in zip(ax, ["loss", "val"]):
        mu, sd = s[col].mean(), s[col].std()
        a.plot(mu.index / 1e3, mu, label=f"fold {fo}"); a.fill_between(mu.index / 1e3, mu - sd, mu + sd, alpha=.15)
ax[0].set(xlabel="gradient steps (k)", ylabel="Huber loss", title="TD loss")
ax[1].axhline(0, c="k", lw=.6); ax[1].set(xlabel="gradient steps (k)", ylabel="R / day", title="greedy validation R/day")
ax[1].legend(fontsize=4.8, frameon=False, ncol=2)
fig.savefig(f"{OUT}/fig_dqn_curves.pdf"); plt.close(fig)
last = H[H.step == H.step.max()]
N["dqn"] = {"runs": int(H.groupby(["fold", "seed"]).ngroups), "steps": int(H.step.max()),
            "loss_first": float(H[H.step == H.step.min()].loss.mean()), "loss_last": float(last.loss.mean()),
            "loss_last_halfchange": float((H[H.step >= H.step.max() / 2].groupby(["fold", "seed"]).loss.agg(lambda v: v.iloc[-1] / v.iloc[0] - 1)).mean()),
            "val_first": float(H[H.step == H.step.min()].val.mean()), "val_last": float(last.val.mean()),
            "val_best": float(H.groupby(["fold", "seed"]).val.max().mean())}

# 2. every grid setting: validation vs test (long study and 2b)
rows = []
for study, md in [("long", "models/long"), ("long2b", "models/long2b")]:
    for fill in FILLS:
        R = f"R_{fill}"
        for rw in REWARDS:
            P = {f["fold"]: pd.read_parquet(f"{md}/preds_fold{f['fold']}_{fill}_{rw}.parquet") for f in folds}
            for kappa in KAPPAS:
                for m in MARGINS:
                    v, t, nv, nt = [], [], 0, 0
                    for f in folds:
                        s, k = simulate(P[f["fold"]], D(f["val"]), R, pick_entry(kappa, m)); v.append(s); nv += k
                        s, k = simulate(P[f["fold"]], D(f["test"]), R, pick_entry(kappa, m)); t.append(s); nt += k
                    v, t = pd.concat(v), pd.concat(t)
                    rows.append({"study": study, "fill": fill, "reward": rw, "kappa": kappa, "m": m,
                                 "val": v.mean(), "test": t.mean(), "val_tpd": nv / len(v), "test_tpd": nt / len(t)})
G = pd.DataFrame(rows)
G.to_csv(f"{OUT}/grid_val_test.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.75), sharey=True)
for a, fill in zip(ax, FILLS):
    for study, mk in [("long", "o"), ("long2b", "^")]:
        g = G[(G.study == study) & (G.fill == fill)]
        a.scatter(g.val, g.test, s=7, marker=mk, alpha=.8, label={"long": "K51", "long2b": "K51 + extra"}[study])
        best = g.loc[g.val.idxmax()]
        a.scatter([best.val], [best.test], s=30, facecolors="none", linewidths=0.6, edgecolors="k")
    lim = [min(G.val.min(), G.test.min()) - .02, max(G.val.max(), G.test.max()) + .02]
    a.plot(lim, lim, "k--", lw=.6); a.axhline(0, c="k", lw=.4); a.axvline(0, c="k", lw=.4)
    a.set(xlabel="validation R/day", title=f"{fill} fills")
ax[0].set_ylabel("test R / day"); ax[0].legend(fontsize=4.8, frameon=False)
fig.savefig(f"{OUT}/fig_val_test.pdf"); plt.close(fig)
N["grid"] = {f"{s}_{fl}": {"corr_val_test": float(np.corrcoef(g.val, g.test)[0, 1]),
                           "best_val": float(g.val.max()), "test_of_best": float(g.loc[g.val.idxmax()].test),
                           "test_mean_all": float(g.test.mean()), "test_max_all": float(g.test.max()),
                           "n_test_pos": int((g.test > 0).sum())}
             for (s, fl), g in G.groupby(["study", "fill"])}

# 3. cumulative test R and random-entry baseline (B4)
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.6), sharey=False)
for a, fill in zip(ax, FILLS):
    d = pd.read_parquet(f"data/processed/long_test_daily_{fill}.parquet")
    d.index = pd.to_datetime(d.index)
    a.plot(d.index, d.entry.cumsum(), c=C["entry"], label="entry model")
    a.plot(d.index, d.B1.cumsum(), c=C["B1"], label="B1")
    a.axhline(0, c=C["B0"], lw=.8, label="B0")
    a.set(title=f"{fill} fills", ylabel="cumulative R" if fill == "askbid" else None)
    a.tick_params(axis="x", rotation=35, labelsize=5)
ax[0].legend(fontsize=4.8, frameon=False)
fig.savefig(f"{OUT}/fig_cum_test.pdf"); plt.close(fig)

# B4: random entries at B1's trade rate (side random, 1-ATR target), 200 draws over the 300 test days
rng = np.random.default_rng(7)
B4 = {}
for fill in FILLS:
    R = f"R_{fill}"
    P = pd.concat([pd.read_parquet(f"models/long/preds_fold{f['fold']}_{fill}_R.parquet").pipe(lambda p: p[p.day.isin(set(D(f["test"])))]) for f in folds])
    P = P[P.tkey == "1.0"]
    b1 = pd.read_parquet(f"data/processed/long_test_daily_{fill}.parquet")
    rate = 3.61 if fill == "askbid" else 3.82
    slots = P[["slot", "day"]].drop_duplicates()
    per_day = slots.groupby("day").size().mean()
    res = []
    for _ in range(200):
        pick = slots[rng.random(len(slots)) < rate / per_day * 1.15]       # extra to offset overlap skips
        pick = pick.assign(side=rng.choice([-1, 1], len(pick)))
        cand = P.merge(pick[["slot", "side"]], on=["slot", "side"])
        s, n = simulate(cand, sorted(P.day.unique()), R, lambda p: p)
        res.append((s.mean(), n / len(s), s.mean() / max(n / len(s), 1e-9)))
    r = np.array(res)
    B4[fill] = {"R_day_mean": float(r[:, 0].mean()), "R_day_p2.5": float(np.percentile(r[:, 0], 2.5)),
                "R_day_p97.5": float(np.percentile(r[:, 0], 97.5)), "trades_day": float(r[:, 1].mean()),
                "R_trade": float(r[:, 2].mean())}
N["B4_random"] = B4

for study in ("long", "long2b"):
    for fill in FILLS:
        d = pd.read_parquet(f"data/processed/{study}_test_daily_{fill}.parquet")
        N[f"test_{study}_{fill}"] = {"entry": float(d.entry.mean()), "entry_ci": block_ci(d.entry), "B1": float(d.B1.mean()),
                                     "B1_ci": block_ci(d.B1), "diff": float((d.entry - d.B1).mean()),
                                     "diff_ci": block_ci(d.entry - d.B1), "days": len(d),
                                     "entry_sharpe_ann": float(d.entry.mean() / (d.entry.std() + 1e-12) * np.sqrt(252))}

# 4. failure modes: B1 trades vs random, by time of day and prior move
gx = pd.read_parquet("data/processed/long_grid_x.parquet")[["slot", "mins", "day_ret_atr", "z_val1", "sideK"]]
oc = pd.read_parquet("data/processed/long_outcomes.parquet")
oc = oc[(oc.tkey == "1.0")].merge(gx, on="slot")
test_days = set(d for f in folds for d in D(f["test"]))
oc = oc[oc.day.isin(test_days)]
grid_start = pd.read_parquet("data/processed/long_grid.parquet")[["slot", "start"]]
oc = oc.merge(grid_start, on="slot")
b1 = oc[oc.start & (oc.side == oc.sideK)]
oc["with_move"] = np.sign(oc.day_ret_atr) == oc.side
b1 = b1.assign(with_move=np.sign(b1.day_ret_atr) == b1.side)
oc["hour"] = (oc.mins // 60).clip(upper=5); b1 = b1.assign(hour=(b1.mins // 60).clip(upper=5))
oc["mv"] = pd.cut(oc.side * oc.day_ret_atr, [-99, -2, -.5, .5, 2, 99]); b1 = b1.assign(mv=pd.cut(b1.side * b1.day_ret_atr, [-99, -2, -.5, .5, 2, 99]))
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.7), sharey=True)
for a, key, lab in [(ax[0], "hour", "hours after 09:30"), (ax[1], "mv", "prior move in trade direction (ATR)")]:
    r = oc.groupby(key, observed=True).R_mid.mean(); s = b1.groupby(key, observed=True).R_mid.mean(); n = b1.groupby(key, observed=True).size()
    x = np.arange(len(r))
    a.bar(x - .2, r.values, .4, color=C["rand"], label="random entry")
    a.bar(x + .2, s.reindex(r.index).values, .4, color=C["B1"], label="B1 (green start)")
    a.set_xticks(x); a.set_xticklabels([str(i) if key == "hour" else ["<-2", "-2..-.5", "±.5", ".5..2", ">2"][j] for j, i in enumerate(r.index)], fontsize=4.8)
    a.axhline(0, c="k", lw=.5); a.set_xlabel(lab)
ax[0].set_ylabel("mean R / trade (mid)"); ax[0].legend(fontsize=4.8, frameon=False)
fig.savefig(f"{OUT}/fig_b1_failure.pdf"); plt.close(fig)
N["b1_failure"] = {"rand_R_mid": float(oc.R_mid.mean()), "b1_R_mid": float(b1.R_mid.mean()),
                   "rand_R_ask": float(oc.R_askbid.mean()), "b1_R_ask": float(b1.R_askbid.mean()),
                   "b1_n": int(len(b1)), "b1_share_with_move": float(b1.with_move.mean()),
                   "rand_share_with_move": float(oc.with_move.mean()),
                   "b1_mean_move_in_dir": float((b1.side * b1.day_ret_atr).mean()),
                   "b1_R_mid_with_move": float(b1[b1.with_move].R_mid.mean()),
                   "b1_R_mid_against_move": float(b1[~b1.with_move].R_mid.mean()),
                   "by_hour_b1": b1.groupby("hour").R_mid.mean().round(3).to_dict(),
                   "by_hour_rand": oc.groupby("hour").R_mid.mean().round(3).to_dict()}

# entry model at ask/bid: how often does it trade, and when the mid model loses, where?
N["entry_trade_counts"] = {fill: float(G[(G.study == "long") & (G.fill == fill)].test_tpd.min()) for fill in FILLS}
json.dump(N, open(f"{OUT}/report_numbers.json", "w"), indent=1, default=str)
print(json.dumps(N, indent=1, default=str))
