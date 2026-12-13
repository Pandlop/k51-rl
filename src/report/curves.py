"""Learning curves for the long-study entry model (convergence and stability).

Retrains exactly the frozen configuration (same data, bootstrap days, seeds, architecture, 15 epochs)
but evaluates after every epoch:
  train loss, validation loss (Huber)       per member, then mean +- std over the 10 members
  validation IC                             Spearman(q_mean, realised R) over validation candidates
  policy entropy                            entropy of the greedy action distribution over validation slots
                                            (17 actions: skip + 2 sides x 8 targets), in bits
  trade rate and validation R/day           at the frozen kappa, margin
Writes report/figs/curves_<fill>.csv and report/figs/fig_entry_curves.pdf.
Usage: python3 -m src.report.curves      (about 5-15 min on a laptop CPU)
"""
import json, os
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.long.entry_long import design, shape, COLS, OUTC, K
from src.long.policy import simulate, pick_entry
from src.entry_model import Net

EPOCHS, BS = 15, 1024
OUT = "report/figs"


def entropy_bits(p, kappa, m):
    p = p.assign(lcb=p.q_mean - kappa * p.q_std)
    b = p.loc[p.groupby("slot").lcb.idxmax()]
    act = np.where(b.lcb > m, b.side.astype(str) + "_" + b.tkey.astype(str), "skip")
    f = pd.Series(act).value_counts(normalize=True).values
    return float(-(f * np.log2(f)).sum())


def run(fill, choice, folds, d):
    rw, kappa, m = choice["reward"], choice["kappa"], choice["m"]
    rows = []
    for f in folds:
        tr_days = sorted(set(pd.to_datetime(f["train"]).date))
        va_days = sorted(set(pd.to_datetime(f["val"]).date))
        dtr, dva = d[d.day.isin(set(tr_days))], d[d.day.isin(set(va_days))].copy()
        mu, sd = dtr[COLS].mean().values, dtr[COLS].std().values + 1e-6
        Xva = torch.as_tensor((dva[COLS].values - mu) / sd, dtype=torch.float32)
        yva = torch.as_tensor(shape(dva[f"R_{fill}"].values, rw), dtype=torch.float32)
        members = []
        for k in range(K):                                   # same bootstrap + seed as entry_long.train
            rng = np.random.default_rng(100 + k)
            boot = set(rng.choice(tr_days, size=len(tr_days), replace=True))
            db = dtr[dtr.day.isin(boot)]
            torch.manual_seed(k)
            net = Net(len(COLS))
            members.append({"net": net, "opt": torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4),
                            "X": torch.as_tensor((db[COLS].values - mu) / sd, dtype=torch.float32),
                            "y": torch.as_tensor(shape(db[f"R_{fill}"].values, rw), dtype=torch.float32),
                            "rng": np.random.default_rng(k)})
        for ep in range(EPOCHS + 1):
            tl, vl, P = [], [], []
            for mb in members:
                net = mb["net"]
                if ep > 0:                                   # epoch 0 = untrained network
                    net.train(); perm = mb["rng"].permutation(len(mb["y"])); s = 0.0
                    for i in range(0, len(perm), BS):
                        b = perm[i:i + BS]
                        loss = nn.functional.huber_loss(net(mb["X"][b]), mb["y"][b], delta=1.0)
                        mb["opt"].zero_grad(); loss.backward(); mb["opt"].step(); s += loss.item() * len(b)
                    tl.append(s / len(perm))
                net.eval()
                with torch.no_grad():
                    q = net(Xva); P.append(q.numpy())
                    vl.append(nn.functional.huber_loss(q, yva, delta=1.0).item())
            P = np.stack(P)
            pv = dva[["slot", "day", "side", "tkey", "exit_instant", "recv", f"R_{fill}"]].copy()
            pv["q_mean"], pv["q_std"] = P.mean(0), P.std(0)
            s, n = simulate(pv, va_days, f"R_{fill}", pick_entry(kappa, m))
            rows.append({"fill": fill, "fold": f["fold"], "epoch": ep,
                         "train_loss": np.mean(tl) if tl else np.nan, "train_loss_sd": np.std(tl) if tl else np.nan,
                         "val_loss": np.mean(vl), "val_loss_sd": np.std(vl),
                         "val_ic": spearmanr(pv.q_mean, pv[f"R_{fill}"]).correlation,
                         "entropy_bits": entropy_bits(pv, kappa, m), "trades_day": n / len(s), "val_R_day": s.mean()})
            r = rows[-1]
            print(f"[{fill}] fold {f['fold']} ep {ep:2d}  train {r['train_loss']:.4f}  val {r['val_loss']:.4f}  "
                  f"IC {r['val_ic']:+.3f}  H {r['entropy_bits']:.2f} bits  {r['trades_day']:.2f}/day  {r['val_R_day']:+.3f} R/day")
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    folds = json.load(open("data/processed/long_folds.json"))
    choice = json.load(open("models/long/choice.json"))
    d = design(pd.read_parquet("data/processed/long_grid.parquet"), pd.read_parquet(OUTC))
    res = pd.concat([run(fill, choice[fill], folds, d) for fill in ("askbid", "mid")])
    res.to_csv(f"{OUT}/curves.csv", index=False)

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 4, figsize=(7.0, 3.0), sharex=True)
    for i, fill in enumerate(("askbid", "mid")):
        g = res[res.fill == fill]
        for fo, h in g.groupby("fold"):
            ax[i, 0].plot(h.epoch, h.train_loss, lw=.9, label=f"fold {fo}")
            ax[i, 0].plot(h.epoch, h.val_loss, lw=.9, ls="--", c=ax[i, 0].lines[-1].get_color())
            ax[i, 1].plot(h.epoch, h.val_ic, lw=.9)
            ax[i, 2].plot(h.epoch, h.entropy_bits, lw=.9)
            ax[i, 3].plot(h.epoch, h.val_R_day, lw=.9)
        ax[i, 0].set_ylabel(f"{fill}\nHuber loss (— train, -- val)")
        ax[i, 1].axhline(0, c="k", lw=.4); ax[i, 3].axhline(0, c="k", lw=.4)
    for j, t in enumerate(["loss", "validation IC", "policy entropy (bits)", "validation R / day"]):
        ax[0, j].set_title(t); ax[1, j].set_xlabel("epoch")
    ax[0, 0].legend(fontsize=5, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_entry_curves.pdf", bbox_inches="tight")
    print("saved", f"{OUT}/fig_entry_curves.pdf")


if __name__ == "__main__":
    main()
