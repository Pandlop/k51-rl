"""Record exactly what will be tested (hashes + timestamp) before any test day is evaluated."""
import glob, hashlib, json, subprocess, time
from src.features import FEATURES


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


files = sorted(glob.glob("models/ra_fold*_seed*.pt") + glob.glob("models/entry_choice_*.json")
               + glob.glob("models/entry/preds_fold*.parquet")
               + ["models/margins_ens.json", "models/vehicle.json", "data/processed/folds.json",
                  "data/processed/move_pred.parquet", "src/env.py", "src/features.py", "src/engine.py", "src/options_leg.py",
                  "src/levels.py", "src/entry_model.py", "src/move_model.py", "src/dqn.py"])
choices = {p: json.load(open(p)) for p in glob.glob("models/entry_choice_*.json")}
freeze = {
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "policies": {
        "R-A (DQN)": "mean-Q ensemble of 5 seeds per fold, entry margin per fold (models/margins_ens.json)",
        **{f"Entry model: {k.split('entry_choice_')[1][:-5]}": v for k, v in sorted(choices.items())},
        "official": {"primary (realistic)": "entry_choice_option_quotes_dte7_first_itm_askbid",
                     "execution sensitivity (official mid)": "entry_choice_option_quotes_dte7_first_itm_mid",
                     "ablations (reported, not selected)": ["..._mid_down0.1", "..._mid_down0.25", "..._mid_quad0.1"]},
        "Entry model, mid, post hoc": {"kappa": 1.0, "m": 0.0, "gate": "all", "targets": "all",
                                        "why": "only config positive in all 5 validation folds; chosen AFTER "
                                               "seeing the tune table, so reported as exploratory"},
    },
    "features": FEATURES,
    "sha256": {f: sha(f) for f in files},
}
json.dump(freeze, open("models/freeze.json", "w"), indent=1, default=str)
print(f"frozen {len(files)} files at {freeze['frozen_at']}")
