import pandas as pd, json

grid = pd.read_parquet("data/processed/grid_5min.parquet")
days = sorted(grid["date"].unique())
n_init, n_test, n_val, embargo = 41, 17, 10, 1

folds = []
for k in range(5):
    test_start = n_init + k * n_test
    test = days[test_start : test_start + n_test]
    train_all = days[: test_start - embargo]          # skip 1 day before test
    folds.append({
        "fold": k + 1,
        "train": [str(d) for d in train_all[:-n_val]],
        "val":   [str(d) for d in train_all[-n_val:]],
        "test":  [str(d) for d in test],
    })
    f = folds[-1]
    print(f"Fold {k+1}: train {len(f['train'])} days ({f['train'][0]}..{f['train'][-1]}) | "
          f"val {f['val'][0]}..{f['val'][-1]} | test {f['test'][0]}..{f['test'][-1]} | "
          f"test decision points: {grid[grid['date'].astype(str).isin(f['test'])].shape[0]}")

json.dump(folds, open("data/processed/folds.json", "w"), indent=1)