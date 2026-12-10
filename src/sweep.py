"""Small hyperparameter sweep, scored on the validation set only.

Each (config, seed) result is appended to results/sweep_<model>.csv as soon as it
finishes, and rows already in the file are skipped, so a stopped sweep can be
restarted with the same command.
"""
import argparse
import itertools
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import run_gnn
import run_mlp
from data import load_mgtab
from evaluate import evaluate
from splits import get_split

NN_GRID = {"lr": [1e-3, 3e-3], "hidden": [64, 128, 256], "dropout": [0.1, 0.3, 0.5]}
RF_GRID = {"n_estimators": [100, 300, 500], "max_depth": [None, 20],
           "min_samples_leaf": [1, 5]}


def configs(grid):
    """Yield every combination of a hyperparameter grid.

    Args:
        grid: Dict mapping each hyperparameter name to its candidate values.

    Yields:
        One dict per combination, mapping names to values.
    """
    for values in itertools.product(*grid.values()):
        yield dict(zip(grid, values))


def as_key(values):
    """Normalize a config's values so rows read back from the csv compare equal.

    Args:
        values: Hyperparameter values (and seed) of one run.

    Returns:
        Tuple of strings, with missing values as "None".
    """
    # the csv turns None into NaN and 20 into 20.0, so compare formatted numbers
    return tuple("None" if pd.isna(v) else f"{float(v):g}" for v in values)


def plain(v):
    """Convert a value read from the csv back to a plain Python value for printing.

    Args:
        v: A scalar from a pandas index.

    Returns:
        None for NaN, an int for whole floats, otherwise the value itself.
    """
    if pd.isna(v):
        return None
    v = v.item() if hasattr(v, "item") else v
    return int(v) if isinstance(v, float) and v.is_integer() else v


def run_rf(data, seed, **params):
    """Fit a random forest on one split and score it on validation.

    Args:
        data: MGTAB graph from `load_mgtab` (only x and y are used).
        seed: Seed for the split and the forest.
        **params: RandomForestClassifier hyperparameters.

    Returns:
        Dict of validation metrics, each prefixed with "val_".
    """
    train_idx, val_idx, _ = get_split(data.num_nodes, seed)
    x, y = data.x.numpy(), data.y.numpy()
    rf = RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    rf.fit(x[train_idx], y[train_idx])
    return {f"val_{m}": v for m, v in evaluate(y[val_idx], rf.predict(x[val_idx])).items()}


def main():
    """Run every missing (config, seed) of one model's grid, then print the ranking."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["relgnn", "mlp", "rf"], required=True)
    parser.add_argument("--budget", type=int, nargs=2, default=[2, 10], metavar=("K", "F"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--scaling", default="standard")
    args = parser.parse_args()

    out = f"results/sweep_{args.model}.csv"
    grid = RF_GRID if args.model == "rf" else NN_GRID
    cols = list(grid) + ["seed"]
    done = set()
    if os.path.exists(out):
        done = {as_key(row) for row in pd.read_csv(out)[cols].itertuples(index=False)}
    data = load_mgtab(add_reverse=args.model == "relgnn")

    for cfg in configs(grid):
        for seed in args.seeds:
            key = {**cfg, "seed": seed}
            if as_key(key.values()) in done:
                continue
            if args.model == "relgnn":
                k, f = args.budget
                res = run_gnn.run_one(data, k, f, seed, args.scaling, test=False, **cfg)
            elif args.model == "mlp":
                res = run_mlp.run_one(data.x, data.y, seed, args.scaling, test=False, **cfg)
            else:
                res = run_rf(data, seed, **cfg)
            row = pd.DataFrame([{**key, **res}])
            row.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            print(f"{key}  val_balanced_accuracy={res['val_balanced_accuracy']:.4f}", flush=True)

    df = pd.read_csv(out)
    summary = (df.groupby(list(grid), dropna=False)[["val_balanced_accuracy", "val_f1"]]
                 .agg(["mean", "std"]).sort_values(("val_balanced_accuracy", "mean"),
                                                   ascending=False))
    print(summary.to_string())
    print("\nbest:", {k: plain(v) for k, v in zip(grid, summary.index[0])})


if __name__ == "__main__":
    main()
