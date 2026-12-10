"""Random forest on node features only (no graph, so cost = 0), over 5 seeds."""
import argparse

from sklearn.ensemble import RandomForestClassifier

from data import load_mgtab
from evaluate import METRICS, RESULTS_CSV, evaluate, save_result, summarize
from splits import SEEDS, get_split


def main():
    """Train and test a random forest on every seed and save the mean and std as one row."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--out", default=RESULTS_CSV)
    args = parser.parse_args()

    data = load_mgtab(add_reverse=False)  # edges are not used
    x, y = data.x.numpy(), data.y.numpy()

    per_seed = []
    for seed in SEEDS:
        train, _, test = get_split(data.num_nodes, seed)
        rf = RandomForestClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                    min_samples_leaf=args.min_samples_leaf,
                                    random_state=seed, n_jobs=-1)
        rf.fit(x[train], y[train])
        metrics = evaluate(y[test], rf.predict(x[test]))
        per_seed.append(metrics)
        print(f"seed {seed}: " + "  ".join(f"{m}={metrics[m]:.4f}" for m in METRICS))

    summary = summarize(per_seed)
    summary["avg_cost"] = (0.0, 0.0)
    print("\nmean ± std: " + "  ".join(
        f"{m}={summary[m][0]:.4f}±{summary[m][1]:.4f}" for m in METRICS))
    save_result("RandomForest", "k=0 (no graph)", summary, len(SEEDS), args.out)


if __name__ == "__main__":
    main()
