"""MLP on scaled node features only (no graph, so cost = 0), over 5 seeds.

Example:
    python src/run_mlp.py --scaling standard
"""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import load_mgtab, scale_features
from evaluate import METRICS, RESULTS_CSV, evaluate, save_result, summarize
from models import MLP
from run_gnn import BATCH_SIZE, LR, WEIGHT_DECAY, add_hparam_args, hparams
from splits import SEEDS, get_split
from train import fit


@torch.no_grad()
def predict(model, x):
    """Predict a label for every row of x.

    Args:
        model: Trained MLP.
        x: Feature matrix of shape [N, 788].

    Returns:
        Numpy array of N predicted labels (0 = human, 1 = bot).
    """
    model.eval()
    return model(x).argmax(dim=1).numpy()


def run_one(x, y, seed, scaling, lr=LR, weight_decay=WEIGHT_DECAY, hidden=128, dropout=0.3,
            num_layers=2, test=True, preds=None):
    """Train on one split with early stopping on val F1, then evaluate on test.

    Args:
        x: Feature matrix of all accounts, shape [N, 788].
        y: Bot labels of all accounts, shape [N].
        seed: Seed for the split and the weight initialization.
        scaling: Feature scaling, one of data.SCALINGS, fitted on train rows.
        lr: Adam learning rate.
        weight_decay: Adam weight decay.
        hidden: Hidden dimension.
        dropout: Dropout probability.
        num_layers: Number of hidden Linear layers.
        test: If False, skip the test set and return validation metrics only.
        preds: Optional list; the per-account test predictions of this run are
            appended to it as a DataFrame.

    Returns:
        Dict of test metrics (see evaluate.METRICS) and the same metrics on
        validation prefixed with "val_". With test=False, only the "val_" ones.
    """
    torch.manual_seed(seed)
    train_idx, val_idx, test_idx = get_split(x.size(0), seed)
    x = scale_features(x, train_idx, scaling)

    train_loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                              batch_size=BATCH_SIZE, shuffle=True)
    model = MLP(hidden=hidden, dropout=dropout, num_layers=num_layers)

    def train_epoch(optimizer):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()

    epoch, best_f1 = fit(
        model, train_epoch,
        lambda: evaluate(y[val_idx].numpy(), predict(model, x[val_idx]))["f1"],
        lr, weight_decay)
    val = {f"val_{m}": v for m, v in evaluate(y[val_idx].numpy(), predict(model, x[val_idx])).items()}
    if not test:
        return val

    y_pred = predict(model, x[test_idx])
    metrics = evaluate(y[test_idx].numpy(), y_pred)
    if preds is not None:
        preds.append(pd.DataFrame({"seed": seed, "node": test_idx.numpy(),
                                   "y_true": y[test_idx].numpy(), "y_pred": y_pred}))
    metrics.update(val)
    print(f"seed {seed}: stopped at epoch {epoch} (best val F1 {best_f1:.4f})  "
          + "  ".join(f"{m}={metrics[m]:.4f}" for m in METRICS), flush=True)
    return metrics


MODEL_NAMES = {"standard": "MLP", "text-minmax": "MLP (text minmax)"}


def main():
    """Parse arguments, run every seed, and save the mean and std as one row."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling", choices=list(MODEL_NAMES), default="standard")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", default=RESULTS_CSV)
    parser.add_argument("--save-preds", help="csv for per-node test predictions")
    add_hparam_args(parser)
    args = parser.parse_args()

    data = load_mgtab(add_reverse=False)  # edges are not used
    preds = []
    per_seed = [run_one(data.x, data.y, seed, args.scaling, preds=preds,
                        **hparams(args, "mlp"))
                for seed in args.seeds]

    summary = summarize(per_seed)
    summary["avg_cost"] = (0.0, 0.0)
    print("\nmean ± std: " + "  ".join(
        f"{m}={summary[m][0]:.4f}±{summary[m][1]:.4f}" for m in METRICS))
    save_result(MODEL_NAMES[args.scaling], "k=0 (no graph)", summary, len(args.seeds),
                args.out)
    if args.save_preds:
        pd.concat(preds).to_csv(args.save_preds, index=False)


if __name__ == "__main__":
    main()
