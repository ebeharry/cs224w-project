"""Train and evaluate a relational GNN under each neighborhood budget.

For every budget (k hops, f neighbors per hop) and seed, a model is trained on
mini-batches sampled by NeighborLoader, early-stopped on validation F1, and then
tested one target account at a time so that the number of accounts fetched per
target can be recorded. Results are written to a shared table by evaluate.py.

Example:
    python src/run_gnn.py --model relgnn --scaling standard --budget 1 10
"""
import argparse
import copy
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from budget import BUDGETS, budget_name, fetch_cost, make_loader
from data import NUM_RELATIONS, SCALINGS, load_mgtab, scale_features
from evaluate import METRICS, RESULTS_CSV, evaluate, save_result, summarize
from models import RGT, BotRGCN, RelGNN
from splits import SEEDS, get_split
from train import fit

BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 5e-4
SCALING_SUFFIXES = {"none": "", "standard": " (scaled)",
                    "text-minmax": " (text minmax)"}
RGT_ARGS = SimpleNamespace(
    features_num=788, relation_select=list(range(NUM_RELATIONS)),
    hidden_dimension=128, out_channel=64, trans_head=4, semantic_head=4,
    dropout=0.5, out_dim=2)
MODEL_NAMES = {"relgnn": "RelGNN", "botrgcn": "BotRGCN", "rgt": "RGT"}

# Hyperparameters selected on validation by sweep.py and sweep.ipynb.
TUNED = {
    "relgnn": {"lr": 3e-3, "hidden": 128, "dropout": 0.5},
    "mlp": {"lr": 3e-3, "hidden": 128, "dropout": 0.5},
    "botrgcn": {"lr": 1e-3, "hidden": 128, "dropout": 0.5},
    "rgt": {"lr": 1e-3, "hidden": 128, "dropout": 0.3},
}


def add_hparam_args(parser):
    """Add the shared hyperparameter flags to an argument parser.

    The flags --lr, --hidden and --dropout default to None so that `hparams` can
    fill in the tuned value for the chosen model.

    Args:
        parser: The argparse.ArgumentParser to extend.
    """
    parser.add_argument("--lr", type=float, help="default: tuned value for the model")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--hidden", type=int, help="default: tuned value for the model")
    parser.add_argument("--dropout", type=float, help="default: tuned value for the model")
    parser.add_argument("--layers", type=int, default=2,
                        help="number of RGCNConv (or Linear) layers; RelGNN and MLP only")


def hparams(args, model_key):
    """Collect the hyperparameters for one model from parsed arguments.

    Args:
        args: Parsed arguments from a parser extended by `add_hparam_args`.
        model_key: Key into TUNED ("relgnn", "mlp", "botrgcn" or "rgt").

    Returns:
        Dict with lr, weight_decay, hidden, dropout and num_layers. Flags that
        were not given take the tuned value for `model_key`.
    """
    given = {"lr": args.lr, "hidden": args.hidden, "dropout": args.dropout}
    chosen = {k: TUNED[model_key][k] if v is None else v for k, v in given.items()}
    return {**chosen, "weight_decay": args.weight_decay, "num_layers": args.layers}


def build_model(model_key, hidden, dropout, num_layers):
    """Create an untrained graph model.

    Args:
        model_key: "relgnn", "botrgcn" or "rgt".
        hidden: Hidden dimension.
        dropout: Dropout probability.
        num_layers: Number of RGCNConv layers; used by RelGNN only, since
            BotRGCN and RGT always apply their relational layer twice.

    Returns:
        The model as an nn.Module.
    """
    if model_key == "relgnn":
        return RelGNN(hidden=hidden, dropout=dropout, num_layers=num_layers)
    if model_key == "botrgcn":
        return BotRGCN(hidden_dimension=hidden, dropout=dropout)
    return RGT(SimpleNamespace(**{**vars(RGT_ARGS), "hidden_dimension": hidden,
                                  "dropout": dropout}))


def train_epoch(model, loader, optimizer):
    """Run one pass over the training batches.

    Only the first `batch.batch_size` rows of each sampled subgraph are target
    accounts; the remaining rows are their sampled neighbors and get no loss.

    Args:
        model: Graph model called as model(x, edge_index, edge_type).
        loader: NeighborLoader over the training accounts.
        optimizer: Optimizer to step after every batch.
    """
    model.train()
    for batch in loader:
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_type)[:batch.batch_size]
        loss = F.cross_entropy(out, batch.y[:batch.batch_size])
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(model, loader, record_cost=False):
    """Predict the target accounts of every batch.

    Args:
        model: Graph model called as model(x, edge_index, edge_type).
        loader: NeighborLoader over the accounts to predict.
        record_cost: If True, also record the accounts fetched per target. This
            requires a loader with batch_size=1.

    Returns:
        A tuple (y_true, y_pred, costs): numpy arrays of labels and predicted
        labels, and a list with one fetch cost per target (empty unless
        `record_cost` is True).
    """
    model.eval()
    preds, labels, costs = [], [], []
    for batch in loader:
        out = model(batch.x, batch.edge_index, batch.edge_type)[:batch.batch_size]
        preds.append(out.argmax(dim=1))
        labels.append(batch.y[:batch.batch_size])
        if record_cost:
            costs.append(fetch_cost(batch))
    return torch.cat(labels).numpy(), torch.cat(preds).numpy(), costs


def run_one(data, k, f, seed, scaling="none", lr=LR, weight_decay=WEIGHT_DECAY,
            hidden=128, dropout=0.3, num_layers=2, test=True, preds=None,
            model_key="relgnn"):
    """Train one model on one split under one budget, then evaluate it.

    Args:
        data: Full MGTAB graph from `load_mgtab`.
        k: Number of hops the model may fetch.
        f: Neighbors sampled per hop, or budget.ALL for every neighbor.
        seed: Seed for the split, the weight initialization and the sampling.
        scaling: Feature scaling, one of data.SCALINGS, fitted on train rows.
        lr: Adam learning rate.
        weight_decay: Adam weight decay.
        hidden: Hidden dimension.
        dropout: Dropout probability.
        num_layers: Number of RGCNConv layers (RelGNN only).
        test: If False, skip the test set and return validation metrics only.
        preds: Optional list; the per-account test predictions of this run are
            appended to it as a DataFrame.
        model_key: "relgnn", "botrgcn" or "rgt".

    Returns:
        Dict of test metrics (see evaluate.METRICS), "avg_cost" (mean accounts
        fetched per test target) and the same metrics on validation prefixed
        with "val_". With test=False, only the "val_" metrics.
    """
    torch.manual_seed(seed)
    train_idx, val_idx, test_idx = get_split(data.num_nodes, seed)
    if scaling != "none":
        data = copy.copy(data)
        data.x = scale_features(data.x, train_idx, scaling)
    train_loader = make_loader(data, train_idx, k, f, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(data, val_idx, k, f, BATCH_SIZE)

    model = build_model(model_key, hidden, dropout, num_layers)
    epoch, best_f1 = fit(
        model,
        lambda optimizer: train_epoch(model, train_loader, optimizer),
        lambda: evaluate(*predict(model, val_loader)[:2])["f1"],
        lr, weight_decay)
    if not test:
        return {f"val_{m}": v for m, v in evaluate(*predict(model, val_loader)[:2]).items()}

    # One target per batch, so each sampled subgraph is exactly what that target fetches.
    test_loader = make_loader(data, test_idx, k, f, batch_size=1)
    y_true, y_pred, costs = predict(model, test_loader, record_cost=True)
    metrics = evaluate(y_true, y_pred)
    metrics["avg_cost"] = float(np.mean(costs))
    if preds is not None:
        preds.append(pd.DataFrame({"seed": seed, "node": test_idx.numpy(),
                                   "y_true": y_true, "y_pred": y_pred}))
    # after the test pass, so test sampling matches earlier runs
    metrics.update({f"val_{m}": v for m, v in evaluate(*predict(model, val_loader)[:2]).items()})
    print(f"  seed {seed}: stopped at epoch {epoch} (best val F1 {best_f1:.4f})  "
          + "  ".join(f"{m}={metrics[m]:.4f}" for m in METRICS)
          + f"  avg_cost={metrics['avg_cost']:.1f}", flush=True)
    return metrics


def main():
    """Parse arguments, run every budget and seed, and save one row per budget."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budget", type=int, nargs=2, metavar=("K", "F"))
    parser.add_argument("--scaling", choices=SCALINGS, default="none")
    parser.add_argument("--out", default=RESULTS_CSV)
    parser.add_argument("--save-preds", help="csv for per-node test predictions")
    add_hparam_args(parser)
    parser.add_argument("--model", choices=list(MODEL_NAMES), default="relgnn")
    args = parser.parse_args()
    budgets = [tuple(args.budget)] if args.budget else BUDGETS
    model_name = MODEL_NAMES[args.model] + SCALING_SUFFIXES[args.scaling]

    data = load_mgtab()
    preds = []
    for k, f in budgets:
        name = budget_name(k, f)
        print(f"\n=== {model_name}, budget {name} ===", flush=True)
        start = time.time()
        n = len(preds)
        per_seed = [run_one(data, k, f, seed, args.scaling, preds=preds,
                            model_key=args.model, **hparams(args, args.model))
                    for seed in args.seeds]
        for df in preds[n:]:
            df.insert(0, "budget", name)
        summary = summarize(per_seed)
        print(f"  mean: " + "  ".join(f"{m}={summary[m][0]:.4f}±{summary[m][1]:.4f}"
                                      for m in METRICS + ["avg_cost"])
              + f"   ({time.time() - start:.0f}s)", flush=True)
        save_result(model_name, name, summary, len(args.seeds), args.out)
    if args.save_preds:
        pd.concat(preds).to_csv(args.save_preds, index=False)


if __name__ == "__main__":
    main()
