"""Train one RelGNN with a random budget per mini-batch, then test it at each budget.

Compare against RelGNNs trained at a single fixed budget (results/final.csv, grid.csv).

Example:
    python src/run_random_budget.py
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from budget import ALL, budget_name, make_loader
from data import load_mgtab, scale_features
from evaluate import evaluate, save_result, summarize
from models import RelGNN
from run_gnn import BATCH_SIZE, add_hparam_args, hparams, predict
from splits import SEEDS, get_split
from train import fit

TRAIN_BUDGETS = [(1, 10), (2, 10), (2, ALL)]


def run_one(data, budgets, seed, lr, weight_decay, hidden, dropout, num_layers):
    """Train one RelGNN on mixed budgets and test it at every budget.

    Each training step draws one budget uniformly at random and takes the next
    mini-batch sampled under it. Early stopping uses the mean validation F1
    across all budgets.

    Args:
        data: Full MGTAB graph from `load_mgtab`.
        budgets: List of (k, f) budgets to train and test on.
        seed: Seed for the split, the weight initialization and the budget draws.
        lr: Adam learning rate.
        weight_decay: Adam weight decay.
        hidden: Hidden dimension.
        dropout: Dropout probability.
        num_layers: Number of RGCNConv layers.

    Returns:
        Dict mapping each (k, f) budget to its test metrics, including
        "avg_cost" (mean accounts fetched per test target).
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_idx, val_idx, test_idx = get_split(data.num_nodes, seed)
    data = copy.copy(data)
    data.x = scale_features(data.x, train_idx, "standard")
    train_loaders = [make_loader(data, train_idx, k, f, BATCH_SIZE, shuffle=True)
                     for k, f in budgets]
    val_loaders = [make_loader(data, val_idx, k, f, BATCH_SIZE) for k, f in budgets]

    model = RelGNN(hidden=hidden, dropout=dropout, num_layers=num_layers)

    def train_epoch(optimizer):
        iters = [iter(loader) for loader in train_loaders]
        for _ in range(len(train_loaders[0])):
            batch = next(iters[torch.randint(len(budgets), (1,), generator=gen).item()])
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_type)[:batch.batch_size]
            F.cross_entropy(out, batch.y[:batch.batch_size]).backward()
            optimizer.step()

    epoch, _ = fit(
        model, train_epoch,
        lambda: np.mean([evaluate(*predict(model, loader)[:2])["f1"]
                         for loader in val_loaders]),
        lr, weight_decay)

    results = {}
    for k, f in budgets:
        test_loader = make_loader(data, test_idx, k, f, batch_size=1)
        y_true, y_pred, costs = predict(model, test_loader, record_cost=True)
        metrics = evaluate(y_true, y_pred)
        metrics["avg_cost"] = float(np.mean(costs))
        results[(k, f)] = metrics
        print(f"  seed {seed}, test at {budget_name(k, f)}: stopped at epoch {epoch}  "
              f"balanced_accuracy={metrics['balanced_accuracy']:.4f}  f1={metrics['f1']:.4f}  "
              f"avg_cost={metrics['avg_cost']:.1f}", flush=True)
    return results


def main():
    """Parse arguments, run every seed, and save one row per test budget."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", default="results/random_budget.csv")
    add_hparam_args(parser)
    args = parser.parse_args()

    data = load_mgtab()
    start = time.time()
    per_seed = [run_one(data, TRAIN_BUDGETS, seed, **hparams(args, "relgnn"))
                for seed in args.seeds]
    for k, f in TRAIN_BUDGETS:
        summary = summarize([r[(k, f)] for r in per_seed])
        print(f"test at {budget_name(k, f)}: " + "  ".join(
            f"{m}={summary[m][0]:.4f}±{summary[m][1]:.4f}"
            for m in ["balanced_accuracy", "f1", "avg_cost"]))
        save_result("RelGNN (random budget)", budget_name(k, f), summary, len(args.seeds),
                    args.out)
    print(f"({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
