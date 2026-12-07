"""Train one RelGNN with a random budget per mini-batch, then test it at each budget.

Compare against RelGNNs trained at a single fixed budget (results/final.csv, grid.csv).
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
from run_gnn import BATCH_SIZE, MAX_EPOCHS, PATIENCE, add_hparam_args, hparams, predict
from splits import SEEDS, get_split

TRAIN_BUDGETS = [(1, 10), (2, 10), (2, ALL)]


def run_one(data, budgets, seed, lr, weight_decay, hidden, dropout, num_layers):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train_idx, val_idx, test_idx = get_split(data.num_nodes, seed)
    data = copy.copy(data)
    data.x = scale_features(data.x, train_idx, "standard")
    train_loaders = [make_loader(data, train_idx, k, f, BATCH_SIZE, shuffle=True)
                     for k, f in budgets]
    val_loaders = [make_loader(data, val_idx, k, f, BATCH_SIZE) for k, f in budgets]

    model = RelGNN(hidden=hidden, dropout=dropout, num_layers=num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        iters = [iter(loader) for loader in train_loaders]
        for _ in range(len(train_loaders[0])):
            batch = next(iters[torch.randint(len(budgets), (1,), generator=gen).item()])
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_type)[:batch.batch_size]
            F.cross_entropy(out, batch.y[:batch.batch_size]).backward()
            optimizer.step()

        val_f1 = np.mean([evaluate(*predict(model, loader)[:2])["f1"] for loader in val_loaders])
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {n: p.clone() for n, p in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    model.load_state_dict(best_state)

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", default="results/random_budget.csv")
    add_hparam_args(parser)
    args = parser.parse_args()

    data = load_mgtab()
    start = time.time()
    per_seed = [run_one(data, TRAIN_BUDGETS, seed, **hparams(args)) for seed in args.seeds]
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
