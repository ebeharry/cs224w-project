"""Train and evaluate RelGNN under each neighborhood budget."""
import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from budget import BUDGETS, budget_name, fetch_cost, make_loader
from data import SCALINGS, load_mgtab, scale_features
from evaluate import METRICS, RESULTS_CSV, evaluate, save_result, summarize
from models import RelGNN
from splits import SEEDS, get_split

BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 5e-4
MAX_EPOCHS = 100
PATIENCE = 10  # epochs without val-F1 improvement before stopping
MODEL_NAMES = {"none": "RelGNN", "standard": "RelGNN (scaled)",
               "text-minmax": "RelGNN (text minmax)"}


def add_hparam_args(parser):
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--layers", type=int, default=2)


def hparams(args):
    return {"lr": args.lr, "weight_decay": args.weight_decay, "hidden": args.hidden,
            "dropout": args.dropout, "num_layers": args.layers}


def train_epoch(model, loader, optimizer):
    model.train()
    for batch in loader:
        optimizer.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_type)[:batch.batch_size]
        loss = F.cross_entropy(out, batch.y[:batch.batch_size])
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(model, loader, record_cost=False):
    """Predict the seed nodes of every batch; optionally record fetch cost."""
    model.eval()
    preds, labels, costs = [], [], []
    for batch in loader:
        out = model(batch.x, batch.edge_index, batch.edge_type)[:batch.batch_size]
        preds.append(out.argmax(dim=1))
        labels.append(batch.y[:batch.batch_size])
        if record_cost:
            costs.append(fetch_cost(batch))
    return torch.cat(labels).numpy(), torch.cat(preds).numpy(), costs


@torch.no_grad()
def hop_attention(model, loader):
    """Mean jumping-knowledge weight per layer for bots and humans in the loader."""
    model.eval()
    weights, labels = [], []
    for batch in loader:
        model(batch.x, batch.edge_index, batch.edge_type)
        weights.append(model.attention[:batch.batch_size])
        labels.append(batch.y[:batch.batch_size])
    weights, labels = torch.cat(weights), torch.cat(labels)
    out = {}
    for name, mask in [("bot", labels == 1), ("human", labels == 0)]:
        for layer, w in enumerate(weights[mask].mean(dim=0).tolist()):
            out[f"attn_{name}_l{layer}"] = w
    return out


def run_one(data, k, f, seed, scaling="none", lr=LR, weight_decay=WEIGHT_DECAY,
            hidden=128, dropout=0.3, num_layers=2, test=True, preds=None, jk=False):
    """Train on one split with early stopping on val F1, then test node by node.

    Returns test metrics plus val_* metrics; with test=False only the val_* ones.
    If preds is a list, the per-node test predictions are appended to it.
    """
    torch.manual_seed(seed)
    train_idx, val_idx, test_idx = get_split(data.num_nodes, seed)
    if scaling != "none":
        data = copy.copy(data)
        data.x = scale_features(data.x, train_idx, scaling)
    train_loader = make_loader(data, train_idx, k, f, BATCH_SIZE, shuffle=True)
    val_loader = make_loader(data, val_idx, k, f, BATCH_SIZE)

    model = RelGNN(hidden=hidden, dropout=dropout, num_layers=num_layers, jk=jk)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(model, train_loader, optimizer)
        val_f1 = evaluate(*predict(model, val_loader)[:2])["f1"]
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {n: p.clone() for n, p in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    model.load_state_dict(best_state)
    if not test:
        return {f"val_{m}": v for m, v in evaluate(*predict(model, val_loader)[:2]).items()}

    test_loader = make_loader(data, test_idx, k, f, batch_size=1)
    y_true, y_pred, costs = predict(model, test_loader, record_cost=True)
    metrics = evaluate(y_true, y_pred)
    metrics["avg_cost"] = float(np.mean(costs))
    if preds is not None:
        preds.append(pd.DataFrame({"seed": seed, "node": test_idx.numpy(),
                                   "y_true": y_true, "y_pred": y_pred}))
    # after the test pass, so test sampling matches earlier runs
    metrics.update({f"val_{m}": v for m, v in evaluate(*predict(model, val_loader)[:2]).items()})
    if jk:
        metrics.update(hop_attention(model, test_loader))
    print(f"  seed {seed}: stopped at epoch {epoch} (best val F1 {best_f1:.4f})  "
          + "  ".join(f"{m}={metrics[m]:.4f}" for m in METRICS)
          + f"  avg_cost={metrics['avg_cost']:.1f}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budget", type=int, nargs=2, metavar=("K", "F"))
    parser.add_argument("--scaling", choices=SCALINGS, default="none")
    parser.add_argument("--out", default=RESULTS_CSV)
    parser.add_argument("--save-preds", help="csv for per-node test predictions")
    parser.add_argument("--jk", action="store_true", help="jumping-knowledge readout")
    add_hparam_args(parser)
    args = parser.parse_args()
    budgets = [tuple(args.budget)] if args.budget else BUDGETS
    model_name = MODEL_NAMES[args.scaling] + (" + JK" if args.jk else "")

    data = load_mgtab()
    preds = []
    for k, f in budgets:
        name = budget_name(k, f)
        print(f"\n=== {model_name}, budget {name} ===", flush=True)
        start = time.time()
        n = len(preds)
        per_seed = [run_one(data, k, f, seed, args.scaling, preds=preds, jk=args.jk,
                            **hparams(args))
                    for seed in args.seeds]
        for df in preds[n:]:
            df.insert(0, "budget", name)
        summary = summarize(per_seed)
        print(f"  mean: " + "  ".join(f"{m}={summary[m][0]:.4f}±{summary[m][1]:.4f}"
                                      for m in METRICS + ["avg_cost"])
              + f"   ({time.time() - start:.0f}s)", flush=True)
        save_result(model_name, name, summary, len(args.seeds), args.out)
        if args.jk:
            attn = {m: v[0] for m, v in summary.items() if m.startswith("attn_")}
            print("  hop attention: " + "  ".join(f"{m}={v:.3f}" for m, v in attn.items()))
            row = pd.DataFrame([{"model": model_name, "budget": name, **attn}])
            path = args.out[:-4] + "_attention.csv"
            # budgets have different numbers of layers, so rewrite with all columns
            if os.path.exists(path):
                row = pd.concat([pd.read_csv(path), row], ignore_index=True)
            row.to_csv(path, index=False)
    if args.save_preds:
        pd.concat(preds).to_csv(args.save_preds, index=False)


if __name__ == "__main__":
    main()
