"""Compare MLP and RelGNN test predictions on groups of accounts.

Reads the per-node predictions written with --save-preds and reports, for each
group, how many test predictions it covers (pooled over the 5 seeds) and the
accuracy and balanced accuracy of each model.
"""
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from data import RELATIONS, TEXT_COLS, load_mgtab

PRED_FILES = {"MLP": "results/preds_mlp.csv",
              "RelGNN (1, 10)": "results/preds_gnn_1_10.csv",
              "RelGNN (2, 10)": "results/preds_gnn_2_10.csv"}
SOCIAL = ["followers", "friends", "mention", "reply", "quoted"]


def account_groups(data):
    src, dst = data.edge_index
    social = torch.isin(data.edge_type, torch.tensor([RELATIONS.index(r) for r in SOCIAL]))
    deg = torch.bincount(dst[social & (src != dst)], minlength=data.num_nodes)
    low = deg.float().quantile(0.25)
    high = deg.float().quantile(0.75)
    no_text = (data.x[:, TEXT_COLS] == 0).all(dim=1)
    return {
        "all": torch.ones(data.num_nodes, dtype=torch.bool),
        "no tweet text": no_text,
        "no social edges": deg == 0,
        f"few social edges (<= {low:.0f})": deg <= low,
        f"many social edges (>= {high:.0f})": deg >= high,
    }


def main():
    data = load_mgtab()
    groups = account_groups(data)
    preds = {name: pd.read_csv(path) for name, path in PRED_FILES.items()}

    rows = []
    for group, mask in groups.items():
        row = {"group": group}
        for name, df in preds.items():
            d = df[mask[torch.tensor(df.node.values)].numpy()]
            row["n"] = len(d)
            row["bots"] = int(d.y_true.sum())
            row[f"{name} acc"] = (d.y_true == d.y_pred).mean()
            row[f"{name} bal"] = (balanced_accuracy_score(d.y_true, d.y_pred)
                                  if d.y_true.nunique() == 2 else float("nan"))
        rows.append(row)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{100 * v:.2f}"))
    df.to_csv("results/compare_groups.csv", index=False)


if __name__ == "__main__":
    main()
