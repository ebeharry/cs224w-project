"""How often does each relation connect bots to bots? (no training needed)

For every relation we report the mean degree of bots and humans, the share with no
edges, and (counting edges in both directions) the share of a bot's neighbors that
are bots, the same share for humans, and edge homophily (share of edges joining
two accounts with the same label).
"""
import pandas as pd
import torch

from data import RELATIONS, load_mgtab


def main():
    data = load_mgtab()  # with reverse edges, so neighbors count both ways
    y = data.y
    src, dst = data.edge_index
    not_loop = src != dst
    base = y.float().mean().item()

    rows = []
    for r, name in [(None, "all")] + list(enumerate(RELATIONS)):
        mask = not_loop if r is None else not_loop & (data.edge_type == r)
        s, d = y[src[mask]], y[dst[mask]]
        deg = torch.bincount(dst[mask], minlength=data.num_nodes).float()
        rows.append({
            "relation": name,
            "edges": int(mask.sum()),
            "mean_deg_bot": deg[y == 1].mean().item(),
            "mean_deg_human": deg[y == 0].mean().item(),
            "bots_no_edges": (deg[y == 1] == 0).float().mean().item(),
            "humans_no_edges": (deg[y == 0] == 0).float().mean().item(),
            "bot_nbrs_of_bots": (s[d == 1] == 1).float().mean().item(),
            "bot_nbrs_of_humans": (s[d == 0] == 1).float().mean().item(),
            "edge_homophily": (s == d).float().mean().item(),
        })

    df = pd.DataFrame(rows)
    print(f"bots overall: {base:.3f}\n")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    df.to_csv("results/homophily.csv", index=False)


if __name__ == "__main__":
    main()
