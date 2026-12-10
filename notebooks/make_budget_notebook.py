"""Builds notebooks/budget_experiments.ipynb (markdown + code cells)."""
import json

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md("""
# Could Less Be More? Neighborhood budgets for graph-based bot detection

**What this notebook does.** It reproduces the budget experiments from our blog post on
[MGTAB](https://github.com/GraphDetec/MGTAB), a benchmark of 10,199 expert-labeled Twitter
accounts connected by 7 relation types. The task is **node classification**: label each
account as a bot or a human.

A GNN classifies an account by looking at its neighbors, but on a real platform every
neighbor has to be fetched through a rate-limited API. We give the model a **neighborhood
budget (k, f)**: it may look k hops out and keep at most f sampled neighbors per account per
hop. We then ask how accuracy changes as the budget (and so the fetch cost) grows.

**Sections**
1. Setup and data
2. Budgets and how we measure cost
3. Models: our relational GNN (RelGNN), an MLP and a random forest
4. Fair comparison: hyperparameter sweeps
5. Result 1: the budget grid
6. Result 2: training one model on random budgets
7. Analysis: who do bots connect to, and when does the graph help?
8. Analysis: what the model learns (jumping-knowledge readout)
9. A PyG gotcha: `RGCNConv` mean aggregation
10. Figures

**Quick vs. full runs.** The full grid took about 10 hours on a laptop CPU. By default
(`FULL_RUN = False`) every section runs a small, fast version live (one seed, cheap budgets)
to show the pipeline works, then loads our saved 5-seed results from `results/` for the
tables and figures. Set `FULL_RUN = True` to rerun everything from scratch.

The RGT/BotRGCN sweep, budget runs and the feature ablations are in the companion
notebooks `sweep.ipynb`, `run_gnn.ipynb` and `ablations.ipynb`.
""")

md("""
## 1. Setup and data

**Paths.** On Colab we mount Google Drive and expect this layout (the same one the
companion notebooks use):

- `cs224w/src_colab/`: this notebook and the project's `.py` modules
- `cs224w/data/mgtab/`: the MGTAB `.pt` files (`features.pt`, `edge_index.pt`, ...)
- `cs224w/results/`: saved results, written and read by every section

We change the working directory to `cs224w/`, because the modules read `data/mgtab/` and
write `results/` relative to it. Running locally, the cell uses the repository root instead.
""")

code("""
import os
import sys

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = "/content/drive/MyDrive/cs224w"
    CODE_DIR = os.path.join(PROJECT_DIR, "src_colab")
else:  # running from a local clone of the repository
    PROJECT_DIR = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    CODE_DIR = os.path.join(PROJECT_DIR, "src")

os.chdir(PROJECT_DIR)          # modules use data/mgtab and results/ relative to here
sys.path.insert(0, CODE_DIR)   # so `import models`, `import run_gnn`, ... work
os.makedirs("results", exist_ok=True)

FULL_RUN = False               # True: rerun every experiment with 5 seeds (many hours)
SEEDS = [0, 1, 2, 3, 4] if FULL_RUN else [0]
print("project dir:", PROJECT_DIR)
""")

md("""
**Install PyG on Colab.** `NeighborLoader` needs either `pyg-lib` or `torch-sparse` for
neighbor sampling, so we install `pyg-lib` built for Colab's PyTorch version.
""")

code("""
if IN_COLAB:
    import torch
    TORCH = ".".join(torch.__version__.split("+")[0].split(".")[:2]) + ".0"
    CUDA = "cu" + torch.version.cuda.replace(".", "") if torch.version.cuda else "cpu"
    !pip install -q torch_geometric
    !pip install -q pyg_lib -f https://data.pyg.org/whl/torch-{TORCH}+{CUDA}.html
""")

md("""
**Load MGTAB.** `load_mgtab` (in `data.py`) reads the MGTAB tensors into a PyG `Data` object
with node features `x` (10,199 × 788), `edge_index`, `edge_type` (one of 7 relations) and bot
labels `y`. It also adds a reverse copy of every edge, so neighbors are reached in both
directions (who you follow *and* who follows you).

The 788 features are 20 profile features (followers, friends, account age, ...) followed by a
768-dimensional LaBSE embedding of the account's tweets. `inspect_feature_layout` checks that
split from the value ranges, since the files don't label the columns.
""")

code("""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import torch

from data import RELATIONS, inspect_feature_layout, load_mgtab, print_stats

data = load_mgtab()                      # with reverse edges
inspect_feature_layout(data.x)           # 20 profile columns, then 768 text columns
print()
print_stats(data)                        # class balance and edges per relation
""")

md("""
**Splits and metrics.** We follow MGTAB's transductive setup: every account is in the graph,
and labels are split 70/20/10 into train/validation/test with the same shuffles as the MGTAB
code (seeds 0–4, `splits.get_split`). Only 27% of accounts are bots, so besides accuracy we
report **balanced accuracy** (the average of bot recall and human recall) and F1 with bots as
the positive class (`evaluate.evaluate`). Every result is the mean ± std over 5 seeds.
""")

code("""
from splits import get_split

train_idx, val_idx, test_idx = get_split(data.num_nodes, seed=0)
print(f"train {len(train_idx)}  val {len(val_idx)}  test {len(test_idx)}")
""")

md("""
## 2. Budgets and how we measure cost

A budget (k, f) is exactly what PyG's `NeighborLoader` does: GraphSAGE-style sampling of
`f` neighbors per node at each of `k` hops, with `f = -1` meaning every neighbor.
`make_loader` (in `budget.py`) wraps it:
""")

code("""
import inspect
import budget

print(inspect.getsource(budget.make_loader))
print(inspect.getsource(budget.fetch_cost))
""")

md("""
**Cost** is the number of distinct accounts that must be fetched to classify one target.
We load each test account on its own (`batch_size=1`), so the sampled subgraph contains only
that target's budgeted neighborhood; the cost is its number of nodes minus the target.
`NeighborLoader` merges duplicates, so an account reached twice is counted once, just as you
would only fetch it once. Below we measure the average cost of a few budgets on 200 test
accounts.
""")

code("""
import numpy as np
from budget import ALL, budget_name, fetch_cost, make_loader

for k, f in [(1, 5), (1, 10), (2, 10), (2, ALL)]:
    loader = make_loader(data, test_idx[:200], k, f, batch_size=1)
    costs = [fetch_cost(batch) for batch in loader]
    print(f"{budget_name(k, f):12s} average accounts fetched: {np.mean(costs):8.1f}")
""")

md("""
## 3. Models

**RelGNN (ours).** Separate linear encoders embed the 20 profile features and the 768 text
features, and their outputs are concatenated into a 128-dimensional vector. Then `k`
relational graph convolutions (`RGCNConv`) mix in neighbors, with one weight matrix per
relation type and a root weight for the account itself. The model has **as many layers as
hops**, so every hop it fetches can reach the target. `jk=True` adds the jumping-knowledge
readout used in Section 8.
""")

code("""
import models

print(inspect.getsource(models.RelGNN))
""")

md("""
**Baselines that never look at a neighbor (cost 0).**
- An **MLP**: RelGNN with every `RGCNConv` replaced by a linear layer, so the graph is the
  only difference.
- A **random forest** on the raw features, as in the MGTAB benchmark.

Training (`run_gnn.run_one`, `run_mlp.run_one`): Adam, cross-entropy, mini-batches of 256
targets, up to 100 epochs, early stopping on validation bot F1 (patience 10). The GNN and MLP
use standardized features, fit on training accounts only (`data.scale_features`).
""")

code("""
from evaluate import METRICS, evaluate, summarize

TUNED = dict(lr=0.003, hidden=128, dropout=0.5)   # best setting from Section 4


def show(name, per_seed):
    \"\"\"Print mean ± std of the main metrics over seeds.\"\"\"
    s = summarize(per_seed)
    print(f"{name:28s} balanced acc {100 * s['balanced_accuracy'][0]:.2f} ± "
          f"{100 * s['balanced_accuracy'][1]:.2f}   bot F1 {100 * s['f1'][0]:.2f}"
          + (f"   cost {s['avg_cost'][0]:.1f}" if "avg_cost" in s else ""))
""")

md("""
**Run the baselines.** The random forest uses its tuned setting (500 trees, max depth 20).
Both are fast, so they run on all 5 seeds even in quick mode.
""")

code("""
import run_mlp
from sklearn.ensemble import RandomForestClassifier

rf_runs = []
for seed in [0, 1, 2, 3, 4]:
    tr, _, te = get_split(data.num_nodes, seed)
    rf = RandomForestClassifier(n_estimators=500, max_depth=20, random_state=seed, n_jobs=-1)
    rf.fit(data.x[tr].numpy(), data.y[tr].numpy())
    rf_runs.append(evaluate(data.y[te].numpy(), rf.predict(data.x[te].numpy())))
show("Random forest (no graph)", rf_runs)

mlp_runs = [run_mlp.run_one(data.x, data.y, seed, "standard", **TUNED) for seed in [0, 1, 2, 3, 4]]
show("MLP (no graph)", mlp_runs)
""")

md("""
## 4. Fair comparison: hyperparameter sweeps

Following our mentor's feedback, every model gets the same small sweep, scored on the
**validation** set only (seeds 0–2), so the test set never influences the choice:
learning rate {0.001, 0.003} × hidden size {64, 128, 256} × dropout {0.1, 0.3, 0.5} for the
GNN (at budget (2, 10)) and the MLP, and trees {100, 300, 500} × max depth {None, 20} ×
min samples per leaf {1, 5} for the random forest. `sweep.py` appends each run to
`results/sweep_<model>.csv` and skips runs already there, so it can be resumed.
""")

code("""
import subprocess

if FULL_RUN:
    for model in ["mlp", "rf", "relgnn"]:      # about 2 hours in total on a laptop CPU
        subprocess.run([sys.executable, os.path.join(CODE_DIR, "sweep.py"), "--model", model],
                       check=True)

for model, cols in [("relgnn", ["lr", "hidden", "dropout"]), ("mlp", ["lr", "hidden", "dropout"]),
                    ("rf", ["n_estimators", "max_depth", "min_samples_leaf"])]:
    df = pd.read_csv(f"results/sweep_{model}.csv")
    df[cols] = df[cols].astype(object).fillna("None")   # max_depth=None is read back as empty
    top = (df.groupby(cols, sort=False)["val_balanced_accuracy"].mean() * 100).sort_values(ascending=False).head(3)
    print(f"{model}: top settings by validation balanced accuracy\\n{top.round(2).to_string()}\\n")
""")

md("""
## 5. Result 1: the budget grid

We train RelGNN at 16 budgets, from (1, 5) to (3, all), with layers = hops.
`run_one` trains on one split and then tests every test account on its own to measure cost.
In quick mode we run one seed of the two cheapest budgets live; the full 5-seed results come
from `results/final.csv` and `results/grid.csv` (produced by `run_grid.sh`).
""")

code("""
import run_gnn

live_budgets = [(1, 5), (1, 10), (1, 20), (1, 50), (1, ALL), (2, 5), (2, 10), (2, 20),
                (2, 50), (2, ALL), (3, 5), (3, 10), (3, 20), (3, 50), (3, ALL)] if FULL_RUN \\
               else [(1, 5), (1, 10)]
for k, f in live_budgets:
    runs = [run_gnn.run_one(data, k, f, seed, "standard", num_layers=k, **TUNED) for seed in SEEDS]
    show(f"RelGNN {budget_name(k, f)} (live)", runs)
""")

code("""
# The saved 5-seed results for every budget, sorted by cost.
final = pd.read_csv("results/final.csv")
grid = pd.read_csv("results/grid.csv")
table = pd.concat([final[final.model.isin(["MLP", "RandomForest"])
                         | final.budget.isin(["k=2, f=10", "k=2, f=all"])], grid])
table = table.drop_duplicates(["model", "budget"], keep="last").sort_values("avg_cost_mean")
pretty = table[["model", "budget", "avg_cost_mean"]].copy()
pretty["balanced acc (%)"] = [f"{100 * m:.2f} ± {100 * s:.2f}"
                              for m, s in zip(table.balanced_accuracy_mean, table.balanced_accuracy_std)]
pretty["bot F1 (%)"] = (100 * table.f1_mean).round(2)
pretty.rename(columns={"avg_cost_mean": "accounts fetched"}).round(1)
""")

md("""
**Takeaway.** Every budget lands between 90.0% and 91.6% balanced accuracy, from 5 fetched
accounts to the whole graph (about 10,000), and no budget beats the MLP (91.5%), which never
looks at a neighbor.
""")

md("""
## 6. Result 2: training one model on random budgets

In practice the budget may vary from account to account. `run_random_budget.py` trains a
single RelGNN where **each mini-batch gets a random budget** out of (1, 10), (2, 10) and
(2, all): it keeps one `NeighborLoader` per budget and draws the next batch from a random
one. Early stopping uses the average validation F1 over the budgets, and the model is then
tested at each budget.
""")

code("""
import run_random_budget

print(inspect.getsource(run_random_budget.run_one).split("    model.load_state_dict")[0])
""")

code("""
if FULL_RUN:
    per_seed = [run_random_budget.run_one(data, run_random_budget.TRAIN_BUDGETS, seed,
                                          weight_decay=5e-4, num_layers=2, **TUNED)
                for seed in SEEDS]

saved = pd.read_csv("results/random_budget.csv")
fixed = pd.concat([grid[grid.budget == "k=1, f=10"],
                   final[final.budget.isin(["k=2, f=10", "k=2, f=all"])]])
pd.DataFrame({
    "budget": saved.budget,
    "trained at that budget only": [f"{100 * fixed[fixed.budget == b].balanced_accuracy_mean.iloc[0]:.2f}"
                                    for b in saved.budget],
    "trained on random budgets": [f"{100 * m:.2f} ± {100 * s:.2f}"
                                  for m, s in zip(saved.balanced_accuracy_mean, saved.balanced_accuracy_std)],
})
""")

md("""
## 7. Analysis: who do bots connect to, and when does the graph help?

To understand why the MLP ties every GNN, `homophily.py` measures, for each relation, the
average number of connections of bots and humans and the share of a bot's neighbors that are
themselves bots (27% of all accounts are bots). No training is needed.
""")

code("""
import homophily

homophily.main()
""")

md("""
**Groups of accounts.** `compare_groups.py` compares the saved per-account test predictions
of the MLP and RelGNN (written with `--save-preds`) on groups where the graph might matter:
accounts with no tweet text, with no social edges, with few, and with many.
""")

code("""
import compare_groups

compare_groups.main()
""")

md("""
## 8. What the model learns: jumping-knowledge readout

With `jk=True`, RelGNN's head reads a weighted mix of every layer instead of only the last:
layer 0 is the account's own features and layer l adds l-hop information. The weights are a
softmax of a learned score per layer, computed **per account**, and `hop_attention` averages
them over test bots and test humans.
""")

code("""
print(inspect.getsource(run_gnn.hop_attention))

if FULL_RUN:
    for k, f in [(1, 10), (2, 10), (3, 10), (2, ALL)]:
        runs = [run_gnn.run_one(data, k, f, seed, "standard", num_layers=k, jk=True, **TUNED)
                for seed in SEEDS]
        show(f"RelGNN + JK {budget_name(k, f)}", runs)
else:  # one seed at (2, 10) as a live check
    run = run_gnn.run_one(data, 2, 10, 0, "standard", num_layers=2, jk=True, **TUNED)
    print({m: round(v, 3) for m, v in run.items() if m.startswith("attn_")})

pd.read_csv("results/jk_attention.csv").round(3)
""")

md("""
**Takeaway.** Bots are judged 77–98% by their own features, humans lean on their 1-hop
neighbors, and hops beyond the first get 0.5% of the weight or less at every budget.
""")

md("""
## 9. A PyG gotcha: `RGCNConv` mean aggregation

With `pyg-lib` installed, PyG's `RGCNConv` switches to a `segment_matmul` kernel for large
inputs. With `aggr="mean"`, that kernel averages over *all* neighbors instead of separately
per relation, so the same account got different predictions depending on its mini-batch.
`models.py` turns the kernel off with `torch_geometric.backend.use_segment_matmul = False`.
The check below compares `RGCNConv` with a hand-written per-relation mean on a tiny graph
(this is also `tests/test_rgcn_mean.py`).
""")

code("""
import torch_geometric.backend
from torch_geometric.nn import RGCNConv

torch.manual_seed(0)
x = torch.randn(5, 4)
edges = [(1, 0, 0), (4, 0, 1), (2, 0, 0), (3, 0, 0), (0, 1, 2), (2, 1, 0), (3, 1, 2)]
edge_index = torch.tensor([[s for s, _, _ in edges], [d for _, d, _ in edges]])
edge_type = torch.tensor([r for _, _, r in edges])
conv = RGCNConv(4, 6, num_relations=3, aggr="mean")

with torch.no_grad():
    # by hand: root term + bias + sum over relations of the mean over that relation's neighbors
    expected = x @ conv.root + conv.bias
    for i in range(5):
        for r in range(3):
            nbrs = edge_index[0][(edge_index[1] == i) & (edge_type == r)]
            if len(nbrs):
                expected[i] += x[nbrs].mean(dim=0) @ conv.weight[r]
    torch_geometric.backend.use_segment_matmul = False      # the fix (set in models.py)
    print("per-relation mean matches:", torch.allclose(conv(x, edge_index, edge_type), expected, atol=1e-5))
""")

md("""
## 10. Figures

The figure scripts read the saved results and write PNG and PDF files to `results/`.
""")

code("""
import plot_analysis
import plot_budget
import plot_budget_diagram
from IPython.display import Image, display

plot_budget_diagram.main()
plot_budget.main()
plot_analysis.plot_attention()
plot_analysis.plot_homophily()
for name in ["budget_diagram", "budget_and_models", "homophily", "hop_attention"]:
    display(Image(f"results/{name}.png", width=760))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                  "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
with open("notebooks/budget_experiments.ipynb", "w") as f:
    json.dump(nb, f, indent=1)
print(f"wrote {len(cells)} cells")
