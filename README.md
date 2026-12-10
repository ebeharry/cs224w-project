# CS224W Project: Bot Detection on MGTAB

Graph-based and baseline bot detection on the MGTAB Twitter dataset, under a budget on
how many neighboring accounts a model may fetch to classify one account.

## Setup

```bash
conda env create -f environment.yml
conda activate cs224w
```

Run every command below from the repository root.

## How it works

- **Data** (`src/data.py`, `src/dataset.py`). MGTAB is one graph of 10,199 Twitter
  accounts labeled human or bot. Each account has 788 features: 20 profile features
  followed by a 768-dim LaBSE embedding of its tweets. Edges have one of 7 relation
  types: followers, friends, mention, reply, quoted, URL and hashtag. We add the
  reverse of every edge so messages flow both ways along each relation.
- **Splits** (`src/splits.py`). 70/20/10 train/validation/test over all accounts, reshuffled
  for each of 5 seeds, exactly as in MGTAB's own baselines.
- **Fetch budget** (`src/budget.py`). Classifying an account with a GNN means fetching its
  neighbors from the platform. A budget (k, f) lets the model see k hops with f sampled
  neighbors per hop (f = all takes every neighbor). PyG's `NeighborLoader` enforces the
  budget during training and testing. At test time each account is predicted on its own,
  and its *fetch cost* is the number of other accounts in its sampled subgraph.
- **Models** (`src/models.py`, `src/layer.py`).
  - *RelGNN* (ours): separate linear encoders for profile and text features, then
    `RGCNConv` layers that average neighbors per relation, then a linear head.
  - *MLP* (ours): RelGNN with every graph layer replaced by a linear layer, so it uses
    no neighbors (fetch cost 0).
  - *BotRGCN* and *RGT*: the MGTAB reference GNNs.
  - *Random forest* (`src/run_baseline.py`): a non-neural, no-graph baseline.
- **Training** (`src/train.py`). Adam with early stopping on validation bot-class F1
  (patience 10, at most 100 epochs); the best epoch's weights are kept.
- **Evaluation** (`src/evaluate.py`). Accuracy, balanced accuracy, and bot-class and
  macro precision, recall and F1, reported as mean ± std over the 5 seeds.

## Reproducing results

| Output in `results/` | Command |
|---|---|
| `final.csv`, `final.md` (tuned models) | `python src/run_baseline.py --n-estimators 500 --max-depth 20 --min-samples-leaf 1 --out results/final.csv`<br>`python src/run_mlp.py --out results/final.csv`<br>`python src/run_gnn.py --scaling standard --out results/final.csv` |
| `results.csv`, `results.md` (earlier untuned runs) | `run_baseline.py`, `run_mlp.py` and `run_gnn.py` with `--lr 0.001 --dropout 0.3` (RGT: `--dropout 0.5`), `--model relgnn/botrgcn/rgt` and `--scaling none/standard/text-minmax` |
| `grid.csv` (RelGNN at 16 budgets) | `bash run_grid.sh` |
| `random_budget.csv` | `python src/run_random_budget.py` |
| `sweep_relgnn.csv`, `sweep_mlp.csv`, `sweep_rf.csv` | `python src/sweep.py --model relgnn` (or `mlp`, `rf`) |
| `sweep_botrgcn.csv`, `sweep_rgt.csv` | `src/sweep.ipynb` (GPU) |
| `ablation_*.csv` | `src/ablations.ipynb` (GPU) |
| `ablations.png`, `ablations.pdf` | `python src/plot_ablations.py` |
| `budget_vs_cost.png` | `python src/plot_budget.py` |
| `homophily.csv` | `python src/homophily.py` |

`run_gnn.py`, `run_mlp.py` and `run_random_budget.py` default to the hyperparameters
selected by the sweeps (`TUNED` in `src/run_gnn.py`). The notebooks expect the
repository root at `REPO_DIR`, set in their first code cell.

## Layout

- `src/` — data loading, models, training, and run scripts
- `data/mgtab/` — MGTAB dataset files
- `results/` — result tables and plots
- `tests/` — tests (`pytest tests`)

## Acknowledgements

This project builds on [MGTAB](https://github.com/GraphDetec/MGTAB). `src/dataset.py`,
`src/utils.py`, `src/layer.py`, `src/MGTAB-ML.py`, and the `BotRGCN` and `RGT` classes in
`src/models.py` are taken from that repository, with dead code removed and
documentation added.
