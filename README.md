# CS224W Project: Bot Detection on MGTAB

Graph-based and baseline bot detection on the MGTAB Twitter dataset.

## Setup

```bash
conda env create -f environment.yml
conda activate cs224w
```

## Layout

- `src/` — data loading, models, and run scripts (`run_baseline.py`, `run_mlp.py`, `run_gnn.py`)
- `data/mgtab/` — MGTAB dataset files
- `results/` — result tables and plots
- `tests/` — tests

## Reproducing the results

Run everything from the repo root. GNN runs use standardized features and the tuned
settings `--lr 0.003 --hidden 128 --dropout 0.5`; budgets are `--budget K F` with
`F = -1` meaning all neighbors, and the GNN uses as many layers as hops.

| Result | Command | Output |
|---|---|---|
| Hyperparameter sweeps (validation only) | `python src/sweep.py --model {relgnn,mlp,rf}` | `results/sweep_*.csv` |
| Final tuned models | `run_mlp.py`, `run_baseline.py`, `run_gnn.py --budget ...` with `--out results/final.csv` | `results/final.md` |
| Budget grid | `bash run_grid.sh` | `results/grid.md` |
| Random-budget training | `python src/run_random_budget.py --lr 0.003 --hidden 128 --dropout 0.5` | `results/random_budget.md` |
| Jumping-knowledge readout | `run_gnn.py ... --jk --out results/jk.csv` | `results/jk.md`, `results/jk_attention.csv` |
| Bot homophily per relation | `python src/homophily.py` | `results/homophily.csv` |
| MLP vs. GNN on groups of accounts | `run_mlp.py` / `run_gnn.py` with `--save-preds`, then `python src/compare_groups.py` | `results/compare_groups.csv` |
| Figures | `python src/plot_budget.py`, `python src/plot_analysis.py`, `python src/plot_budget_diagram.py` | `results/*.png`, `results/*.pdf` |
| RGCN mean-aggregation check | `python -m pytest tests/` | |

`results/gnn_baselines.csv` holds the tuned RGT and BotRGCN runs.

Note: with `pyg-lib` installed, PyG's `RGCNConv` can switch to a `segment_matmul` kernel
that averages over all neighbors instead of per relation, which made predictions depend on
batch size. `src/models.py` turns that kernel off; `tests/test_rgcn_mean.py` checks it.

## Acknowledgements

This project builds on [MGTAB](https://github.com/GraphDetec/MGTAB). `src/dataset.py`, `src/utils.py`, and `src/MGTAB-ML.py` are taken directly from that repository.
