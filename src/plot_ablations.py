"""Plot balanced accuracy (mean ± std) under every ablation, one panel per model.

Reads results/ablation_<family>.csv (written by ablations.ipynb) and saves
results/ablations.pdf and results/ablations.png. Each panel is one model and each
marker one fetch budget. Rows that average three random draws pool all
draws × seeds into one mean and standard deviation.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
TEXT = "#0b0b0b"
MUTED = "#8a8985"
REFERENCE = "#52514e"
# (legend label, budget key, color, marker)
BUDGETS = [
    ("(1, 10): 9 accounts", "k=1, f=10", "#257de0", "o"),
    ("(2, 10): 91 accounts", "k=2, f=10", "#f47230", "s"),
    ("(2, all): ~7,400 accounts", "k=2, f=all", "#00b894", "D"),
]
MLP_BUDGET = ("no graph", "k=0 (no graph)", REFERENCE, "o")
MODELS = [("MLP (no graph)", "mlp"), ("RelGNN", "relgnn"), ("BotRGCN", "botrgcn"),
          ("RGT", "rgt")]
DRAWS = ["draw_0", "draw_1", "draw_2"]

# (section, row label, family, configs); rows with several configs average the draws.
ROWS = [
    ("Feature source", "All features (baseline)", "baseline", ["none"]),
    ("Feature source", "Profile only (text zeroed)", "user_vs_tweet", ["user_only"]),
    ("Feature source", "Tweet text only (profile zeroed)", "user_vs_tweet", ["tweet_only"]),
    ("Profile columns", "Drop 7 of 20 profile cols\n(avg. of 3 random draws)",
     "random_features", DRAWS),
    ("Relations", "Drop originally undirected relations", "undirected", ["drop_undirected"]),
    ("Relations", "Drop originally directed relations", "undirected", ["only_undirected"]),
    ("Relations", "Drop 3 of 7 relations\n(avg. of 3 random draws)", "random_relations", DRAWS),
    ("Both", "Drop 5 cols + 2 relations\n(avg. of 3 random draws)", "random_both", DRAWS),
]
MIN_SEEDS = 5  # a config with fewer seeds is treated as missing


def load(results_dir=RESULTS_DIR):
    """Read the per-seed balanced accuracy of every ablation run.

    Same-seed reruns are averaged so that each seed counts once.

    Args:
        results_dir: Directory with the ablation_<family>.csv files.

    Returns:
        Dict mapping (family, model, budget) to a dict that maps each config with
        at least MIN_SEEDS seeds to its per-seed balanced accuracy in percent.
    """
    stats = {}
    for family in {r[2] for r in ROWS}:
        df = pd.read_csv(f"{results_dir}/ablation_{family}.csv")
        per_seed = df.groupby(["model", "budget", "config", "seed"]).balanced_accuracy.mean()
        for (model, budget, config), s in per_seed.groupby(level=[0, 1, 2]):
            if len(s) >= MIN_SEEDS:
                stats.setdefault((family, model, budget), {})[config] = 100 * s.values
    return stats


def main():
    """Draw the ablation figure and save it as PDF and PNG in RESULTS_DIR."""
    stats = load()
    plt.rcParams.update({"font.size": 9, "font.family": "serif",
                         "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 4.9), sharey=True)

    ypos, y, prev = [], 0, None
    for section, *_ in ROWS:
        if prev is not None and section != prev:
            y += 0.6  # gap between sections
        prev = section
        ypos.append(y)
        y += 1

    mlp_base = stats[("baseline", "mlp", "k=0 (no graph)")]["none"].mean()
    for ax, (title, model) in zip(axes, MODELS):
        budgets = [MLP_BUDGET] if model == "mlp" else BUDGETS
        offsets = [0.0] if model == "mlp" else [-0.24, 0.0, 0.24]
        ax.axvline(mlp_base, color=REFERENCE, lw=1, ls=(0, (1, 2)), zorder=1)
        for (_, budget, color, marker), dy in zip(budgets, offsets):
            for yi, (_, _, family, configs) in zip(ypos, ROWS):
                cells = stats.get((family, model, budget), {})
                if not all(c in cells for c in configs):
                    continue
                runs = np.concatenate([cells[c] for c in configs])
                ax.errorbar(runs.mean(), yi + dy, xerr=runs.std(ddof=0), color=color,
                            marker=marker, ms=4.5, mec="white", mew=0.8, elinewidth=1.1,
                            capsize=1.5, lw=0, zorder=3)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlim(79, 93.5)
        ax.set_xticks(range(80, 93, 4))
        ax.grid(axis="x", color=MUTED, alpha=0.25, lw=0.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(ypos, [r[1] for r in ROWS])
    axes[0].invert_yaxis()
    fig.supxlabel("Balanced accuracy (%)", fontsize=9, color=TEXT, y=0.035)

    handles = [plt.Line2D([], [], color=c, marker=m, ls="", ms=5, label=f"Budget {lab}")
               for lab, _, c, m in BUDGETS]
    handles.append(plt.Line2D([], [], color=REFERENCE, ls=(0, (1, 2)), lw=1,
                              label="MLP, all features"))
    fig.suptitle("Balanced Accuracy under Feature and Relation Ablations", fontsize=11,
                 color=TEXT, y=0.985)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4,
               fontsize=8, frameon=False, labelcolor=TEXT, handletextpad=0.3,
               columnspacing=1.5)

    fig.tight_layout(rect=(0, 0.03, 1, 0.955))
    fig.savefig(f"{RESULTS_DIR}/ablations.pdf")
    fig.savefig(f"{RESULTS_DIR}/ablations.png", dpi=300)


if __name__ == "__main__":
    main()
