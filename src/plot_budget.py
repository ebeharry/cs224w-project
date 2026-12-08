"""Plot balanced accuracy (mean ± std) against average fetch cost (log scale).

One line per number of hops k (layers = k), the random-budget model as hollow
diamonds, and the no-graph MLP and random forest as reference lines.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HOPS = {1: ("#2a78d6", "o"), 2: ("#eb6834", "s"), 3: ("#1baf7a", "^")}
REFERENCE = "#52514e"
TEXT = "#0b0b0b"
MUTED = "#8a8985"


def load():
    final = pd.read_csv("results/final.csv")
    grid = pd.read_csv("results/grid.csv")
    # (1, 10) in final.csv used 2 layers; the grid reran it with layers = hops
    gnn = pd.concat([final[final.budget.isin(["k=2, f=10", "k=2, f=all"])
                           & final.model.str.startswith("RelGNN")], grid])
    gnn["k"] = gnn.budget.str.extract(r"k=(\d)").astype(int)
    return final, gnn, pd.read_csv("results/random_budget.csv")


def reference_line(ax, row, style, label, band=False):
    mean, std = 100 * row.balanced_accuracy_mean, 100 * row.balanced_accuracy_std
    if band:
        ax.axhspan(mean - std, mean + std, color=REFERENCE, alpha=0.07, lw=0)
    ax.axhline(mean, color=REFERENCE, lw=1.2, ls=style)
    return Line2D([], [], color=REFERENCE, lw=1.2, ls=style, label=label)


def main():
    final, gnn, rand = load()
    plt.rcParams.update({"font.size": 9, "font.family": "serif",
                         "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(5.6, 3.8))

    refs = [reference_line(ax, final[final.model == "MLP"].iloc[0], (0, (1, 2)),
                           "MLP, no graph (± std band)", band=True),
            reference_line(ax, final[final.model == "RandomForest"].iloc[0], (0, (4, 3)),
                           "random forest, no graph")]

    for k, (color, marker) in HOPS.items():
        rows = gnn[gnn.k == k].sort_values("avg_cost_mean")
        ax.errorbar(rows.avg_cost_mean, 100 * rows.balanced_accuracy_mean,
                    yerr=100 * rows.balanced_accuracy_std, color=color, lw=1.8,
                    marker=marker, ms=6, mec="white", mew=1.2, capsize=2.5, elinewidth=1,
                    zorder=3, label=f"RelGNN, {k} hop{'s' if k > 1 else ''}")

    # nudged right so the diamonds don't sit on the fixed-budget points
    ax.errorbar(rand.avg_cost_mean * 1.25, 100 * rand.balanced_accuracy_mean,
                yerr=100 * rand.balanced_accuracy_std, ls="none", marker="D", ms=6,
                mfc="white", mec=TEXT, mew=1.3, ecolor=TEXT, elinewidth=1, capsize=2.5,
                zorder=4, label="RelGNN trained on random budgets")

    ax.set_xscale("log")
    ax.set_xlim(3, 2.5e4)
    ax.set_ylim(87.3, 92.6)
    ax.set_xlabel("Average accounts fetched per target (log scale)")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.grid(axis="y", color=MUTED, alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + refs, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              fontsize=7.5, frameon=False, labelcolor=TEXT, ncol=3)

    fig.tight_layout()
    fig.savefig("results/budget_vs_cost.pdf")
    fig.savefig("results/budget_vs_cost.png", dpi=300)

    plot_models(final, gnn, rand)


MODELS = {"RelGNN (ours)": ("#4a3aa7", "o"), "BotRGCN": ("#eda100", "s"),
          "RGT": ("#e87ba4", "^")}
SHARED = ["k=1, f=10", "k=2, f=10", "k=2, f=all"]


def plot_models(final, gnn, rand):
    """RelGNN vs. the published GNNs at the budgets they share."""
    base = pd.read_csv("results/gnn_baselines.csv")
    series = {"RelGNN (ours)": gnn[gnn.budget.isin(SHARED)],
              "BotRGCN": base[base.model.str.startswith("BotRGCN")],
              "RGT": base[base.model.str.startswith("RGT")]}

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    refs = [reference_line(ax, final[final.model == "MLP"].iloc[0], (0, (1, 2)),
                           "MLP, no graph (± std band)", band=True),
            reference_line(ax, final[final.model == "RandomForest"].iloc[0], (0, (4, 3)),
                           "random forest, no graph")]
    for (name, rows), shift in zip(series.items(), [1.0, 0.88, 1.13]):
        color, marker = MODELS[name]
        rows = rows.sort_values("avg_cost_mean")
        # small horizontal shifts keep the error bars from overlapping
        x, y = rows.avg_cost_mean * shift, 100 * rows.balanced_accuracy_mean
        ax.errorbar(x, y, yerr=100 * rows.balanced_accuracy_std, color=color, lw=1.8,
                    marker=marker, ms=6, mec="white", mew=1.2, capsize=2.5, elinewidth=1,
                    zorder=3, label=name)
        ax.annotate(name, (x.iloc[-1], y.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=TEXT)
    ax.errorbar(rand.avg_cost_mean * 1.3, 100 * rand.balanced_accuracy_mean,
                yerr=100 * rand.balanced_accuracy_std, ls="none", marker="D", ms=6,
                mfc="white", mec=TEXT, mew=1.3, ecolor=TEXT, elinewidth=1, capsize=2.5,
                zorder=4, label="RelGNN trained on random budgets")

    ax.set_xscale("log")
    ax.set_xlim(5, 5e4)
    ax.set_ylim(85.5, 92.6)
    ax.set_xlabel("Average accounts fetched per target (log scale)")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.grid(axis="y", color=MUTED, alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + refs, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              fontsize=7.5, frameon=False, labelcolor=TEXT, ncol=3)
    fig.tight_layout()
    fig.savefig("results/models_vs_cost.pdf")
    fig.savefig("results/models_vs_cost.png", dpi=300)


if __name__ == "__main__":
    main()
