"""Plot balanced accuracy (mean ± std) against average fetch cost (log scale).

budget_vs_cost: one line per number of hops k (layers = k), the random-budget model
as hollow diamonds. models_vs_cost: RelGNN against RGT and BotRGCN at the budgets
they share. budget_and_models: both as two panels with a shared y-axis. The no-graph
MLP and random forest are reference lines everywhere.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HOPS = {1: ("#2a78d6", "o"), 2: ("#eb6834", "s"), 3: ("#1baf7a", "^")}
MODELS = {"RelGNN (ours)": ("#4a3aa7", "o"), "BotRGCN": ("#eda100", "s"),
          "RGT": ("#e87ba4", "^")}
SHARED = ["k=1, f=10", "k=2, f=10", "k=2, f=all"]
REFERENCE = "#52514e"
TEXT = "#0b0b0b"
MUTED = "#8a8985"
ERRORBAR = dict(lw=1.8, ms=6, mec="white", mew=1.2, capsize=2.5, elinewidth=1, zorder=3)
DIAMOND = dict(ls="none", marker="D", ms=6, mfc="white", mec=TEXT, mew=1.3, ecolor=TEXT,
               elinewidth=1, capsize=2.5, zorder=4, label="RelGNN trained on random budgets")


def load():
    final = pd.read_csv("results/final.csv")
    grid = pd.read_csv("results/grid.csv")
    # (1, 10) in final.csv used 2 layers; the grid reran it with layers = hops
    gnn = pd.concat([final[final.budget.isin(["k=2, f=10", "k=2, f=all"])
                           & final.model.str.startswith("RelGNN")], grid])
    gnn["k"] = gnn.budget.str.extract(r"k=(\d)").astype(int)
    base = pd.read_csv("results/gnn_baselines.csv")
    return final, gnn, pd.read_csv("results/random_budget.csv"), base


def reference_line(ax, row, style, label, band=False):
    mean, std = 100 * row.balanced_accuracy_mean, 100 * row.balanced_accuracy_std
    if band:
        ax.axhspan(mean - std, mean + std, color=REFERENCE, alpha=0.07, lw=0)
    ax.axhline(mean, color=REFERENCE, lw=1.2, ls=style)
    return Line2D([], [], color=REFERENCE, lw=1.2, ls=style, label=label)


def references(ax, final):
    return [reference_line(ax, final[final.model == "MLP"].iloc[0], (0, (1, 2)),
                           "MLP, no graph (± std band)", band=True),
            reference_line(ax, final[final.model == "RandomForest"].iloc[0], (0, (4, 3)),
                           "random forest, no graph")]


def draw_grid(ax, gnn, rand, diamonds=True):
    for k, (color, marker) in HOPS.items():
        rows = gnn[gnn.k == k].sort_values("avg_cost_mean")
        ax.errorbar(rows.avg_cost_mean, 100 * rows.balanced_accuracy_mean,
                    yerr=100 * rows.balanced_accuracy_std, color=color, marker=marker,
                    label=f"RelGNN, {k} hop{'s' if k > 1 else ''}", **ERRORBAR)
    if diamonds:
        # nudged right so the diamonds don't sit on the fixed-budget points
        ax.errorbar(rand.avg_cost_mean * 1.25, 100 * rand.balanced_accuracy_mean,
                    yerr=100 * rand.balanced_accuracy_std, **DIAMOND)


def draw_models(ax, gnn, rand, base):
    series = {"RelGNN (ours)": gnn[gnn.budget.isin(SHARED)],
              "BotRGCN": base[base.model.str.startswith("BotRGCN")],
              "RGT": base[base.model.str.startswith("RGT")]}
    for (name, rows), shift in zip(series.items(), [1.0, 0.88, 1.13]):
        color, marker = MODELS[name]
        rows = rows.sort_values("avg_cost_mean")
        # small horizontal shifts keep the error bars from overlapping
        x, y = rows.avg_cost_mean * shift, 100 * rows.balanced_accuracy_mean
        ax.errorbar(x, y, yerr=100 * rows.balanced_accuracy_std, color=color, marker=marker,
                    label=name, **ERRORBAR)
        ax.annotate(name, (x.iloc[-1], y.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=TEXT)
    ax.errorbar(rand.avg_cost_mean * 1.3, 100 * rand.balanced_accuracy_mean,
                yerr=100 * rand.balanced_accuracy_std, **DIAMOND)


def style(ax, xlim, ylim, ylabel=True):
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Average accounts fetched per target (log scale)")
    if ylabel:
        ax.set_ylabel("Balanced accuracy (%)")
    ax.grid(axis="y", color=MUTED, alpha=0.25, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"results/{name}.pdf")
    fig.savefig(f"results/{name}.png", dpi=300)


def main():
    final, gnn, rand, base = load()
    plt.rcParams.update({"font.size": 9, "font.family": "serif",
                         "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    legend = dict(loc="upper center", fontsize=7.5, frameon=False, labelcolor=TEXT, ncol=3)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    refs = references(ax, final)
    draw_grid(ax, gnn, rand)
    style(ax, (3, 2.5e4), (87.3, 92.6))
    ax.legend(handles=ax.get_legend_handles_labels()[0] + refs, bbox_to_anchor=(0.5, -0.2),
              **legend)
    save(fig, "budget_vs_cost")

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    refs = references(ax, final)
    draw_models(ax, gnn, rand, base)
    style(ax, (5, 5e4), (85.5, 92.6))
    ax.legend(handles=ax.get_legend_handles_labels()[0] + refs, bbox_to_anchor=(0.5, -0.2),
              **legend)
    save(fig, "models_vs_cost")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    refs = references(left, final)
    references(right, final)
    draw_grid(left, gnn, rand, diamonds=False)
    draw_models(right, gnn, rand, base)
    style(left, (3, 2.5e4), (85.5, 92.6))
    style(right, (5, 5e4), (85.5, 92.6), ylabel=False)
    left.set_title("(a) RelGNN at every budget", fontsize=9, color=TEXT, loc="left")
    right.set_title("(b) Compared with published GNNs", fontsize=9, color=TEXT, loc="left")
    handles = left.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0] + refs
    fig.legend(handles=handles, bbox_to_anchor=(0.5, 0.01),
               **{**legend, "loc": "lower center", "ncol": 4})
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig("results/budget_and_models.pdf")
    fig.savefig("results/budget_and_models.png", dpi=300)


if __name__ == "__main__":
    main()
