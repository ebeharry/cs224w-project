"""Diagram of a neighborhood budget (k=2, f=2): which accounts actually get fetched."""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FETCHED = "#2a78d6"
SKIPPED = "#d6d5d0"
TARGET = "#eb6834"
TEXT = "#0b0b0b"
MUTED = "#8a8985"


def main():
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    for radius, label in [(1.0, "1 hop"), (2.0, "2 hops")]:
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls=(0, (2, 3)), color=MUTED, lw=0.8))
        ax.text(0, radius + 0.08, label, ha="center", va="bottom", fontsize=8, color=MUTED)

    # 4 neighbors at hop 1, each with 3 neighbors at hop 2; f=2 keeps 2 per node
    hop1 = [math.radians(a) for a in (45, 135, 225, 315)]
    kept1 = {0, 2}
    for i, a in enumerate(hop1):
        x1, y1 = math.cos(a), math.sin(a)
        keep = i in kept1
        ax.plot([0, x1], [0, y1], color=FETCHED if keep else SKIPPED, lw=1.6 if keep else 1,
                ls="-" if keep else (0, (3, 2)), zorder=1)
        for j, da in enumerate((-24, 0, 24)):
            b = a + math.radians(da)
            x2, y2 = 2 * math.cos(b), 2 * math.sin(b)
            keep2 = keep and j < 2  # neighbors of skipped accounts are never reached
            ax.plot([x1, x2], [y1, y2], color=FETCHED if keep2 else SKIPPED,
                    lw=1.6 if keep2 else 1, ls="-" if keep2 else (0, (3, 2)), zorder=1)
            ax.scatter(x2, y2, s=150, color=FETCHED if keep2 else SKIPPED, edgecolor="white",
                       lw=1.5, zorder=2)
        ax.scatter(x1, y1, s=170, color=FETCHED if keep else SKIPPED, edgecolor="white",
                   lw=1.5, zorder=2)
    ax.scatter(0, 0, s=260, color=TARGET, edgecolor="white", lw=1.5, zorder=3)
    ax.text(0, -0.28, "target", ha="center", va="top", fontsize=8, color=TEXT)

    handles = [Line2D([], [], marker="o", ls="none", ms=8, color=TARGET, label="account to classify"),
               Line2D([], [], marker="o", ls="none", ms=8, color=FETCHED, label="fetched (6)"),
               Line2D([], [], marker="o", ls="none", ms=8, color=SKIPPED, label="not fetched (10)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3,
              frameon=False, fontsize=7.5, labelcolor=TEXT, handletextpad=0.3, columnspacing=1)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("results/budget_diagram.pdf")
    fig.savefig("results/budget_diagram.png", dpi=300)


if __name__ == "__main__":
    main()
