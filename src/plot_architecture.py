"""Diagram of the RelGNN architecture."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TEXT = "#0b0b0b"
MUTED = "#8a8985"
INPUT = "#e8e7e2"
ENCODER = "#cde2fb"
CONV = "#2a78d6"
JK = "#eb6834"
HEAD = "#52514e"


def box(ax, x, y, w, h, label, color, text_color=TEXT, size=8.5, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="white", lw=1.5))
    cy = y + h / 2 + (0.09 if sub else 0)
    ax.text(x + w / 2, cy, label, ha="center", va="center", fontsize=size, color=text_color,
            weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.13, sub, ha="center", va="center", fontsize=7,
                color=text_color)


def arrow(ax, start, end, color=MUTED, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10, color=color,
                                 lw=1.2, ls=ls, shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(9, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.75, 3.75)
    ax.axis("off")

    # inputs and encoders
    box(ax, 0.1, 2.35, 1.5, 0.6, "20 profile", INPUT, sub="followers, age, ...")
    box(ax, 0.1, 0.95, 1.5, 0.6, "768 text", INPUT, sub="LaBSE tweet embedding")
    box(ax, 2.0, 2.35, 1.3, 0.6, "Linear → 64", ENCODER, sub="+ LeakyReLU")
    box(ax, 2.0, 0.95, 1.3, 0.6, "Linear → 64", ENCODER, sub="+ LeakyReLU")
    box(ax, 3.7, 1.55, 1.0, 0.8, "concat", ENCODER, sub="h⁽⁰⁾ ∈ ℝ¹²⁸")
    arrow(ax, (1.6, 2.65), (2.0, 2.65))
    arrow(ax, (1.6, 1.25), (2.0, 1.25))
    arrow(ax, (3.3, 2.65), (3.7, 2.1))
    arrow(ax, (3.3, 1.25), (3.7, 1.8))

    # k relational layers
    xs = [5.1, 6.35]
    for i, x in enumerate(xs):
        box(ax, x, 1.55, 1.0, 0.8, f"RGCNConv {i + 1}", CONV, text_color="white", size=8,
            sub="+ ReLU, dropout")
    ax.text(7.55, 1.95, "…", ha="center", va="center", fontsize=14, color=CONV)
    arrow(ax, (4.7, 1.95), (5.1, 1.95))
    arrow(ax, (6.1, 1.95), (6.35, 1.95))
    arrow(ax, (7.35, 1.95), (7.45, 1.95))
    ax.text(6.1, 1.42, "k layers for a k-hop budget", ha="center", va="top", fontsize=7.5,
            color=CONV, weight="bold")
    ax.text(6.1, 1.18, "per relation r: mean over sampled neighbors · W_r, plus a root term W₀ · h_v",
            ha="center", va="top", fontsize=7, color=TEXT)

    # optional jumping-knowledge readout
    box(ax, 7.8, 2.85, 1.25, 0.65, "JK readout", JK, text_color="white", size=8,
        sub="softmax over layers")
    for x in (4.2, 5.6, 6.85):
        arrow(ax, (x, 2.35), (7.8, 3.15), color=JK, ls=(0, (3, 2)))
    ax.text(5.55, 3.55, "optional: weight h⁽⁰⁾ … h⁽ᵏ⁾ per account (Section: what the model learns)",
            ha="center", fontsize=7, color=JK)

    # head
    box(ax, 8.3, 1.55, 1.6, 0.8, "Linear → 2", HEAD, text_color="white", sub="bot / human")
    arrow(ax, (7.7, 1.95), (8.3, 1.95))
    arrow(ax, (8.45, 2.85), (8.75, 2.35), color=JK)

    fig.tight_layout()
    fig.savefig("results/architecture.pdf")
    fig.savefig("results/architecture.png", dpi=300)


if __name__ == "__main__":
    main()
