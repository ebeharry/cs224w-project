"""Figures for the analysis: hop attention of the JK model and bot homophily per relation."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TEXT = "#0b0b0b"
MUTED = "#8a8985"
REFERENCE = "#52514e"
# one hue, darker = closer to the account itself
HOP_COLORS = ["#184f95", "#5598e7", "#b7d3f6"]
HOP_LABELS = ["own features", "1-hop neighbors", "2+ hops"]
BOT_SHARE = 100 * 2748 / 10199  # bots among all MGTAB accounts


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)


def plot_attention():
    df = pd.read_csv("results/jk_attention.csv")
    rows, labels = [], []
    for _, r in df.iterrows():
        budget = r.budget.replace("k=", "(").replace(", f=", ", ") + ")"
        for who in ("bot", "human"):
            layers = [r.get(f"attn_{who}_l{i}", 0) for i in range(4)]
            layers = [0 if pd.isna(v) else v for v in layers]
            rows.append([layers[0], layers[1], sum(layers[2:])])
            labels.append(f"{budget}  {'bots' if who == 'bot' else 'humans'}")

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    y = [i + (i // 2) * 0.6 for i in range(len(rows))]  # gap between budgets
    left = [0.0] * len(rows)
    for part in range(3):
        widths = [100 * r[part] for r in rows]
        ax.barh(y, widths, left=left, height=0.8, color=HOP_COLORS[part], edgecolor="white",
                linewidth=1.5, label=HOP_LABELS[part])
        for yi, l, w in zip(y, left, widths):
            if w >= 8:
                ax.text(l + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=7.5,
                        color="white" if part < 2 else TEXT)
        left = [l + w for l, w in zip(left, widths)]

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the jumping-knowledge weight (%)", color=TEXT)
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, frameon=False,
              fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig("results/hop_attention.pdf")
    fig.savefig("results/hop_attention.png", dpi=300)


def plot_homophily():
    df = pd.read_csv("results/homophily.csv")
    base = BOT_SHARE
    df = df[df.relation != "all"]
    names = {"URL": "shared URL", "hashtag": "shared hashtag"}

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    y = range(len(df))
    ax.barh(y, 100 * df.bot_nbrs_of_bots, height=0.6, color="#2a78d6")
    for yi, v in zip(y, 100 * df.bot_nbrs_of_bots):
        ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=TEXT)
    ax.axvline(base, color=REFERENCE, lw=1.2, ls=(0, (4, 3)))
    ax.text(base + 0.8, -0.75, f"all accounts: {base:.0f}% bots", fontsize=7.5,
            color=REFERENCE, va="center")
    ax.set_yticks(list(y))
    ax.set_yticklabels([names.get(r, r) for r in df.relation], fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    ax.set_ylim(len(df) - 0.5, -1.2)
    ax.set_xlabel("Share of a bot's neighbors that are bots (%)", color=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig("results/homophily.pdf")
    fig.savefig("results/homophily.png", dpi=300)


if __name__ == "__main__":
    plot_attention()
    plot_homophily()
