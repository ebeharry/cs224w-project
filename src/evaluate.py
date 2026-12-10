"""Classification metrics and the shared results table."""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score)

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
           "macro_precision", "macro_recall", "macro_f1"]
RESULTS_CSV = "results/results.csv"
RESULTS_MD = "results/results.md"


def evaluate(y_true, y_pred):
    """Return a dict with every metric in METRICS.

    Precision, recall and F1 without a prefix are for the bot class (label 1);
    the macro_ versions average over both classes.

    Args:
        y_true: True labels (0 = human, 1 = bot).
        y_pred: Predicted labels.

    Returns:
        Dict mapping each name in METRICS to its value.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def summarize(per_seed):
    """Turn a list of per-seed metric dicts into {metric: (mean, std)}.

    Args:
        per_seed: List of dicts with the same keys, one per seed.

    Returns:
        Dict mapping each key to (mean, population standard deviation) over seeds.
    """
    return {m: (np.mean([r[m] for r in per_seed]), np.std([r[m] for r in per_seed]))
            for m in per_seed[0]}


def save_result(model, budget, summary, num_seeds, path=RESULTS_CSV):
    """Insert or replace one row of the results csv and regenerate its .md table.

    Args:
        model: Model name for the row; with `budget`, the row's key.
        budget: Budget label, e.g. from budget.budget_name.
        summary: Output of `summarize`, which must include "avg_cost".
        num_seeds: Number of seeds behind the summary.
        path: Results csv; the markdown table is written next to it.
    """
    row = {"model": model, "budget": budget, "seeds": num_seeds}
    for m in METRICS + ["avg_cost"]:
        row[f"{m}_mean"], row[f"{m}_std"] = summary[m]

    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(df):
        df = df[~((df.model == model) & (df.budget == budget))]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    write_markdown(df, path[:-4] + ".md")


def write_markdown(df, path=RESULTS_MD):
    """Write the results table as markdown, with metrics in percent as mean ± std.

    Args:
        df: Results table in the format written by `save_result`.
        path: Output markdown file.
    """
    pm = lambda r, m: f"{100 * r[f'{m}_mean']:.2f} ± {100 * r[f'{m}_std']:.2f}"
    lines = ["| Model | Budget | Seeds | Accuracy | Balanced acc. | Bot F1 | Macro F1 | Avg. cost |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.model} | {r.budget} | {r.seeds} | {pm(r, 'accuracy')} | "
                     f"{pm(r, 'balanced_accuracy')} | {pm(r, 'f1')} | {pm(r, 'macro_f1')} | "
                     f"{r.avg_cost_mean:.1f} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
