"""Draw what Cohesion follows from question to question, and how every reading moves together.

Run `uv run validity/plot.py` to write `validity/figure.png` and `validity/correlations.png`
from the per-question CSVs in `real/results/`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from main import BUDGETS, config_name, rank_correlation, read, with_above

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"  # colours as in toy/plot.py
SHOWN = [  # model, budget, name, colour
    ("claude-sonnet-4", "1k", "Claude Sonnet 4 at 1k", BLUE),
    ("o4-mini", "medium", "o4-mini at medium", GREEN),
]
PANELS = [  # x column, y column, x label, title
    ("length", "cohesion", "reasoning length, tokens", "Cohesion against reasoning length"),
    ("certainty", "cohesion", "certainty", "Cohesion against certainty"),
    ("camps", "above", "camps", "Cohesion above chance against camps"),
]
READINGS = [  # column, label
    ("length", "Reasoning length"),
    ("accuracy", "Accuracy"),
    ("brier_variance", "Variance (Brier)"),
    ("incoherence", "Incoherence"),
    ("camps", "Camps"),
    ("certainty", "Certainty"),
    ("cohesion", "Cohesion"),
    ("above", "Cohesion above chance"),
    ("agree", "Wrong answer agreement"),
]
GROUPS = 5  # equal groups of questions for the median line
HERE = Path(__file__).parent


def config(model, budget):
    """Return one config's readings for the questions that vary, with the derived columns."""
    c = with_above(read(config_name(model, budget)))
    # Wrong answer agreement needs two wrong runs to mean anything.
    agree = np.where(c["wrong"] >= 2, c["wrong_modal"] / np.maximum(c["wrong"], 1), np.nan)
    return c | {"agree": agree}


def heading(fig, text, note, x=0.035):
    """Give a figure a bold title with a muted note under it."""
    fig.text(x, 0.975, text, color=INK, fontsize=15, fontweight="bold", va="top")
    fig.text(x, 0.935, note, color=MUTED, fontsize=11, va="top", linespacing=1.4)


def scatter():
    """Draw each question's Cohesion against length, certainty and camps, for two models."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), facecolor=SURFACE)
    counts = []
    for row, (model, budget, name, colour) in zip(axes, SHOWN, strict=True):
        c = config(model, budget)
        counts.append(f"{len(c['cohesion'])} for {name.split(' at ')[0]}")
        for ax, (x, y, label, title) in zip(row, PANELS, strict=True):
            ax.scatter(c[x], c[y], s=16, color=colour, alpha=0.4, linewidths=0)
            groups = np.array_split(np.argsort(c[x]), GROUPS)
            ax.plot(
                [np.median(c[x][g]) for g in groups], [np.median(c[y][g]) for g in groups],
                color=INK, linewidth=1.8, marker="o", markersize=5,
            )  # fmt: skip
            ax.set_facecolor(SURFACE)
            ax.tick_params(length=0, colors=MUTED, labelsize=10)
            for side, spine in ax.spines.items():
                spine.set_visible(side == "bottom")
                spine.set_color("#d8d7d2")
            ax.grid(color="#e9e8e4", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=24)
            note = f"{name}, rank correlation {rank_correlation(c[x], c[y]):+.2f}"
            ax.text(0, 1.03, note, transform=ax.transAxes, color=MUTED, fontsize=10.5)
            ax.set_xlabel(label, color=MUTED, fontsize=10.5)
            if x == "length":
                ax.set_xscale("log")
                lo, hi = c[x].min() * 0.9, c[x].max() * 1.1
                ticks = [t for t in (500, 1000, 2000, 5000, 10000) if lo <= t <= hi]
                ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
                ax.set_xticks([], minor=True)
            if y == "above":
                ax.axhline(0, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    heading(
        fig, "What Cohesion follows, question by question",
        "Each dot is one GPQA question where the model's 40 runs disagree, "
        f"{' and '.join(counts)}.\nThe black line joins the medians of five equal groups.",
    )  # fmt: skip
    fig.subplots_adjust(left=0.045, right=0.985, top=0.81, bottom=0.08, wspace=0.16, hspace=0.5)
    fig.savefig(HERE / "figure.png", dpi=170, facecolor=SURFACE)
    print(HERE / "figure.png")


def correlations():
    """Draw the rank correlation between every pair of readings, as a mean over the 11 configs."""
    grids = []
    for model, budgets in BUDGETS.items():
        for budget in budgets:
            c = config(model, budget)
            grid = np.zeros((len(READINGS), len(READINGS)))
            for i, (a, _) in enumerate(READINGS):
                for j, (b, _) in enumerate(READINGS):
                    both = ~np.isnan(c[a]) & ~np.isnan(c[b])
                    grid[i, j] = 0 if i == j else rank_correlation(c[a][both], c[b][both])
            grids.append(grid)
    mean = np.mean(grids, 0)
    fig, ax = plt.subplots(figsize=(10.2, 8.4), facecolor=SURFACE)
    ramp = LinearSegmentedColormap.from_list("two", ["#b4451a", ORANGE, "#ecebe7", BLUE, "#174a8a"])
    ax.imshow(mean, cmap=ramp, vmin=-1, vmax=1)
    for i in range(len(READINGS)):
        for j in range(len(READINGS)):
            if i != j:
                ax.text(
                    j, i, f"{mean[i, j]:+.2f}", ha="center", va="center", fontsize=10.5,
                    color="white" if abs(mean[i, j]) > 0.55 else INK,
                )  # fmt: skip
    labels = [label for _, label in READINGS]
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0, colors=INK, labelsize=10.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    heading(
        fig, "How the readings move together, question by question",
        "Rank correlation across the questions where a model's runs disagree, as a mean over "
        "the 11 configs.\nBlue pairs rise together. Orange pairs move in opposite directions.",
        x=0.03,
    )  # fmt: skip
    fig.subplots_adjust(left=0.2, right=0.98, top=0.86, bottom=0.16)
    fig.savefig(HERE / "correlations.png", dpi=170, facecolor=SURFACE)
    print(HERE / "correlations.png")
    for j, (_, label) in enumerate(READINGS[1:], 1):
        values = [grid[0, j] for grid in grids]
        print(f"length and {label:24} {mean[0, j]:+.2f}, {min(values):+.2f} to {max(values):+.2f}")
    for a, b in (("brier_variance", "incoherence"), ("certainty", "cohesion"), ("camps", "agree")):
        i, j = ([k for k, _ in READINGS].index(name) for name in (a, b))
        print(f"{a} and {b}: {mean[i, j]:+.2f}")


if __name__ == "__main__":
    scatter()
    correlations()
