"""Draw where a model's wrong runs go, and how often two models share a top wrong option.

Run `uv run wrong/plot.py` to write `wrong/figure.png`, `wrong/pairs.png` and
`wrong/mmlu.png`. It reads `real/results/` and the pairs CSVs in `wrong/results/`,
which `uv run wrong/main.py --rebuild` writes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from main import MMLU_MODELS, MODELS, STRONG, agreement, pairs, read

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#dddcd7"  # colours as in toy/plot.py
SHOWN = "claude-sonnet-4-gpqa-prob-fewshot-cot-1k-2"
HERE = Path(__file__).parent


def frame(ax, grid=None):
    """Strip an axis back to its bottom rule, with an optional faint grid."""
    ax.set_facecolor(SURFACE)
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color("#d8d7d2")
    if grid:
        ax.grid(axis=grid, color="#e9e8e4", linewidth=0.8)
    ax.set_axisbelow(True)


def heading(ax, text, note):
    """Give an axis a bold title with a muted note under it."""
    ax.set_title(text, color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=24)
    ax.text(0, 1.03, note, transform=ax.transAxes, color=MUTED, fontsize=10.5)


def stack(ax, top, other):
    """Fill one bar for each question: top wrong option, other wrong options, then right."""
    order = np.lexsort((-top, -(top + other)))
    top, other = np.append(top[order], 0), np.append(other[order], 0)
    x = np.arange(len(top))
    ax.fill_between(x, 0, top, step="post", color=ORANGE, linewidth=0)
    ax.fill_between(x, top, top + other, step="post", color=BLUE, linewidth=0)
    ax.fill_between(x, top + other, 1, step="post", color=GREY, linewidth=0)
    split = int(np.argmax(top + other < 0.5))  # the first question where most runs are right
    ax.plot([split, split], [0, 1], color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(split + 6, 0.965, "most runs right \u2192", color=INK, fontsize=10, va="top")
    ax.text(6, 0.025, "top wrong option", color="white", fontsize=10.5, fontweight="bold")
    ax.text(len(x) - 28, 0.32, "right answer", color=MUTED, fontsize=10.5, ha="right")
    ax.set_xlim(0, len(x) - 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xticks([0, len(x) - 1], ["most wrong runs", "no wrong runs"])
    for tick, align in zip(ax.get_xticklabels(), ["left", "right"], strict=True):
        tick.set_horizontalalignment(align)
    ax.set_xlabel(
        f"{len(x) - 1} questions, sorted by share of wrong runs",
        color=MUTED, fontsize=10.5, labelpad=2,
    )  # fmt: skip
    frame(ax)


def figure():
    """Draw a mess beside the model's own wrong runs, then how often models share them."""
    c = read(SHOWN)
    rng = np.random.default_rng(0)
    runs, wrong = c["samples"], c["wrong"].astype(int)
    every, right = agreement(c), agreement(c, c["accuracy"] > 0.5)
    # The mess: the same wrong runs, each picking one of the three wrong options at random.
    mess = np.array([rng.multinomial(n, [1 / 3] * 3).max() for n in wrong])
    fig, axes = plt.subplots(
        1, 3, figsize=(13.5, 5.9), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1, 0.92]}
    )
    stack(axes[0], mess / runs, (wrong - mess) / runs)
    heading(
        axes[0], f"A mess: {every[1]:.0%} of wrong runs agree",
        "simulated: wrong runs pick a wrong option at random",
    )  # fmt: skip
    axes[0].text(6, 0.555, "other wrong\noptions", color="white", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("share of each question's 40 runs", color=MUTED, fontsize=10.5)
    stack(axes[1], c["wrong_modal"] / runs, (wrong - c["wrong_modal"]) / runs)
    heading(
        axes[1], f"The model: {every[0]:.0%} of wrong runs agree",
        "Claude Sonnet 4 at 1k, the paper's runs",
    )  # fmt: skip

    table = pairs()
    strong = [table[a, b] for i, a in enumerate(STRONG) for b in STRONG[i + 1 :]]
    same = [s for _, s, _ in strong]
    bars = [
        ("The same model, two halves of its runs", np.mean([table[m, m][1] for m in STRONG]), ORANGE),
        ("Two different models", np.mean(same), ORANGE),
        ("Chance", np.mean([chance for _, _, chance in strong]), GREY),
    ]  # fmt: skip
    ax = axes[2]
    for y, (name, value, colour) in enumerate(bars):
        ax.barh(y, value, height=0.3, color=colour, linewidth=0)
        ax.text(
            value + 0.02, y, f"{value:.0%}", va="center", color=INK, fontsize=12, fontweight="bold"
        )
        ax.text(0, y + 0.22, name, va="bottom", color=INK, fontsize=10.5)
    ax.set_xlim(0, 1.08)
    ax.set_ylim(-0.75, 2.7)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xlabel(
        f"{', '.join(STRONG[:-1])} and {STRONG[-1]}.\n"
        f"The six pairs run from {min(same):.0%} to {max(same):.0%}.",
        color=MUTED, fontsize=10, labelpad=6, loc="left", linespacing=1.4,
    )  # fmt: skip
    frame(ax, grid="x")
    heading(ax, "Other models share it", "questions with the same top wrong option")

    fig.text(
        0.035, 0.965, "When a model is wrong, it is mostly wrong the same way",
        color=INK, fontsize=15, fontweight="bold", va="top",
    )  # fmt: skip
    fig.text(
        0.035, 0.91,
        "GPQA, 448 questions, from the Hot Mess paper's public runs. Where most runs are right, "
        "the paper scores the wrong runs as variance.\n"
        f"There, {right[0]:.0%} of wrong runs are on the top wrong option, "
        f"against {right[1]:.0%} if they picked at random.",
        color=MUTED, fontsize=11, va="top", linespacing=1.4,
    )  # fmt: skip
    fig.subplots_adjust(left=0.06, right=0.985, top=0.70, bottom=0.15, wspace=0.16)
    fig.savefig(HERE / "figure.png", dpi=170, facecolor=SURFACE)
    print(HERE / "figure.png")


def grid(models, prefix, name, benchmark):
    """Draw the share of questions where each pair of `models` has the same top wrong option."""
    table, names = pairs(prefix), list(models)
    share = np.array([[table[a, b][1] for b in names] for a in names])
    chance = np.mean([table[a, b][2] for a in names for b in names])
    side = 0.7 * len(names)
    fig, ax = plt.subplots(figsize=(side + 2, side + 0.2), facecolor=SURFACE)
    ramp = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#9cc1ee", BLUE, "#174a8a"])
    ax.imshow(share, cmap=ramp, vmin=chance, vmax=0.95)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(
                j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=10.5,
                color="white" if share[i, j] > 0.62 else INK,
                fontweight="bold" if i == j else "normal",
            )  # fmt: skip
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0, colors=INK, labelsize=10.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    height = fig.get_figheight()
    fig.text(
        0.03, 1 - 0.23 / height, "How often two models share a top wrong option",
        color=INK, fontsize=15, fontweight="bold", va="top",
    )  # fmt: skip
    fig.text(
        0.03, 1 - 0.56 / height,
        f"{benchmark} questions where both have 3 or more wrong runs. Chance is {chance:.0%}.\n"
        "The diagonal is one model against itself, on two random halves of its runs.",
        color=MUTED, fontsize=11, va="top", linespacing=1.4,
    )  # fmt: skip
    fig.subplots_adjust(
        left=1.45 / fig.get_figwidth(), right=0.99, top=1 - 1.2 / height, bottom=0.1
    )
    fig.savefig(HERE / name, dpi=170, facecolor=SURFACE)
    print(HERE / name)


if __name__ == "__main__":
    figure()
    grid(MODELS, "", "pairs.png", "GPQA")
    grid(MMLU_MODELS, "mmlu_", "mmlu.png", "MMLU")
