"""Draw claim 1: how the variance is arranged as questions need longer reasoning.

Run `uv run claims/plot.py` to write `claims/figure.png` and `claims/readings.png` from
`claims/results/length.csv`, which `uv run claims/main.py` writes. The first has the three
readings the claim rests on. The second has every reading, Cohesion among them.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
MODELS = {  # folder prefix: (name, colour), colours as in toy/plot.py
    "claude-sonnet-4": ("Claude Sonnet 4", "#2a78d6"),
    "o3": ("o3-mini", "#eb6834"),
    "o4-mini": ("o4-mini", "#1baf7a"),
}
PANELS = [  # column, title, note
    ("error_incoherence", "Error incoherence rises", "the paper's finding"),
    ("camps", "The runs split into more camps", "1 is one camp, 4 is an even split"),
    (
        "wrong_agreement",
        "Wrong runs agree less",
        "share on one wrong option",
    ),
]
READINGS = [  # column, title, note
    ("accuracy", "Accuracy", "share of runs that are right"),
    ("error_incoherence", "Error incoherence", "the paper's measure"),
    ("incoherence", "Incoherence", "mean over questions"),
    ("certainty", "Certainty", "how sure each run is"),
    ("cohesion", "Cohesion", "raw"),
    ("cohesion_above_chance", "Cohesion above chance", "less a shuffled baseline"),
    ("camps", "Camps", "1 is one camp, 4 is an even split"),
    ("wrong_agreement", "Wrong answer agreement", "share on one wrong option"),
]
HERE = Path(__file__).parent


def lines():
    """Return {(model, budget): rows} from the claim 1 results, in fifth order."""
    out = {}
    with (HERE / "results" / "length.csv").open() as fh:
        for row in csv.DictReader(fh):
            out.setdefault((row["model"], row["budget"]), []).append(row)
    return out


def draw(name, panels, shape, size, heading, note, note_y, layout):
    """Draw one panel per reading, with one line per model and reasoning budget."""
    fig, axes = plt.subplots(*shape, figsize=size, facecolor=SURFACE)
    data = lines()
    for ax, (column, title, note_) in zip(axes.flat, panels, strict=True):
        for (model, _), rows in data.items():
            ax.plot(
                range(1, 6), [float(r[column]) for r in rows],
                color=MODELS[model][1], linewidth=1.6, alpha=0.75, marker="o", markersize=3.5,
            )  # fmt: skip
        if column == "wrong_agreement":
            chance = [float(r["wrong_agreement_chance"]) for rows in data.values() for r in rows]
            ax.axhline(sum(chance) / len(chance), color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.text(
                5, sum(chance) / len(chance) + 0.015, "chance", color=MUTED, fontsize=10, ha="right"
            )
            ax.set_ylim(0.3, 1.02)
        if column == "cohesion_above_chance":
            ax.axhline(0, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.text(1, 0.008, "chance", color=MUTED, fontsize=10, ha="left")
        ax.set_facecolor(SURFACE)
        ax.tick_params(length=0, colors=MUTED, labelsize=10)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#d8d7d2")
        ax.grid(axis="y", color="#e9e8e4", linewidth=0.8)
        ax.set_xticks([1, 3, 5])
        ax.set_xticklabels(["shortest fifth", "middle", "longest fifth"])
        for label, align in zip(ax.get_xticklabels(), ["left", "center", "right"], strict=True):
            label.set_horizontalalignment(align)
        ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=24)
        ax.text(0, 1.03, note_, transform=ax.transAxes, color=MUTED, fontsize=10.5)
    handles = [plt.Line2D([], [], color=c, linewidth=2.2) for _, c in MODELS.values()]
    fig.legend(
        handles, [name for name, _ in MODELS.values()],
        title="One line for each reasoning budget",
        loc="lower center", ncol=3, frameon=False, fontsize=11, labelcolor=INK, title_fontsize=10.5,
    )  # fmt: skip
    fig.suptitle(heading, x=0.035, ha="left", color=INK, fontsize=15, fontweight="bold")
    fig.text(0.035, note_y, note, color=MUTED, fontsize=11)
    fig.subplots_adjust(left=0.045, right=0.985, **layout)
    fig.savefig(HERE / name, dpi=170, facecolor=SURFACE)
    print(HERE / name)


def main():
    """Draw the three readings claim 1 rests on, then every reading."""
    draw(
        "figure.png", PANELS, (1, 3), (12, 4.9),
        "GPQA questions sorted by how long the model reasons on them",
        "448 questions in fifths, 40 runs each, from the Hot Mess paper's public runs",
        0.895, {"top": 0.74, "bottom": 0.21, "wspace": 0.2},
    )  # fmt: skip
    draw(
        "readings.png", READINGS, (2, 4), (14, 7.8),
        "Every reading against how long the model reasons",
        "448 GPQA questions in fifths, 40 runs each. Top row: how much the runs disagree. "
        "Bottom row: how the disagreement is arranged.",
        0.93, {"top": 0.82, "bottom": 0.14, "wspace": 0.22, "hspace": 0.52},
    )  # fmt: skip


if __name__ == "__main__":
    main()
