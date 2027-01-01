"""Cohesion on the Hot Mess paper's public GPQA runs.

For each config, every question has about 40 samples, one per run, and each
sample is four probabilities. We work out the paper's KL bias, variance and
error incoherence per question, with the paper's smoothing, then Incoherence
and Cohesion from the `incoherence` package.

We also describe how each question's variance is arranged: how many options the
runs favour, whether the wrong runs agree, and how much of the variance lies
between the ten few-shot contexts.

Run `uv run real/main.py` for the pilot config, `uv run real/main.py --config NAME`
for another, `uv run real/main.py --all` for every probability config, or
`uv run real/main.py --sizes` for the five Qwen3 model sizes.
Per-question results go to `real/results/<config>.csv`.
"""

import argparse
import csv
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import CONFIGS, QWEN, QWEN_SIZES, load
from measures import PAPER_EPS, pooled, readings, shuffled_split, split

RESULTS = Path(__file__).parent / "results"
PILOT = "claude-sonnet-4-gpqa-prob-fewshot-cot-1k-2"
VARIES = 1e-6  # KL variance above this means the samples disagree
BANDS = [0, 0.2, 0.4, 0.6, 0.8, 1.01]  # error incoherence bands for the report


def question_row(q):
    """Return every measure for one question as a dict."""
    rng = np.random.default_rng(q.doc_id)  # so a rerun gives the same chance levels
    between, brier_between = split(q.probs, q.context, PAPER_EPS)
    between_chance, brier_between_chance = shuffled_split(q.probs, q.context, rng, PAPER_EPS)
    return {
        "doc_id": q.doc_id,
        "gold": q.gold,
        "unparsed": int((q.parse == "none").sum()),
        "length": q.length.mean(),
        **readings(q.probs, q.gold, rng, PAPER_EPS),
        "between_contexts": between,
        "between_contexts_chance": between_chance,
        "brier_between_contexts": brier_between,
        "brier_between_contexts_chance": brier_between_chance,
    }


def run(config, model=None):
    """Measure every question in `config`, write the CSV and return the rows.

    `model` picks one model size from a config that holds several, see `load`.
    """
    rows = [question_row(q) for q in load(config, model).values()]
    RESULTS.mkdir(exist_ok=True)
    name = f"{config}-{model}" if model else config
    with (RESULTS / f"{name}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 4) if is_real(v) else v for k, v in row.items()})
    return rows


def is_real(value):
    """Say whether `value` is a float, from Python or NumPy, and so should be rounded."""
    return isinstance(value, float | np.floating)


def report(rows):
    """Print how widely Cohesion spreads among questions with similar error incoherence."""
    c = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    pooled = c["variance"].sum() / (c["bias"].sum() + c["variance"].sum())
    print(f"pooled error incoherence, the paper's Eq. 2: {pooled:.2f}\n")
    varies = c["variance"] > VARIES
    print(f"{int(varies.sum())} of {len(rows)} questions have samples that disagree\n")
    print(f"{'error incoherence':18} {'questions':>9}  {'cohesion p10':>12} {'p50':>5} {'p90':>5}")
    for lo, hi in pairwise(BANDS):
        s = varies & (c["error_incoherence"] >= lo) & (c["error_incoherence"] < hi)
        p10, p50, p90 = np.quantile(c["cohesion"][s], [0.1, 0.5, 0.9])
        print(
            f"{lo:.1f} to {min(hi, 1):.1f}{'':8} {int(s.sum()):9}  {p10:12.2f} {p50:5.2f} {p90:5.2f}"
        )


def arrangement(rows):
    """Print how the pooled variance is arranged, pooling over questions as the paper does."""
    c = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    kl, br = c["variance"].sum(), c["brier_variance"].sum()
    print(f"\n{'share of pooled variance':34} {'KL':>6} {'Brier':>6}")
    for lo, hi in pairwise([0, 0.4, 0.8, 1.01]):
        s = (c["variance"] > VARIES) & (c["cohesion"] >= lo) & (c["cohesion"] < hi)
        name = f"in questions with Cohesion {lo:.1f} to {min(hi, 1):.1f}"
        print(
            f"{name:34} {c['variance'][s].sum() / kl:6.2f} {c['brier_variance'][s].sum() / br:6.2f}"
        )
    print(
        f"{'between few-shot contexts':34} {c['between_contexts'].sum() / kl:6.2f}"
        f" {c['brier_between_contexts'].sum() / br:6.2f}"
    )
    print(
        f"{'the same by chance':34} {c['between_contexts_chance'].sum() / kl:6.2f}"
        f" {c['brier_between_contexts_chance'].sum() / br:6.2f}"
    )
    print(f"\n{int(c['wrong'].sum())} of {int(c['samples'].sum())} runs favour a wrong option")
    print(f"{'share on the most common wrong option':38} {'runs':>5} {'share':>6} {'chance':>7}")
    groups = {
        "all questions": c["wrong"] > 0,
        "questions where most runs are right": (c["wrong"] > 0) & (c["accuracy"] > 0.5),
    }
    for name, s in groups.items():
        r = pooled({k: v[s] for k, v in c.items()})
        print(
            f"{name:38} {int(c['wrong'][s].sum()):5} {r['wrong_agreement']:6.2f}"
            f" {r['wrong_agreement_chance']:7.2f}"
        )
    r = pooled(c)
    print(f"\nmean Cohesion, weighted by variance: {r['cohesion']:.2f}")
    print(
        f"how far that is above the same with each run's options shuffled: {r['cohesion_above_chance']:+.2f}"
    )
    print(f"mean camps, weighted by variance: {r['camps']:.2f}")
    print(f"mean certainty, weighted by variance: {r['certainty']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PILOT, help="folder under mcq/ to run")
    parser.add_argument("--all", action="store_true", help="run every probability config")
    parser.add_argument("--sizes", action="store_true", help="run the five Qwen3 model sizes")
    args = parser.parse_args()
    jobs = [(config, None) for config in (CONFIGS if args.all else [args.config])]
    if args.sizes:
        jobs = [(QWEN, size) for size in QWEN_SIZES]
    for config, model in jobs:
        print(f"\n{config} {model or ''}")
        rows = run(config, model)
        report(rows)
        arrangement(rows)
