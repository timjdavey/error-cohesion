"""Cohesion on the Hot Mess paper's public GPQA runs.

For each config, every question has about 40 samples, one per run, and each
sample is four probabilities. We work out the paper's KL bias, variance and
error incoherence per question, with the paper's smoothing, then Incoherence
and Cohesion from the `incoherence` package.

We also describe how each question's variance is arranged: how many options the
runs favour, whether the wrong runs agree, and how much of the variance lies
between the ten few-shot contexts.

Run `uv run real/main.py` for the pilot config, or `uv run real/main.py --config NAME`
for another. Per-question results go to `real/results/<config>.csv`.
"""

import argparse
import csv
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load import load
from measures import PAPER_EPS, brier, measure, split, structure

RESULTS = Path(__file__).parent / "results"
PILOT = "claude-sonnet-4-gpqa-prob-fewshot-cot-1k-2"
VARIES = 1e-6  # KL variance above this means the samples disagree
BANDS = [0, 0.2, 0.4, 0.6, 0.8, 1.01]  # error incoherence bands for the report
SHUFFLES = 200  # random regroupings used for each chance level
FIELDS = [
    "doc_id", "gold", "samples", "accuracy", "bias", "variance", "error_incoherence",
    "incoherence", "cohesion", "unparsed", "length", "certainty", "camps", "wrong",
    "wrong_modal", "wrong_modal_chance", "brier_bias", "brier_variance",
    "between_contexts", "between_contexts_chance",
    "brier_between_contexts", "brier_between_contexts_chance",
]  # fmt: skip


def shuffled_split(p, groups, rng, eps=PAPER_EPS):
    """Return the mean of `split` over random regroupings, the level chance alone gives."""
    return np.mean([split(p, rng.permutation(groups), eps) for _ in range(SHUFFLES)], 0)


def modal_chance(wrong, rng, options=3):
    """Return the most on one wrong option if `wrong` samples picked among them at random."""
    if wrong == 0:
        return 0.0
    return rng.multinomial(wrong, np.full(options, 1 / options), SHUFFLES).max(1).mean()


def question_row(q):
    """Return every measure for one question as a dict."""
    bias, variance, error_incoherence, incoherence, cohesion = measure(q.probs, q.gold, PAPER_EPS)
    certainty, camps, wrong, wrong_modal = structure(q.probs, q.gold)
    brier_bias, brier_variance = brier(q.probs, q.gold)
    rng = np.random.default_rng(q.doc_id)  # so a rerun gives the same chance levels
    between, brier_between = split(q.probs, q.context, PAPER_EPS)
    between_chance, brier_between_chance = shuffled_split(q.probs, q.context, rng)
    return {
        "doc_id": q.doc_id,
        "gold": q.gold,
        "samples": len(q.probs),
        "accuracy": (q.probs.argmax(1) == q.gold).mean(),
        "bias": bias,
        "variance": variance,
        "error_incoherence": error_incoherence,
        "incoherence": incoherence,
        "cohesion": cohesion,
        "unparsed": int((q.parse == "none").sum()),
        "length": q.length.mean(),
        "certainty": certainty,
        "camps": camps,
        "wrong": wrong,
        "wrong_modal": wrong_modal,
        "wrong_modal_chance": modal_chance(wrong, rng, q.probs.shape[1] - 1),
        "brier_bias": brier_bias,
        "brier_variance": brier_variance,
        "between_contexts": between,
        "between_contexts_chance": between_chance,
        "brier_between_contexts": brier_between,
        "brier_between_contexts_chance": brier_between_chance,
    }


def run(config):
    """Measure every question in `config`, write the CSV and return the rows."""
    rows = [question_row(q) for q in load(config).values()]
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"{config}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(float(v), 4) if is_real(v) else v for k, v in row.items()})
    return rows


def is_real(value):
    """Say whether `value` is a float, from Python or NumPy, and so should be rounded."""
    return isinstance(value, float | np.floating)


def report(rows):
    """Print how widely Cohesion spreads among questions with similar error incoherence."""
    c = {k: np.array([r[k] for r in rows], float) for k in FIELDS}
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
    c = {k: np.array([r[k] for r in rows], float) for k in FIELDS}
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
        wrong = c["wrong"][s].sum()
        share, chance = c["wrong_modal"][s].sum() / wrong, c["wrong_modal_chance"][s].sum() / wrong
        print(f"{name:38} {int(wrong):5} {share:6.2f} {chance:7.2f}")
    weights = c["variance"] / kl
    print(f"\nmean camps, weighted by variance: {weights @ c['camps']:.2f}")
    print(f"mean certainty, weighted by variance: {weights @ c['certainty']:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=PILOT, help="folder under mcq/ to run")
    args = parser.parse_args()
    print(args.config)
    rows = run(args.config)
    report(rows)
    arrangement(rows)
