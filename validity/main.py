"""Two checks on Cohesion before we read the Hot Mess paper's findings with it.

The first asks how much of Cohesion is certainty. Runs that are each sure of an
answer read high on Cohesion whether or not they form camps, so we compare each
question's Cohesion with what it reads once every run's options are shuffled.

The second asks how far the pooled readings move with the number of runs. One
config has 320 runs of each question, so we draw 20 or 40 of them many times.

The third asks whether the first check holds for every model. For each config
it gives the share of Cohesion's spread across questions that certainty explains,
that camps explain and that the two explain together. It then asks how much of
the gap in Cohesion between models certainty can account for.

Run `uv run validity/main.py` for the certainty check, which reads the pilot's
CSV from `real/results/`, `uv run validity/main.py --models` for every config,
or `uv run validity/main.py --samples` for the sample size check, which
downloads about 4.5 GB the first time.
"""

import argparse
import csv
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
from load import BUDGETS, CONFIGS, MANY, load
from measures import PAPER_EPS, pooled, readings

VARIES = 1e-6  # KL variance above this means the runs disagree
BANDS = [0, 0.85, 0.95, 0.99, 1.01]  # certainty bands
FEW = 2.5  # fewer camps than this counts as about two
DRAWS = 50  # random draws of runs at each size
SIZES = (20, 40)
BUCKETS = 5  # fifths of questions by reasoning length, as in the claims
SURE = [0, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.99, 0.999, 1.01]  # fine certainty bands
CAMPS = [1, 1.25, 1.5, 2, 2.5, 3, 4.01]  # bands of camps


def read(config, varies=True):
    """Return the per-question CSV for `config` as {column: array}, keeping questions that vary."""
    with (ROOT / "real" / "results" / f"{config}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    c = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return {k: v[c["variance"] > VARIES] for k, v in c.items()} if varies else c


def certainty(config):
    """Print how far certainty alone explains Cohesion, and what is left for camps."""
    c = read(config)
    above = c["cohesion"] - c["cohesion_chance"]
    explained = np.corrcoef(c["cohesion"], c["cohesion_chance"])[0, 1] ** 2
    print(f"{len(above)} questions where the runs disagree")
    print(f"share of the spread in Cohesion that the shuffle explains (r squared): {explained:.2f}")
    print(f"mean Cohesion {c['cohesion'].mean():.2f}, shuffled {c['cohesion_chance'].mean():.2f}\n")
    print(
        f"{'certainty':13} {'questions':>9} {'variance':>9}  "
        f"{'about two camps':>22}  {'three or more camps':>22}"
    )
    print(f"{'':34} {'n':>4} {'Cohesion':>9} {'above':>7}  {'n':>4} {'Cohesion':>9} {'above':>7}")
    for lo, hi in pairwise(BANDS):
        band = (c["certainty"] >= lo) & (c["certainty"] < hi)
        line = f"{lo:.2f} to {min(hi, 1):.2f} {int(band.sum()):9} "
        line += f"{c['variance'][band].sum() / c['variance'].sum():9.2f} "
        for s in (band & (c["camps"] < FEW), band & (c["camps"] >= FEW)):
            line += (
                f" {int(s.sum()):4} {np.median(c['cohesion'][s]):9.2f} {np.median(above[s]):+7.2f} "
            )
        print(line)


def ranks(x):
    """Return the rank of each value, with ties given their mean rank."""
    order = np.argsort(x)
    rank = np.empty(len(x))
    rank[order] = np.arange(len(x))
    _, group, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(group, rank) / count)[group]


def rank_correlation(a, b):
    """Return how closely two readings rise and fall together, from -1 to 1 (Spearman)."""
    return np.corrcoef(ranks(a), ranks(b))[0, 1]


def with_above(c):
    """Add Cohesion above chance to a config's readings, as `above`."""
    return c | {"above": c["cohesion"] - c["cohesion_chance"]}


def explained(y, *xs):
    """Return the share of the spread in `y` that a straight line fit on `xs` explains."""
    design = np.column_stack([np.ones(len(y)), *xs])
    fit = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return 1 - (y - fit).var() / y.var()


def config_name(model, budget):
    """Return the dataset folder for one model and reasoning budget."""
    return f"{model}-gpqa-prob-fewshot-cot-{budget}-2"


def by_model():
    """Print, for every config, how much of Cohesion certainty and camps each explain."""
    print("Questions where the runs disagree. Each share is of the spread in Cohesion across")
    print("questions, from a fit on ranks. 'Only' is what one adds once the other is known.")
    print("The last two columns are rank correlations of Cohesion.\n")
    print(
        f"{'model':16} {'budget':>6} {'questions':>9} {'certainty':>9} {'camps':>6} {'both':>5} "
        f"{'only certainty':>15} {'only camps':>11} {'shuffle':>8} {'length':>7} {'camps':>6}"
    )
    for model, budgets in BUDGETS.items():
        for budget in budgets:
            c = read(config_name(model, budget))
            cohesion, sure, camps = (ranks(c[k]) for k in ("cohesion", "certainty", "camps"))
            one, two = explained(cohesion, sure), explained(cohesion, camps)
            both = explained(cohesion, sure, camps)
            shuffle = np.corrcoef(c["cohesion"], c["cohesion_chance"])[0, 1] ** 2
            print(
                f"{model:16} {budget:>6} {len(cohesion):9} {one:9.2f} {two:6.2f} {both:5.2f} "
                f"{both - two:15.2f} {both - one:11.2f} {shuffle:8.2f} "
                f"{rank_correlation(c['cohesion'], c['length']):+7.2f} "
                f"{rank_correlation(c['cohesion'], c['camps']):+6.2f}"
            )


def cells(c, camps):
    """Return a label for each question's band of certainty, and of camps too if `camps`."""
    label = np.digitize(c["certainty"], SURE) * 100
    return label + np.digitize(c["camps"], CAMPS) if camps else label


def varying(configs):
    """Return the `configs` as one set of questions, keeping those whose runs disagree."""
    c = {k: np.concatenate([part[k] for part in configs]) for k in configs[0]}
    return {k: v[c["variance"] > VARIES] for k, v in c.items()}


def longest(configs):
    """Return the fifth of each config's questions with the longest reasoning."""
    return varying(
        [
            {k: v[np.array_split(np.argsort(c["length"]), BUCKETS)[-1]] for k, v in c.items()}
            for c in configs
        ]
    )


def predicted(c, source, camps):
    """Return the Cohesion `c` would read if each question took its band's mean in `source`.

    The mean is weighted by variance, as in the claims. A question whose band
    has no questions in `source` is left out.
    """
    ours, theirs = cells(c, camps), cells(source, camps)
    means = {label: source["cohesion"][theirs == label].mean() for label in np.unique(theirs)}
    known = np.array([label in means for label in ours])
    weight = c["variance"][known] / c["variance"][known].sum()
    return weight @ np.array([means[label] for label in ours[known]])


def gap():
    """Print how much of the gap in Cohesion between models certainty can account for.

    We take a set of questions as the source and find the mean Cohesion in each
    band of certainty. Giving each question its band's mean says what Cohesion a
    model would read if certainty were all that set it. We do the same for bands
    of certainty and camps together. The source is every model's questions, then
    each model's alone, to show how far the answer rests on that choice.
    """
    models = {
        m: [read(config_name(m, b), varies=False) for b in budgets]
        for m, budgets in BUDGETS.items()
    }
    every = varying([c for configs in models.values() for c in configs])
    tails = {model: longest(configs) for model, configs in models.items()}
    print("\nThe fifth of questions with the longest reasoning, pooled over each model's budgets.")
    print("Cohesion is weighted by variance, as in the claims.\n")
    print(f"{'model':16} {'Cohesion':>8} {'from certainty':>15} {'from certainty and camps':>25}")
    actual = {}
    for model, c in tails.items():
        actual[model] = (c["variance"] / c["variance"].sum()) @ c["cohesion"]
        sure, both = predicted(c, every, False), predicted(c, every, True)
        print(f"{model:16} {actual[model]:8.2f} {sure:15.2f} {both:25.2f}")
    top, bottom = "claude-sonnet-4", "o4-mini"
    seen = actual[top] - actual[bottom]
    print(f"\ngap between Sonnet 4 and o4-mini: {seen:.2f}")
    print("\nShare of that gap accounted for, by whose questions set the band means.\n")
    print(f"{'source':16} {'certainty':>10} {'certainty and camps':>20}")
    sources = {"every model": every} | {m: varying(configs) for m, configs in models.items()}
    for name, source in sources.items():
        shares = [
            (predicted(tails[top], source, camps) - predicted(tails[bottom], source, camps)) / seen
            for camps in (False, True)
        ]
        print(f"{name:16} {shares[0]:10.0%} {shares[1]:20.0%}")


def draw(questions, runs):
    """Return the pooled readings, and each question's Cohesion, for the chosen `runs`."""
    rng = np.random.default_rng(0)
    rows = [readings(q.probs[runs], q.gold, rng, PAPER_EPS) for q in questions]
    c = {k: np.array([r[k] for r in rows], float) for k in rows[0]}
    return pooled(c), c["cohesion"]


def sample_size():
    """Print how the pooled readings, and each question's Cohesion, move with the number of runs."""
    questions = list(load(MANY).values())
    total = min(len(q.probs) for q in questions)
    rng = np.random.default_rng(0)
    full, _ = draw(questions, np.arange(total))
    print(f"{MANY}, {len(questions)} questions, {total} runs each\n")
    print(
        f"{'reading':24} {f'all {total}':>8}"
        + "".join(f" {f'{n} runs':>9} {'sd':>6}" for n in SIZES)
    )
    draws = {}
    for n in SIZES:
        out = [draw(questions, rng.choice(total, n, replace=False)) for _ in range(DRAWS)]
        draws[n] = ([o[0] for o in out], np.array([o[1] for o in out]))
    for name, value in full.items():
        line = f"{name:24} {value:8.2f}"
        for n in SIZES:
            values = [d[name] for d in draws[n][0]]
            line += f" {np.mean(values):9.2f} {np.std(values):6.3f}"
        print(line)
    print("\nspread of one question's Cohesion from draw to draw, as a standard deviation")
    for n in SIZES:
        sd = draws[n][1].std(0)
        print(f"{n} runs: median {np.median(sd):.2f}, 90th percentile {np.quantile(sd, 0.9):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=CONFIGS[0], help="config for the certainty check")
    parser.add_argument("--models", action="store_true", help="run the check for every config")
    parser.add_argument("--samples", action="store_true", help="run the sample size check")
    args = parser.parse_args()
    if args.samples:
        sample_size()
    elif args.models:
        by_model()
        gap()
    else:
        certainty(args.config)
