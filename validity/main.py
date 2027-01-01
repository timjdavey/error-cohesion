"""Two checks on Cohesion before we read the Hot Mess paper's findings with it.

The first asks how much of Cohesion is certainty. Runs that are each sure of an
answer read high on Cohesion whether or not they form camps, so we compare each
question's Cohesion with what it reads once every run's options are shuffled.

The second asks how far the pooled readings move with the number of runs. One
config has 320 runs of each question, so we draw 20 or 40 of them many times.

Run `uv run validity/main.py` for the certainty check, which reads the pilot's
CSV from `real/results/`, or `uv run validity/main.py --samples` for the sample
size check, which downloads about 4.5 GB the first time.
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
from load import CONFIGS, MANY, load
from measures import PAPER_EPS, pooled, readings

VARIES = 1e-6  # KL variance above this means the runs disagree
BANDS = [0, 0.85, 0.95, 0.99, 1.01]  # certainty bands
FEW = 2.5  # fewer camps than this counts as about two
DRAWS = 50  # random draws of runs at each size
SIZES = (20, 40)


def read(config):
    """Return the per-question CSV for `config` as {column: array}, keeping questions that vary."""
    with (ROOT / "real" / "results" / f"{config}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    c = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return {k: v[c["variance"] > VARIES] for k, v in c.items()}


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
    parser.add_argument("--samples", action="store_true", help="run the sample size check")
    args = parser.parse_args()
    if args.samples:
        sample_size()
    else:
        certainty(args.config)
