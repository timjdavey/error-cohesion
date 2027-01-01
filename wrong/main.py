"""Do a model's wrong runs agree, and do other models pick the same wrong option?

A run is wrong when it favours a wrong option. The first table takes each
config's wrong runs and gives the share that sit on their question's most common
wrong option, which we call its top wrong option. It reads `real/results/`.

The second table does the same for Gemma 3 and Llama 3, which have no CSV in
`real/results/`. The third asks whether two models share a top wrong option.
Both need each run, not each question, so `uv run wrong/main.py --rebuild`
rebuilds `wrong/results/models.csv` and `wrong/results/pairs.csv` from the
downloaded runs. A model against itself is two random halves of its own runs,
which is the most any pair could agree. Runs with no answer we could read are
left out of both.

Run `uv run real/main.py --all` and `uv run real/main.py --sizes` first, then
`uv run wrong/main.py` prints both tables.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
from load import CONFIGS, GEMMA, GEMMA_SIZES, LLAMA, LLAMA_SIZES, QWEN, QWEN_SIZES, load
from measures import modal_chance

RESULTS = Path(__file__).parent / "results"
MIN_WRONG = 3  # a question needs this many wrong runs to have a top wrong option
SHUFFLES = 300  # random pairings of the questions, for the chance level
SPLITS = 20  # random halves of one model's runs
MODELS = {  # name: (config, model size), one config for each model
    "Sonnet 4": ("claude-sonnet-4-gpqa-prob-fewshot-cot-1k-2", None),
    "o3-mini": ("o3-gpqa-prob-fewshot-cot-medium-2", None),
    "o4-mini": ("o4-mini-gpqa-prob-fewshot-cot-medium-2", None),
}
MODELS |= {f"Qwen3 {size}": (QWEN, size) for size in reversed(QWEN_SIZES)}
MODELS |= {f"Gemma 3 {size[:-3].upper()}": (GEMMA, size) for size in reversed(GEMMA_SIZES)}
MODELS |= {
    f"Llama {'3.1' if size in ('8B-Instruct', '70B-Instruct') else '3.2'} {size[:-9]}": (
        LLAMA,
        size,
    )
    for size in reversed(LLAMA_SIZES)
}
STRONG = ("Sonnet 4", "o3-mini", "o4-mini", "Qwen3 32B")
LARGEST = ("Qwen3 32B", "Gemma 3 27B", "Llama 3.1 70B")  # the largest of each open family


def read(name):
    """Return one config's per-question CSV from `real/results/` as {column: array}."""
    with (ROOT / "real" / "results" / f"{name}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def agreement(c, rows=None):
    """Return the share of wrong runs on their question's top wrong option, and its chance level."""
    rows = np.ones(len(c["wrong"]), bool) if rows is None else rows
    wrong = c["wrong"][rows].sum()
    return c["wrong_modal"][rows].sum() / wrong, c["wrong_modal_chance"][rows].sum() / wrong


def within():
    """Print wrong answer agreement for every config, and again where most runs are right."""
    print("Share of wrong runs on their question's top wrong option. The last two columns")
    print("keep only the questions where most runs are right.\n")
    print(f"{'config':44} {'wrong runs':>10} {'agree':>6} {'chance':>6} {'agree':>7} {'chance':>6}")
    names = CONFIGS + [f"{QWEN}-{size}" for size in QWEN_SIZES]
    for name in names:
        c = read(name)
        every, right = agreement(c), agreement(c, c["accuracy"] > 0.5)
        print(
            f"{name:44} {int(c['wrong'].sum()):10} {every[0]:6.2f} {every[1]:6.2f} "
            f"{right[0]:7.2f} {right[1]:6.2f}"
        )


def top_wrong(questions, runs=None):
    """Return {doc_id: (right option, top wrong option)} for questions with enough wrong runs.

    `runs` maps each doc_id to the rows of its runs to use. A tie in a run goes to
    the earlier option, as `argmax` does in the paper's code.
    """
    out = {}
    for doc_id, q in questions.items():
        wrong = wrong_counts(q, None if runs is None else runs[doc_id])
        if wrong.sum() >= MIN_WRONG:
            out[doc_id] = (q.gold, int(wrong.argmax()))
    return out


def wrong_counts(q, runs=None):
    """Return how many of a question's runs favour each wrong option, leaving out unread answers."""
    runs = np.arange(len(q.probs)) if runs is None else runs
    top = q.probs[runs].argmax(1)[q.parse[runs] != "none"]
    return np.bincount(top[top != q.gold], minlength=q.probs.shape[1])


def model_row(questions, rng):
    """Return one model's wrong answer agreement from its runs, as `within` gives it from a CSV."""
    rows = []
    for q in questions.values():
        read_runs = int((q.parse != "none").sum())
        wrong = wrong_counts(q)
        chance = modal_chance(int(wrong.sum()), rng, q.probs.shape[1] - 1)
        rows.append((read_runs, wrong.sum(), wrong.max(), chance, wrong.sum() < read_runs / 2))
    runs, wrong, top, chance, right = (
        np.array(column, float) for column in zip(*rows, strict=True)
    )
    right = right.astype(bool)
    return {
        "runs": int(runs.sum()),
        "unread": sum(len(q.probs) for q in questions.values()) - int(runs.sum()),
        "wrong": int(wrong.sum()),
        "agreement": top.sum() / wrong.sum(),
        "chance": chance.sum() / wrong.sum(),
        "agreement_right": top[right].sum() / wrong[right].sum(),
        "chance_right": chance[right].sum() / wrong[right].sum(),
    }


def match(a, b, rng):
    """Return the questions two models share, how often their top wrong options match, and chance.

    Chance pairs each question with another that has the same right option, so it
    keeps any lean a model has towards one letter.
    """
    keys = [k for k in a if k in b and a[k][0] == b[k][0]]
    gold = np.array([a[k][0] for k in keys])
    first, second = np.array([a[k][1] for k in keys]), np.array([b[k][1] for k in keys])
    chance = []
    for _ in range(SHUFFLES):
        order = np.arange(len(keys))
        for option in np.unique(gold):
            rows = np.where(gold == option)[0]
            order[rows] = rng.permutation(rows)
        chance.append((first == second[order]).mean())
    return len(keys), (first == second).mean(), np.mean(chance)


def halves(questions, rng):
    """Return `match` for one model against itself, as a mean over random halves of its runs."""
    out = []
    for _ in range(SPLITS):
        order = {d: rng.permutation(len(q.probs)) for d, q in questions.items()}
        a = top_wrong(questions, {d: o[::2] for d, o in order.items()})
        b = top_wrong(questions, {d: o[1::2] for d, o in order.items()})
        out.append(match(a, b, rng))
    return np.mean(out, 0)


def rebuild():
    """Write `wrong/results/pairs.csv`, one row for each pair of models."""
    rng = np.random.default_rng(0)
    runs = {name: load(*spec) for name, spec in MODELS.items()}
    tops = {name: top_wrong(questions) for name, questions in runs.items()}
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "models.csv").open("w", newline="") as fh:
        rows = {name: model_row(questions, rng) for name, questions in runs.items()}
        writer = csv.DictWriter(fh, ["model", *next(iter(rows.values()))])
        writer.writeheader()
        for name, row in rows.items():
            rounded = {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
            writer.writerow({"model": name} | rounded)
    with (RESULTS / "pairs.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["a", "b", "questions", "same", "chance"])
        for i, a in enumerate(MODELS):
            for b in list(MODELS)[i:]:
                n, same, chance = halves(runs[a], rng) if a == b else match(tops[a], tops[b], rng)
                writer.writerow([a, b, round(float(n)), round(float(same), 4), round(chance, 4)])
                print(f"{a:12} {b:12} {n:5.0f} {same:.2f} {chance:.2f}")


def others():
    """Print wrong answer agreement for the models that have no CSV in `real/results/`."""
    print("\nThe same from the runs, for the models that give a letter with no few-shot examples.")
    print("Unread is the share of runs with no answer we could read, which are left out.\n")
    print(
        f"{'model':16} {'unread':>6} {'wrong runs':>10} {'agree':>6} {'chance':>6} {'agree':>7} {'chance':>6}"
    )
    with (RESULTS / "models.csv").open() as fh:
        for row in csv.DictReader(fh):
            if not row["model"].startswith(("Gemma", "Llama")):
                continue
            unread = int(row["unread"]) / (int(row["runs"]) + int(row["unread"]))
            print(
                f"{row['model']:16} {unread:6.2f} {int(row['wrong']):10} "
                f"{float(row['agreement']):6.2f} {float(row['chance']):6.2f} "
                f"{float(row['agreement_right']):7.2f} {float(row['chance_right']):6.2f}"
            )


def pairs():
    """Return {(a, b): (questions, same, chance)} from the results CSV, in both orders."""
    out = {}
    with (RESULTS / "pairs.csv").open() as fh:
        for row in csv.DictReader(fh):
            value = (int(row["questions"]), float(row["same"]), float(row["chance"]))
            out[row["a"], row["b"]] = out[row["b"], row["a"]] = value
    return out


def across():
    """Print how often each pair of models shares a top wrong option."""
    table = pairs()
    print("\nShare of questions where two models have the same top wrong option. Both need")
    print(
        f"{MIN_WRONG} or more wrong runs. A model against itself is two random halves of its runs.\n"
    )
    print(f"{'':14}" + "".join(f"{name:>14}" for name in MODELS))
    for a in MODELS:
        print(f"{a:14}" + "".join(f"{table[a, b][1]:14.2f}" for b in MODELS))
    strong = [table[a, b] for i, a in enumerate(STRONG) for b in STRONG[i + 1 :]]
    same = [s for _, s, _ in strong]
    print(f"\nthe six pairs of {', '.join(STRONG)}")
    print(
        f"same {np.mean(same):.2f}, from {min(same):.2f} to {max(same):.2f}, "
        f"chance {np.mean([c for _, _, c in strong]):.2f}, "
        f"questions {min(n for n, _, _ in strong)} to {max(n for n, _, _ in strong)}"
    )
    print(f"one model against itself {np.mean([table[m, m][1] for m in STRONG]):.2f}")
    for other in LARGEST[1:]:
        values = [f"{name} {table[other, name][1]:.2f}" for name in STRONG]
        print(f"{other} against: " + ", ".join(values))
    sonnet = [f"{size} {table['Sonnet 4', f'Qwen3 {size}'][1]:.2f}" for size in QWEN_SIZES]
    print("Sonnet 4 against Qwen3 by size: " + ", ".join(sonnet))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="rebuild pairs.csv from the runs")
    args = parser.parse_args()
    if args.rebuild:
        rebuild()
    else:
        within()
        others()
        across()
