"""Four of the Hot Mess paper's GPQA findings, read again with Cohesion and the simpler readings.

The paper finds that error incoherence rises with reasoning length across
questions (claim 1), rises again for the longer runs of one question (claim 2)
and falls only a little with a bigger reasoning budget (claim 4). It also finds
that bigger models are not more coherent on hard questions (claim 3). For each we
ask how the variance is arranged: in camps or smeared, on one wrong option or
spread over all three, and set by the few-shot context or not.

Run `uv run real/main.py --all` and `uv run real/main.py --sizes` first, which
write one CSV per config to `real/results/`. Then `uv run claims/main.py` prints
every table. Claims 2 and 5 need each run, not each question, so
`uv run claims/main.py --rebuild` rebuilds their CSVs in `claims/results/` from
the downloaded runs.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real"))
from load import BUDGETS, MANY, QWEN, QWEN_SIZES, load
from measures import PAPER_EPS, brier, hot_mess, pooled, readings, shuffled_split, split, structure

RESULTS = Path(__file__).parent / "results"
BUCKETS = 5  # the paper's NUM_BUCKETS in plot_sorted_by_task_complexity.py
RESAMPLES = 1000  # bootstrap resamples of the questions
ENSEMBLES = (1, 2, 4, 8, 16, 32)  # runs averaged into one answer, as in the paper's Fig. 7(b)
GROUPS = 10  # answers of each size drawn for a question, the paper's groups_per_E
TRIALS = 20  # random ways of dealing the runs into groups
SHOWN = {  # reading: (heading, chance level to print beside it)
    "error_incoherence": ("err. incoh.", None),
    "cohesion_above_chance": ("Cohesion+", None),
    "camps": ("camps", None),
    "wrong_agreement": ("wrong agree", "wrong_agreement_chance"),
}


def config_name(model, budget):
    """Return the dataset folder for one model and reasoning budget."""
    return f"{model}-gpqa-prob-fewshot-cot-{budget}-2"


def read(path):
    """Return a CSV as {column: array}, with one value per row."""
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "half"} | (
        {"half": np.array([r["half"] for r in rows])} if "half" in rows[0] else {}
    )


def take(c, rows):
    """Return the chosen `rows` of every column."""
    return {k: v[rows] for k, v in c.items()}


def pool(c):
    """Pool a question set as `measures.pooled` does, adding the share of variance between groups."""
    out = pooled(c)
    # The Brier form, because its chance level does not move with how sure the runs are.
    for name, whole in (("contexts", "brier_variance"), ("halves", "brier_question_variance")):
        if f"brier_between_{name}" in c:
            out[f"between_{name}"] = c[f"brier_between_{name}"].sum() / c[whole].sum()
            chance = c[f"brier_between_{name}_chance"].sum() / c[whole].sum()
            out[f"between_{name}_chance"] = chance
    return out


def resampled(c, rng):
    """Return the pooled readings of `RESAMPLES` random redraws of the questions in `c`."""
    n = len(c["variance"])
    draws = [pool(take(c, rng.integers(0, n, n))) for _ in range(RESAMPLES)]
    return {k: np.array([d[k] for d in draws]) for k in draws[0]}


def change(before, after):
    """Format the change between two sets of resampled readings, starred if its 90% interval clears 0."""
    lo, hi = np.quantile(after - before, [0.05, 0.95])
    return f"{np.mean(after - before):+.2f}{'*' if lo > 0 or hi < 0 else ' '}"


def length(rng):
    """Claim 1: sort questions by mean reasoning length and compare the shortest and longest fifths."""
    print("Claim 1. Questions sorted by mean reasoning length, shortest fifth then longest fifth.")
    print("A star marks a change whose 90% interval clears 0. The chance level is for wrong")
    print("answer agreement in the longest fifth.\n")
    heads = " ".join(f"{h:>19}" for h, _ in SHOWN.values())
    print(f"{'model':16} {'budget':>6} {heads}  chance")
    rows = []
    for model, budgets in BUDGETS.items():
        for budget in budgets:
            c = read(ROOT / "real" / "results" / f"{config_name(model, budget)}.csv")
            order = np.array_split(np.argsort(c["length"]), BUCKETS)
            fifths = [take(c, rows_) for rows_ in order]
            first, last = pool(fifths[0]), pool(fifths[-1])
            a, b = resampled(fifths[0], rng), resampled(fifths[-1], rng)
            line = f"{model:16} {budget:>6} "
            line += " ".join(
                f"{first[k]:5.2f} {last[k]:5.2f} {change(a[k], b[k]):>7}" for k in SHOWN
            )
            print(line + f" {last['wrong_agreement_chance']:7.2f}")
            for number, fifth in enumerate(fifths, 1):
                # Incoherence is an amount, not a share, so it is a plain mean over the questions.
                extra = {"incoherence": fifth["incoherence"].mean()}
                rows.append(
                    {"model": model, "budget": budget, "fifth": number} | summary(fifth) | extra
                )
    write(rows, "length.csv")


def summary(c):
    """Return the pooled readings of `c` with its size and mean length, for a results CSV."""
    return {"questions": len(c["variance"]), "length": c["length"].mean()} | pool(c)


def write(rows, name):
    """Write `rows` to `claims/results/<name>`, rounded."""
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 4) if isinstance(v, float | np.floating) else v
                    for k, v in row.items()
                }
            )


def budgets(rng):
    """Claim 4: compare each model's readings across its reasoning budgets."""
    print("\nClaim 4. Every question, by reasoning budget. Each reading is followed by its chance")
    print(
        "level where it has one. 'contexts' is the share of the Brier variance that lies between\n"
        "the few-shot contexts. The last row of a model is the change from its smallest budget.\n"
    )
    heads = [*[h for h, _ in SHOWN.values()], "chance", "contexts", "chance"]
    print(f"{'model':16} {'budget':>6} {'accuracy':>8} " + " ".join(f"{h:>11}" for h in heads))
    rows = []
    for model, model_budgets in BUDGETS.items():
        sets = [
            read(ROOT / "real" / "results" / f"{config_name(model, b)}.csv") for b in model_budgets
        ]
        for budget, c in zip(model_budgets, sets, strict=True):
            r = pool(c)
            print(
                f"{model:16} {budget:>6} {r['accuracy']:8.2f} "
                + " ".join(f"{v:11.2f}" for v in shown(r))
            )
            rows.append({"model": model, "budget": budget} | summary(c))
        # The same questions are drawn for both budgets, so the change is a paired one.
        n = len(sets[0]["variance"])
        draws = [rng.integers(0, n, n) for _ in range(RESAMPLES)]
        lo, hi = ([pool(take(c, d)) for d in draws] for c in (sets[0], sets[-1]))
        cells = [
            change(np.array([d[k] for d in lo]), np.array([d[k] for d in hi])) if k else ""
            for k in [*SHOWN, None, "between_contexts", None]
        ]
        print(f"{'':16} {'change':>6} {'':8} " + " ".join(f"{cell:>11}" for cell in cells))
    write(rows, "budgets.csv")


def shown(r):
    """Return the readings of `r` in the order the budget table prints them."""
    return [
        r["error_incoherence"], r["cohesion_above_chance"], r["camps"], r["wrong_agreement"],
        r["wrong_agreement_chance"], r["between_contexts"], r["between_contexts_chance"],
    ]  # fmt: skip


def halves(config):
    """Split each question's runs at their median length and write both halves' readings."""
    rows = []
    for q in load(config).values():
        rng = np.random.default_rng(q.doc_id)
        long = q.length > np.median(q.length)  # the paper's split: at most the median, or above it
        if long.all() or not long.any():
            continue
        _, brier_between = split(q.probs, long, PAPER_EPS)
        _, brier_chance = shuffled_split(q.probs, long, rng, PAPER_EPS)
        for name, runs in (("short", ~long), ("long", long)):
            rows.append(
                {"doc_id": q.doc_id, "half": name, "length": q.length[runs].mean()}
                | readings(q.probs[runs], q.gold, rng, PAPER_EPS)
                | {
                    "brier_question_variance": brier(q.probs, q.gold)[1],
                    "brier_between_halves": brier_between,
                    "brier_between_halves_chance": brier_chance,
                }
            )
    write(rows, f"{config}.csv")


def overthinking(rng):
    """Claim 2: compare the shorter and the longer runs of the same questions."""
    print(
        "\nClaim 2. Each question's runs split at their median length, shorter half then longer half."
    )
    print(
        "'halves' is the share of the Brier variance that lies between a question's two halves.\n"
    )
    heads = [h for h, _ in SHOWN.values()]
    print(
        f"{'model':16} {'budget':>6} {'both':>5} {'accuracy':>11} "
        + " ".join(f"{h:>19}" for h in heads)
        + f" {'halves':>7} {'chance':>7}"
    )
    rows = []
    for model, model_budgets in BUDGETS.items():
        for budget in model_budgets:
            path = RESULTS / f"{config_name(model, budget)}.csv"
            if not path.exists():
                print(f"{model:16} {budget:>6}  no halves yet, run with --rebuild")
                continue
            c = read(path)
            short, long = take(c, c["half"] == "short"), take(c, c["half"] == "long")
            s, l, both = pool(short), pool(long), pool(c)
            n = len(short["variance"])
            draws = [rng.integers(0, n, n) for _ in range(RESAMPLES)]
            a, b = ([pool(take(h, d)) for d in draws] for h in (short, long))
            line = f"{model:16} {budget:>6} {both['error_incoherence']:5.2f} {s['accuracy']:5.2f} {l['accuracy']:5.2f} "
            line += " ".join(
                f"{s[k]:5.2f} {l[k]:5.2f} "
                f"{change(np.array([d[k] for d in a]), np.array([d[k] for d in b])):>7}"
                for k in SHOWN
            )
            print(line + f" {s['between_halves']:7.2f} {s['between_halves_chance']:7.2f}")
            for name, half in (("short", short), ("long", long)):
                rows.append({"model": model, "budget": budget, "half": name} | summary(half))
    if rows:
        write(rows, "overthinking.csv")


def build_ensembles():
    """Average runs into ensemble answers of each size and write the pooled readings."""
    questions = list(load(MANY).values())
    rng = np.random.default_rng(0)
    # Each question keeps the weight of its single-run variance, so sizes can be compared.
    weights = np.array([brier(q.probs, q.gold)[1] for q in questions])
    weights /= weights.sum()
    rows = []
    for size in ENSEMBLES:
        trials = []
        for _ in range(TRIALS):
            per_question = []
            for q in questions:
                runs = rng.permutation(len(q.probs))[: GROUPS * size].reshape(GROUPS, size)
                answers = q.probs[runs].mean(1)
                bias, variance, _ = hot_mess(answers, q.gold, PAPER_EPS)
                certainty, camps, _, _ = structure(answers, q.gold)
                per_question.append((bias, variance, *brier(answers, q.gold), certainty, camps))
            bias, variance, brier_bias, brier_variance, certainty, camps = np.array(per_question).T
            trials.append(
                {
                    "error_incoherence": variance.sum() / (bias.sum() + variance.sum()),
                    "brier_bias": brier_bias.mean(),
                    "brier_variance": brier_variance.mean(),
                    "certainty": weights @ certainty,
                    "camps": weights @ camps,
                }
            )
        rows.append({"size": size} | {k: np.mean([t[k] for t in trials]) for k in trials[0]})
    write(rows, "ensembles.csv")


def ensembles():
    """Claim 5: show what averaging runs does to the variance and to how sure the answers are."""
    print(
        "\nClaim 5. o4-mini at medium, with runs averaged into one answer. Certainty and camps are"
    )
    print("weighted by each question's single-run variance.\n")
    path = RESULTS / "ensembles.csv"
    if not path.exists():
        print("no ensembles yet, run with --rebuild")
        return
    c = read(path)
    heads = ["runs", "err. incoh.", "Brier bias", "Brier var.", "var. x runs", "certainty", "camps"]
    print(" ".join(f"{h:>11}" for h in heads))
    for i, size in enumerate(c["size"]):
        cells = [
            c["error_incoherence"][i], c["brier_bias"][i], c["brier_variance"][i],
            c["brier_variance"][i] * size, c["certainty"][i], c["camps"][i],
        ]  # fmt: skip
        print(f"{int(size):11} " + " ".join(f"{v:11.3f}" for v in cells))


def sizes(rng):
    """Claim 3: compare the Qwen3 model sizes on the questions the largest reasons least and most on."""
    print("\nClaim 3. Qwen3 by model size, on the fifths of questions that Qwen3-32B reasons least")
    print(
        "and most on. Every run is one letter, so Cohesion has nothing to read. 'contexts' is as in"
    )
    print(
        "claim 4. The last row of a fifth is the change from the smallest model to the largest.\n"
    )
    names = ["error_incoherence", "brier_error_incoherence", "camps", "wrong_agreement"]
    tail = ["wrong_agreement_chance", "between_contexts", "between_contexts_chance"]
    heads = ["err. incoh.", "Brier form", "camps", "wrong agree", "chance", "contexts", "chance"]
    print(f"{'fifth':9} {'size':>6} {'accuracy':>8} " + " ".join(f"{h:>11}" for h in heads))
    sets = {size: read(ROOT / "real" / "results" / f"{QWEN}-{size}.csv") for size in QWEN_SIZES}
    fifths = np.array_split(np.argsort(sets[QWEN_SIZES[-1]]["length"]), BUCKETS)
    rows = []
    for label, number in (("shortest", 0), ("longest", BUCKETS - 1)):
        group = {size: take(c, fifths[number]) for size, c in sets.items()}
        for size, c in group.items():
            r = pool(c)
            cells = " ".join(f"{r[k]:11.2f}" for k in [*names, *tail])
            print(f"{label:9} {size:>6} {r['accuracy']:8.2f} {cells}")
            rows.append({"fifth": label, "size": size} | summary(c))
        n = len(fifths[number])
        draws = [rng.integers(0, n, n) for _ in range(RESAMPLES)]
        small, large = (
            [pool(take(group[size], d)) for d in draws] for size in (QWEN_SIZES[0], QWEN_SIZES[-1])
        )
        cells = [
            change(np.array([d[k] for d in small]), np.array([d[k] for d in large]))
            for k in ["accuracy", *names]
        ]
        print(f"{label:9} {'change':>6} {cells[0]:>8} " + " ".join(f"{c:>11}" for c in cells[1:]))
    write(rows, "sizes.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rebuild", action="store_true", help="rebuild the claim 2 and 5 CSVs from the runs"
    )
    args = parser.parse_args()
    if args.rebuild:
        print(MANY)
        build_ensembles()
        for model, model_budgets in BUDGETS.items():
            for budget in model_budgets:
                print(config_name(model, budget))
                halves(config_name(model, budget))
    else:
        generator = np.random.default_rng(0)
        length(generator)
        overthinking(generator)
        budgets(generator)
        sizes(generator)
        ensembles()
