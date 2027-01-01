# Can we trust Cohesion here?

Two checks on Cohesion before we use it to read [the paper's findings](../claims/README.md).

- **On this data, raw Cohesion is mostly certainty.** Runs that are each sure of an answer read high whether or not they form camps. How sure the runs are explains 82% of the spread in Cohesion across questions.
- **Raw Cohesion moves with the number of runs.** The same config reads 0.53 with 330 runs and 0.34 with 40.
- **Cohesion above chance fixes both.** It is Cohesion less what the same runs read once each run's options are shuffled. It tracks camps, and it reads 0.07 at 330 runs and 0.08 at 40.
- **So the claims use Cohesion above chance, next to two simpler readings.** Where the runs are fully sure it has almost nothing left to say, and camps and wrong answer agreement carry the test.

## Words used here

| Word | What it means |
|---|---|
| Certainty | The mean of each run's largest probability. `certainty` in code |
| Camps | The effective number of options the runs favour, from 1 to 4. `camps` in code |
| Shuffle | Each run's four probabilities put in a random order. It keeps how sure each run is and throws away which option it favours |
| Cohesion above chance | Cohesion less the mean Cohesion of 20 shuffles. `cohesion` less `cohesion_chance` in code |

[The real data](../real/README.md#how-the-variance-is-arranged) defines camps and wrong answer agreement in full.

## How much of Cohesion is certainty?

These are the 337 questions where Sonnet 4 at 1k disagrees with itself. Each row is a band of certainty. "Above" is the median Cohesion above chance.

| Certainty | Questions | Share of pooled variance | About two camps: questions, Cohesion, above | Three or more camps: questions, Cohesion, above |
|---|---|---|---|---|
| Under 0.85 | 35 | 0.07 | 24, 0.42, +0.16 | 11, 0.24, +0.06 |
| 0.85 to 0.95 | 84 | 0.21 | 67, 0.60, +0.14 | 17, 0.45, +0.01 |
| 0.95 to 0.99 | 98 | 0.31 | 80, 0.86, +0.07 | 18, 0.80, 0.00 |
| 0.99 to 1.00 | 120 | 0.41 | 108, 0.95, +0.01 | 12, 0.94, 0.00 |

- **Cohesion climbs with certainty in both columns.** It goes from 0.42 to 0.95 for about two camps, and from 0.24 to 0.94 for three or more. Most of what it reads is how sure the runs are.
- **The shuffle explains 82% of it.** That is the r squared between each question's Cohesion and its shuffled Cohesion. Mean Cohesion is 0.77 and the shuffled mean is 0.69.
- **What is left does track camps.** Questions with about two camps sit 0.07 to 0.16 above chance until the runs are fully sure. Questions with three or more sit at 0.06 or less.
- **At full certainty there is nothing left.** Sure runs either match or fully differ, so Cohesion reads about 0.95 for two camps and for three. This band holds 41% of the pooled variance.

"About two camps" means a camps reading under 2.5.

## How much do the readings move with the number of runs?

The paper has one config with many runs, o4-mini at medium with 330 runs of each question. We draw 20 or 40 of those runs at random, 50 times each, and pool over the 448 questions.

| Reading | All 330 runs | 40 runs | Spread at 40 | 20 runs | Spread at 20 |
|---|---|---|---|---|---|
| Error incoherence | 0.45 | 0.43 | 0.008 | 0.41 | 0.011 |
| Error incoherence, Brier form | 0.31 | 0.30 | 0.003 | 0.30 | 0.005 |
| Cohesion, weighted by variance | 0.53 | 0.34 | 0.008 | 0.32 | 0.011 |
| Cohesion above chance | 0.07 | 0.08 | 0.003 | 0.07 | 0.004 |
| Camps, weighted by variance | 2.45 | 2.41 | 0.023 | 2.38 | 0.032 |
| Wrong answer agreement | 0.80 | 0.81 | 0.004 | 0.82 | 0.005 |
| Wrong answer agreement by chance | 0.37 | 0.44 | 0.001 | 0.48 | 0.002 |

Spread is the standard deviation over the 50 draws.

- **Raw Cohesion is not comparable across run counts.** It reads 0.53 at 330 runs and 0.34 at 40. The package sets Cohesion's `k` to 8 for each run, so more runs give a finer reading.
- **Cohesion above chance is steady.** It reads 0.07, 0.08 and 0.07. The shuffle moves with the run count in the same way, so the gap holds.
- **Error incoherence creeps up with more runs.** The KL form reads 0.41, 0.43 and 0.45. The Brier form holds at 0.30 to 0.31.
- **Pooled readings are tight at 40 runs.** Twice the spread is 0.02 for error incoherence, 0.05 for camps and 0.01 for the other two. We don't call a smaller difference a change.
- **One question's Cohesion is not tight.** From draw to draw its standard deviation has a median of 0.05 at 40 runs and 0.09 at 20. So we read Cohesion pooled over questions, not question by question.

## What we do about it

| Finding | What the claims do |
|---|---|
| Raw Cohesion is mostly certainty | Report Cohesion above chance, never raw Cohesion |
| Nothing is left at full certainty | Report camps and wrong answer agreement beside it |
| Raw Cohesion moves with run count | Only compare sets with the same number of runs |
| The spread at 20 and 40 runs | Star a change only if its 90% interval clears 0 |

## Run it

You need [uv](https://docs.astral.sh/uv/). Run these from the repo root.

| What | Command |
|---|---|
| Print the certainty table | `uv run validity/main.py` |
| Print the run count table | `uv run validity/main.py --samples` |

The certainty table reads the pilot's CSV in `real/results/`. The run count table downloads about 4.5 GB the first time and takes about ten minutes.

## Limitations

- **The certainty check is one config.** It is Sonnet 4 at 1k. The o3-mini and o4-mini runs are less sure, so Cohesion has more to say there, as [the claims](../claims/README.md) show.
- **The shuffle is one choice of chance level.** It asks what Cohesion reads if each run stayed as sure but favoured a random option. Other chance levels would give other gaps.
- **The run count check is one config too.** It is the only one with more than 40 runs.
