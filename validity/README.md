# Can we trust Cohesion here?

Three checks on Cohesion before we use it to read [the paper's findings](../claims/README.md).

- **For Sonnet 4, raw Cohesion is mostly certainty.** Runs that are each sure of an answer read high whether or not they form camps. How sure the runs are explains 76% to 79% of the spread in Cohesion across questions.
- **For o3-mini and o4-mini, camps count for as much or more.** Camps explain 70% to 87% of the spread in their Cohesion, and certainty explains 62% to 72%. For o4-mini, certainty adds only 6% to 9% once camps are known.
- **Certainty accounts for about three fifths of the gap in Cohesion between models.** It is 58% to 71%, by how we measure it. Camps do not add a steady share, and a quarter to a half is neither.
- **Raw Cohesion moves with the number of runs.** The same config reads 0.53 with 330 runs and 0.34 with 40.
- **Cohesion above chance takes out certainty and run count.** It is Cohesion less what the same runs read once each run's options are shuffled. It tracks camps, and it reads 0.07 at 330 runs and 0.08 at 40.
- **So the claims use Cohesion above chance, next to two simpler readings.** Where the runs are fully sure it has almost nothing left to say, and camps and wrong answer agreement carry the test.

## Words used here

| Word | What it means |
|---|---|
| Certainty | The mean of each run's largest probability. `certainty` in code |
| Camps | The effective number of options the runs favour, from 1 to 4. `camps` in code |
| Shuffle | Each run's four probabilities put in a random order. It keeps how sure each run is and throws away which option it favours |
| Cohesion above chance | Cohesion less the mean Cohesion of 20 shuffles. `cohesion` less `cohesion_chance` in code |
| Rank correlation | How closely two readings rise and fall together across questions, from −1 to 1. `rank_correlation` in code |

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
- **The shuffle explains 82% of it.** That is the r squared between each question's Cohesion and its shuffled Cohesion. The shuffle keeps how sure each run is and how it splits the rest, so it holds a little more than certainty. Mean Cohesion is 0.77 and the shuffled mean is 0.69.
- **What is left does track camps.** Questions with about two camps sit 0.07 to 0.16 above chance until the runs are fully sure. Questions with three or more sit at 0.06 or less.
- **At full certainty there is nothing left.** Sure runs either match or fully differ, so Cohesion reads about 0.95 for two camps and for three. This band holds 41% of the pooled variance.

"About two camps" means a camps reading under 2.5.

## Does that hold for every model?

The same question on all 11 configs, over the questions where the runs disagree. Each cell is the range over a model's reasoning budgets.

![Six scatter panels of questions, three for Claude Sonnet 4 and three for o4-mini. Cohesion barely moves with reasoning length for Sonnet 4 and falls steeply for o4-mini. Cohesion rises with certainty for both. Cohesion above chance falls as camps rise, far more clearly for o4-mini.](figure.png)

| Model | Certainty alone | Camps alone | Both | Only certainty | Only camps | Cohesion and length |
|---|---|---|---|---|---|---|
| Sonnet 4 | 0.76 to 0.79 | 0.30 to 0.34 | 0.89 to 0.93 | 0.57 to 0.61 | 0.13 to 0.15 | −0.16 to −0.21 |
| o3-mini | 0.65 to 0.72 | 0.70 to 0.74 | 0.93 to 0.94 | 0.19 to 0.24 | 0.22 to 0.28 | −0.43 to −0.61 |
| o4-mini | 0.62 to 0.68 | 0.81 to 0.87 | 0.90 to 0.93 | 0.06 to 0.09 | 0.24 to 0.31 | −0.60 to −0.69 |

The first three columns are the share of the spread in Cohesion across questions that each explains, from a fit on ranks. "Only" is what one adds once the other is known. The last column is a rank correlation.

- **Certainty leads only for Sonnet 4.** Alone it explains 76% to 79% of Cohesion there, and camps explain 30% to 34%.
- **For o4-mini, camps lead.** Camps alone explain 81% to 87%. Certainty adds only 6% to 9% on top.
- **For o3-mini the two are level.** Certainty explains 65% to 72% and camps 70% to 74%.
- **Together they explain nearly all of it.** The two reach 89% to 94% in every config. Much of that is shared, because sure runs and few camps go together.
- **Cohesion reads differently for Sonnet 4.** It barely moves with reasoning length, at −0.16 to −0.21. For o3-mini and o4-mini it falls with length, at −0.43 to −0.69.

### The gap between models

On the fifth of questions with the longest reasoning, Cohesion reads 0.72 for Sonnet 4 and 0.25 for o4-mini, see [claim 1](../claims/README.md#cohesion-tells-the-models-apart). We ask how much of that gap certainty accounts for.

We pool every model's questions and take the mean Cohesion in each band of certainty. Giving each question its band's mean says what a model would read if certainty were all that set Cohesion. We then do the same with bands of certainty and camps together.

| Model | Cohesion | From certainty | From certainty and camps |
|---|---|---|---|
| Sonnet 4 | 0.72 | 0.77 | 0.67 |
| o3-mini | 0.47 | 0.63 | 0.48 |
| o4-mini | 0.25 | 0.47 | 0.32 |

Pooled, certainty predicts a gap of 0.29 between Sonnet 4 and o4-mini, against the 0.47 we see. That is 63%. The share depends on whose questions set the band means, so we repeat it with each model's alone.

| Band means from | Certainty | Certainty and camps |
|---|---|---|
| Every model | 63% | 75% |
| Sonnet 4 | 58% | 67% |
| o3-mini | 60% | 56% |
| o4-mini | 71% | 51% |

- **Certainty accounts for about three fifths of the gap.** The share is 58% to 71%, whichever model sets the band means.
- **Camps do not add a steady share.** Adding them raises the share for two sources and lowers it for two. It ends at 51% to 75%.
- **A quarter to a half is neither.** At the same certainty and camps, Sonnet 4 still reads higher than o4-mini.
- **So Cohesion is not a second reading of certainty.** Certainty is the largest single part of the gap, and it leaves about two fifths of it unexplained.

## How the readings move together

The rank correlation between every pair of readings, over the questions where the runs disagree. Each cell is a mean over the 11 configs.

![A nine by nine grid of rank correlations between readings. Reasoning length rises with variance, Incoherence and camps, and falls with Cohesion, Cohesion above chance and wrong answer agreement. Cohesion and certainty rise together at +0.84.](correlations.png)

| Pair | Rank correlation | Range over configs |
|---|---|---|
| Reasoning length and Brier variance | +0.51 | +0.33 to +0.69 |
| Reasoning length and Incoherence | +0.45 | +0.33 to +0.59 |
| Reasoning length and camps | +0.53 | +0.33 to +0.71 |
| Reasoning length and Cohesion | −0.41 | −0.69 to −0.16 |
| Reasoning length and Cohesion above chance | −0.41 | −0.59 to −0.31 |
| Reasoning length and wrong answer agreement | −0.37 | −0.49 to −0.26 |

- **Longer reasoning goes with more disagreement.** Brier variance, Incoherence and camps all rise with length in every config.
- **It also goes with a looser arrangement.** Cohesion, Cohesion above chance and wrong answer agreement all fall with length in every config.
- **Cohesion has the widest range.** It runs from −0.16 to −0.69, which is the split between models above.
- **Incoherence follows Brier variance, at +0.82.** Both read how much the runs disagree, see [the comparison](../compare/README.md).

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
| Raw Cohesion is mostly certainty for Sonnet 4 | Rest each verdict on Cohesion above chance, not raw Cohesion |
| Raw Cohesion reads the models differently | Show raw Cohesion by model, beside certainty and camps |
| Nothing is left at full certainty | Report camps and wrong answer agreement beside it |
| Raw Cohesion moves with run count | Only compare sets with the same number of runs |
| The spread at 20 and 40 runs | Star a change only if its 90% interval clears 0 |

## Run it

You need [uv](https://docs.astral.sh/uv/). Run these from the repo root.

| What | Command |
|---|---|
| Print the certainty table | `uv run validity/main.py` |
| Print the table for every model and the gap between models | `uv run validity/main.py --models` |
| Redraw `validity/figure.png` and `validity/correlations.png` | `uv run validity/plot.py` |
| Print the run count table | `uv run validity/main.py --samples` |

The certainty table reads the pilot's CSV in `real/results/`. The run count table downloads about 4.5 GB the first time and takes about ten minutes.

## Limitations

- **The certainty bands are one config.** They are Sonnet 4 at 1k. The table for every model gives shares explained, not bands.
- **A share explained is not a cause.** Certainty and camps move together, so 16% to 60% of the spread in Cohesion could be credited to either.
- **The gap check rests on our bands and our source.** It uses ten bands of certainty and six of camps. Coarser bands give 55% for certainty where ours give 63%. One model's band means cover 84% to 100% of another's questions, and the rest are left out.
- **The shuffle is one choice of chance level.** It asks what Cohesion reads if each run stayed as sure but favoured a random option. Other chance levels would give other gaps.
- **The run count check is one config too.** It is the only one with more than 40 runs.
