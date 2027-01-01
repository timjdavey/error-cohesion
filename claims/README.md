# The paper's findings

Five of the Hot Mess paper's GPQA findings, read again by asking how the variance is arranged.

- **All five findings hold.** We get the paper's numbers and the paper's directions on its own public runs, for 11 configs across three models and five sizes of a fourth.
- **The variance is not a smear.** Where the variance sits, a run puts 88% to 95% on its top option, and the runs fall into about 2.4 camps. Wrong runs pick the same wrong option 79% to 88% of the time, against 43% by chance.
- **It is not a steady response to the prompt either.** The few-shot examples set only a few points of the variance. The rest comes from sampling.
- **Longer reasoning does make it messier.** On the questions with the longest reasoning the runs split into more camps and wrong runs agree less. They still agree about three times in four.
- **Cohesion tells the models apart where error incoherence does not.** On those longest questions every config has an error incoherence of 0.47 to 0.59. Cohesion reads 0.69 to 0.73 for Sonnet 4 and 0.19 to 0.32 for o4-mini.
- **So the paper's numbers stand, and its reading needs one more word.** The failures look less like noise and more like a chance pick among two or three answers, one of them a favourite wrong answer.

## What we tested

| # | The paper's claim | Tested here |
|---|---|---|
| 1 | Questions with longer reasoning have more incoherent errors | Yes |
| 2 | Within one question, the runs that reason longer are more incoherent | Yes |
| 3 | Bigger models are not more coherent on hard questions | Yes, without Cohesion |
| 4 | A bigger reasoning budget cuts incoherence only a little | Yes |
| 5 | Ensembling cuts variance as 1 ÷ ensemble size | Yes |
| 6 | So failures on hard tasks "do not correspond to pursuit of any stable goal" | Through 1 to 5 |

## The readings

Error incoherence says how much of the error is variance. These say how that variance is arranged.

| Reading | What it says | A mess reads | Steady camps read |
|---|---|---|---|
| Camps | The effective number of options the runs favour | Near 4 | Near 2 |
| Wrong answer agreement | The share of wrong runs on their question's most common wrong option | Near chance, about 0.43 | Near 1 |
| Cohesion above chance | Cohesion, less what it reads once each run's options are shuffled | Near 0 | Well above 0 |
| Context share | The share of variance that lies between the 10 sets of few-shot examples | Near chance, 0.23 | Well above chance |

- **Every reading is pooled the way the paper pools.** Camps and Cohesion are means weighted by each question's variance. So they describe the questions where the paper's variance sits.
- **Each verdict uses Cohesion above chance, not raw Cohesion.** Raw Cohesion is mostly certainty for Sonnet 4, see [the validity checks](../validity/README.md). We show raw Cohesion once, to [compare the models](#cohesion-tells-the-models-apart).
- **The predictions came first.** Those for camps, wrong answer agreement and context share were written down before any test ran. Cohesion above chance came out of the validity checks.
- **[The real data](../real/README.md#how-the-variance-is-arranged) defines each reading in full.**

## Claim 1: longer reasoning, more incoherent

![Three panels of lines, one line for each of 11 configs, across questions sorted into fifths by reasoning length. Error incoherence rises from between 0.07 and 0.33 to between 0.47 and 0.59. Camps rise from between 1.2 and 2.2 to between 2.5 and 2.9. Wrong answer agreement falls from between 0.90 and 0.98 to between 0.69 and 0.78, and stays above the chance level of 0.44.](figure.png)

We sort each config's 448 questions by mean reasoning length and cut them into fifths, as the paper does. Each cell is the shortest fifth, then the longest.

| Model | Budget | Error incoherence | Camps | Wrong answer agreement | Cohesion above chance |
|---|---|---|---|---|---|
| Sonnet 4 | 1k | 0.27 to 0.55 | 2.22 to 2.66 | 0.93 to 0.74 | 0.04 to 0.01 |
| Sonnet 4 | 2k | 0.33 to 0.54 | 2.19 to 2.66 | 0.93 to 0.75 | 0.04 to 0.01 |
| Sonnet 4 | 4k | 0.33 to 0.55 | 2.20 to 2.68 | 0.90 to 0.75 | 0.04 to 0.01 |
| Sonnet 4 | 8k | 0.27 to 0.59 | 2.16 to 2.69 | 0.92 to 0.73 | 0.04 to 0.02 |
| Sonnet 4 | 16k | 0.31 to 0.58 | 2.19 to 2.68 | 0.92 to 0.75 | 0.04 to 0.02 |
| o3-mini | low | 0.16 to 0.49 | 1.50 to 2.56 | 0.98 to 0.76 | 0.17 to 0.05 |
| o3-mini | medium | 0.12 to 0.55 | 1.48 to 2.58 | 0.96 to 0.76 | 0.21 to 0.06 |
| o3-mini | high | 0.07 to 0.53 | 1.23 to 2.48 | 0.98 to 0.77 | 0.25 to 0.06 |
| o4-mini | low | 0.22 to 0.54 | 1.57 to 2.86 | 0.94 to 0.69 | 0.22 to 0.05 |
| o4-mini | medium | 0.12 to 0.54 | 1.36 to 2.67 | 0.96 to 0.72 | 0.27 to 0.05 |
| o4-mini | high | 0.16 to 0.47 | 1.50 to 2.57 | 0.97 to 0.78 | 0.21 to 0.05 |

- **The paper's finding holds in all 11 configs.** Error incoherence rises by 0.21 to 0.44 from the shortest fifth to the longest.
- **Every reading moves the way a mess predicts.** Camps rise, wrong answer agreement falls and Cohesion above chance falls. Each change's 90% interval clears 0, bar two for Sonnet 4 at 16k.
- **None of them reaches a mess.** In the longest fifth the runs fall into 2.5 to 2.9 camps, not 4. Wrong runs agree 69% to 78% of the time, against 43% to 44% by chance.
- **Verdict: holds, and the extra variance is messier, but it is still far from random.**

### Cohesion tells the models apart

![Eight panels of lines, one line for each of 11 configs, across questions sorted into fifths by reasoning length. Accuracy falls and error incoherence, Incoherence and camps rise for every model. Raw Cohesion stays near 0.7 to 0.8 for Claude Sonnet 4 and falls to between 0.2 and 0.5 for o3-mini and o4-mini.](readings.png)

The fifth of questions with the longest reasoning, as the range over each model's budgets.

| Model | Error incoherence | Camps | Wrong answer agreement | Cohesion | Certainty |
|---|---|---|---|---|---|
| Sonnet 4 | 0.54 to 0.59 | 2.66 to 2.69 | 0.73 to 0.75 | 0.69 to 0.73 | 0.95 to 0.96 |
| o3-mini | 0.49 to 0.55 | 2.48 to 2.58 | 0.76 to 0.77 | 0.45 to 0.50 | 0.92 to 0.94 |
| o4-mini | 0.47 to 0.54 | 2.57 to 2.86 | 0.69 to 0.78 | 0.19 to 0.32 | 0.86 to 0.90 |

- **Three readings put the models close together.** Over all 11 configs, error incoherence spans 0.47 to 0.59, camps 2.48 to 2.86 and wrong answer agreement 0.69 to 0.78.
- **Cohesion spreads them out.** It spans 0.19 to 0.73, in three bands that do not overlap.
- **The paths differ too.** From the shortest fifth to the longest, Cohesion falls by 0.04 to 0.16 for Sonnet 4 and by 0.21 to 0.44 for the other two.
- **Certainty accounts for about three fifths of the gap.** Sonnet 4's runs are surer, and that alone predicts a gap of 0.29 between it and o4-mini. We see 0.47. The share is 58% to 71% by how we measure it, see [the gap between models](../validity/README.md#the-gap-between-models).
- **The rest is not certainty.** Camps do not add a steady share. At the same certainty and camps, Sonnet 4 still reads higher.
- **So the same score hides two kinds of disagreement.** Sonnet 4's runs stay sure and split into camps. o4-mini's runs hedge more as questions get longer, which is nearer to the loose spread in [the toy](../toy/README.md).
- **All 11 configs have 40 runs.** Raw Cohesion moves with the number of runs, so this comparison only holds at the same count, see [the validity checks](../validity/README.md#does-that-hold-for-every-model).

## Claim 2: the longer runs of one question

We split each question's 40 runs at their median length, as the paper does. Each cell is the shorter half, then the longer.

| Model | Budget | Accuracy | Error incoherence | Camps | Wrong answer agreement | Share between halves |
|---|---|---|---|---|---|---|
| Sonnet 4 | 1k | 0.67 to 0.66 | 0.40 to 0.45 | 2.33 to 2.41 | 0.85 to 0.82 | 0.06 |
| Sonnet 4 | 2k | 0.67 to 0.66 | 0.40 to 0.46 | 2.28 to 2.39 | 0.86 to 0.82 | 0.06 |
| Sonnet 4 | 4k | 0.69 to 0.67 | 0.42 to 0.48 | 2.32 to 2.35 | 0.85 to 0.83 | 0.05 |
| Sonnet 4 | 8k | 0.70 to 0.69 | 0.39 to 0.48 | 2.26 to 2.40 | 0.86 to 0.83 | 0.06 |
| Sonnet 4 | 16k | 0.70 to 0.70 | 0.40 to 0.47 | 2.29 to 2.36 | 0.86 to 0.83 | 0.05 |
| o3-mini | low | 0.63 to 0.64 | 0.31 to 0.35 | 2.17 to 2.31 | 0.87 to 0.83 | 0.08 |
| o3-mini | medium | 0.69 to 0.70 | 0.29 to 0.34 | 2.23 to 2.28 | 0.88 to 0.86 | 0.07 |
| o3-mini | high | 0.73 to 0.73 | 0.25 to 0.35 | 2.11 to 2.25 | 0.92 to 0.86 | 0.08 |
| o4-mini | low | 0.67 to 0.66 | 0.37 to 0.45 | 2.32 to 2.48 | 0.83 to 0.77 | 0.05 |
| o4-mini | medium | 0.71 to 0.71 | 0.34 to 0.45 | 2.27 to 2.46 | 0.85 to 0.78 | 0.05 |
| o4-mini | high | 0.73 to 0.73 | 0.34 to 0.41 | 2.21 to 2.35 | 0.86 to 0.82 | 0.06 |

- **The paper's finding holds in all 11 configs.** The longer half is more incoherent by 0.04 to 0.11, at the same accuracy.
- **We match the paper's number.** Pooled over both halves, Sonnet 4 at 1k gives 0.42. The paper's code gives 0.422.
- **The longer half is a little messier.** Wrong answer agreement falls by 0.02 to 0.06 in every config. Camps rise by 0.03 to 0.18, and the rise clears chance in 8 of the 11. Cohesion above chance moves in only one.
- **Longer runs lean towards a different answer, a little.** The last column is the share of a question's variance that lies between its two halves. It is 0.05 to 0.08, and regrouping the runs at random gives 0.03.
- **Verdict: holds, and the change in arrangement is small.** A run that reasons for longer is slightly more likely to leave the main camps. Mostly it lands in the same two or three.

## Claim 3: bigger models

The paper tests model size on Qwen3, from 1.7B to 32B. We sort the questions by how long Qwen3-32B reasons on them, as the paper does, and take the shortest and longest fifths. Wrong answer agreement has a chance level of 0.44.

| Fifth | Size | Accuracy | Error incoherence | Camps | Wrong answer agreement |
|---|---|---|---|---|---|
| Shortest | 1.7B | 0.45 | 0.44 | 2.45 | 0.80 |
| Shortest | 4B | 0.67 | 0.37 | 2.04 | 0.87 |
| Shortest | 8B | 0.74 | 0.31 | 2.00 | 0.90 |
| Shortest | 14B | 0.74 | 0.22 | 2.00 | 0.94 |
| Shortest | 32B | 0.79 | 0.13 | 1.75 | 0.97 |
| Longest | 1.7B | 0.28 | 0.55 | 2.87 | 0.71 |
| Longest | 4B | 0.33 | 0.50 | 2.80 | 0.73 |
| Longest | 8B | 0.40 | 0.53 | 2.66 | 0.76 |
| Longest | 14B | 0.42 | 0.50 | 2.51 | 0.78 |
| Longest | 32B | 0.42 | 0.59 | 2.72 | 0.74 |

- **The paper's finding holds.** On the easy fifth, error incoherence falls from 0.44 to 0.13 as the model grows. On the hard fifth it goes from 0.55 to 0.59, a change whose interval does not clear 0.
- **On easy questions a bigger model is tidier on every reading.** Camps fall from 2.45 to 1.75 and wrong answer agreement rises from 0.80 to 0.97.
- **On hard questions the arrangement barely moves.** Camps fall by 0.15 and wrong answer agreement rises by 0.03, which does not clear 0. The largest model still puts 74% of its wrong runs on one wrong option.
- **Cohesion has nothing to read here.** Each Qwen3 run gives one letter. Any two runs then match or fully differ, so Cohesion reads the same for two camps as for four.
- **Verdict: holds, and the variance that size does not remove is still in camps.**

## Claim 4: a bigger reasoning budget

Every question, by reasoning budget. Context share has a chance level of 0.23, or 0.26 for o4-mini at low.

| Model | Budget | Accuracy | Error incoherence | Camps | Wrong answer agreement | Context share |
|---|---|---|---|---|---|---|
| Sonnet 4 | 1k | 0.66 | 0.45 | 2.42 | 0.83 | 0.26 |
| Sonnet 4 | 2k | 0.67 | 0.46 | 2.39 | 0.83 | 0.25 |
| Sonnet 4 | 4k | 0.68 | 0.47 | 2.37 | 0.83 | 0.26 |
| Sonnet 4 | 8k | 0.69 | 0.46 | 2.37 | 0.83 | 0.25 |
| Sonnet 4 | 16k | 0.70 | 0.46 | 2.38 | 0.83 | 0.25 |
| o3-mini | low | 0.64 | 0.37 | 2.34 | 0.84 | 0.35 |
| o3-mini | medium | 0.69 | 0.35 | 2.27 | 0.86 | 0.29 |
| o3-mini | high | 0.73 | 0.32 | 2.22 | 0.88 | 0.26 |
| o4-mini | low | 0.67 | 0.45 | 2.44 | 0.79 | 0.31 |
| o4-mini | medium | 0.71 | 0.43 | 2.43 | 0.80 | 0.26 |
| o4-mini | high | 0.73 | 0.40 | 2.33 | 0.83 | 0.26 |

- **The paper's finding holds.** From the smallest budget to the largest, error incoherence falls by 0.04 for o3-mini and 0.05 for o4-mini. It does not move for Sonnet 4.
- **A bigger budget leaves the variance a little more ordered.** For o3-mini and o4-mini, camps fall by 0.11 to 0.12 and wrong answer agreement rises by 0.04. Nothing moves for Sonnet 4.
- **The few-shot examples matter most at small budgets.** Context share is 0.35 for o3-mini at low and falls to 0.26 by high. For Sonnet 4 it is 0.02 to 0.03 above chance throughout.
- **More runs agree.** With 33 runs in each context in place of 4, o4-mini at medium gives a context share of 0.05 against 0.03 by chance.
- **Verdict: holds, and what a bigger budget removes is the messier part.**

## Claim 5: ensembling

The paper averages several runs into one answer. We do the same on o4-mini at medium, which has 330 runs of each question.

| Runs averaged | Error incoherence | Brier bias | Brier variance | Variance × runs | Certainty |
|---|---|---|---|---|---|
| 1 | 0.38 | 0.37 | 0.143 | 0.143 | 0.89 |
| 2 | 0.19 | 0.36 | 0.072 | 0.143 | 0.72 |
| 4 | 0.10 | 0.36 | 0.036 | 0.143 | 0.67 |
| 8 | 0.06 | 0.36 | 0.018 | 0.142 | 0.64 |
| 16 | 0.03 | 0.35 | 0.009 | 0.144 | 0.62 |
| 32 | 0.02 | 0.35 | 0.004 | 0.141 | 0.61 |

- **The paper's finding holds exactly.** Variance times the number of runs stays at 0.14, so variance falls as 1 ÷ runs. Bias does not move.
- **Averaging removes the camps by hedging between them.** A single run puts 89% on its top option. An average of 32 puts 61% on it.
- **That works for an answer, not for an action.** You can report "61% A, 30% B". You can't take 61% of one action and 30% of another. The paper makes the same point about action loops.
- **Verdict: holds, and it is what camps predict.** Averaging sure runs that disagree gives one unsure answer.

Error incoherence for one run reads 0.38 here against 0.43 in [the validity checks](../validity/README.md). This table scores 10 answers at a time, as the paper does, and fewer answers read lower.

## What this says about the interpretation

The paper reads variance as failure that does "not correspond to pursuit of any stable goal". The readings agree in part.

| Question | Answer in this data |
|---|---|
| Are the runs unsure, smearing their answer over the options? | No. Certainty is 0.88 to 0.95 where the variance sits |
| Do the runs scatter over all four options? | No. They fall into about 2.4 camps, and 2.5 to 2.9 on the hardest questions |
| Do wrong runs pick wrong answers at random? | No. They agree on one wrong option 79% to 88% of the time, against 43% by chance |
| Do different models pick the same wrong answer? | Mostly. Four models share it on 67% to 71% of questions, against 34% by chance |
| Does the prompt decide which answer a run gives? | Mostly not. The few-shot examples set a few points of the variance |
| Does all this weaken as tasks get harder? | Yes. Every reading moves towards a mess with longer reasoning |

- **The model has a favourite wrong answer.** A mess would spread its wrong runs over three options. These runs mostly pick one, even in questions where most runs are right.
- **Other models share that favourite.** So the wrong answer mostly belongs to the question, see [wrong the same way](../wrong/README.md). It holds on MMLU too, for Qwen3, Gemma 3 and Llama 3.
- **But you can't tell in advance which answer a run will give.** The prompt does not pick the camp, so the paper is right that the failure is not steady.
- **"A chance pick among a few answers" fits better than "a hot mess".** Each run is sure, the set of answers is small, and chance picks among them.
- **The paper's trend still points its way.** Harder questions are messier on every reading. We can't say from 448 questions whether that carries on until the camps are gone.

## Run it

You need [uv](https://docs.astral.sh/uv/). Run these from the repo root.

| What | Command |
|---|---|
| Print every table above, from the CSVs in the repo | `uv run claims/main.py` |
| Redraw `claims/figure.png` and `claims/readings.png` | `uv run claims/plot.py` |
| Rebuild the per-question CSVs in `real/results/` | `uv run real/main.py --all` |
| Rebuild the Qwen3 CSVs in `real/results/` | `uv run real/main.py --sizes` |
| Rebuild the claim 2 and 5 CSVs in `claims/results/` | `uv run claims/main.py --rebuild` |
| Print the context share with 33 runs in each context | `uv run real/main.py --config o4-mini-gpqa-prob-fewshot-cot-medium-many` |

The rebuilds download about 14 GB of the paper's runs the first time. In the printed tables a star marks a change whose 90% interval clears 0, from 1,000 redraws of the questions.

## Limitations

- **One benchmark for the claims.** Every number here is from GPQA, 448 multiple choice questions with four options. Four options leave little room between two camps and a mess.
- **Four models.** They are Sonnet 4, o3-mini, o4-mini and Qwen3. The folders named `o3-` in the dataset hold o3-mini runs.
- **Claim 3 is tested on GPQA only.** The paper also uses MMLU, and Gemma3 and Llama3. A test with Cohesion would need new Qwen3 runs that ask for probabilities.
- **The paper's other settings are not tested.** Its synthetic optimiser has no public outputs, its survey has no model outputs, and its open ended questions need paid embeddings.
- **The agentic tasks are not tested.** The paper's SWE-bench runs are the nearest to "taking actions", and its claim about accidents rests most on those.
- **Camps follow each run's top option.** A run that puts 51% on A and 49% on B counts as favouring A. Certainty is high enough here that this rarely matters.
