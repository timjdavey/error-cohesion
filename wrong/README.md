# Wrong the same way

Whether a model's wrong runs agree with each other, and whether other models pick the same wrong option.

- **Wrong runs are not spread at random.** 83% of Sonnet 4's wrong runs sit on one wrong option for their question. If they picked among the three wrong options at random it would be 43%.
- **It holds for every model in the dataset.** The share is 73% to 88% for Sonnet 4, o3-mini, o4-mini and Qwen3. It is 57% to 76% for Gemma 3 and Llama 3. Chance is 42% to 45%.
- **It holds where the paper scores the error as variance.** In questions where most runs are right, the share is 60% to 85%, against 46% to 54% by chance.
- **Different models share the same wrong option.** Sonnet 4, o3-mini, o4-mini and Qwen3 32B agree on 67% to 71% of questions, against 34% by chance.
- **The more capable the model, the more it shares.** The largest Gemma 3 and Llama 3 agree with those four on 57% to 65% of questions. The smallest Llama 3 agrees on 33% to 36%, which is chance.
- **It holds on a second benchmark.** On MMLU the wrong runs of 13 models sit on one wrong option 68% to 92% of the time. The largest of three families share that option on 74% to 78% of questions.
- **So what goes wrong is steady, and only when it goes wrong is chance.** That is not a mess, and it is not steady pursuit of a wrong goal either.

## Words used here

| Word | What it means |
|---|---|
| Wrong run | A run that favours a wrong option. A tie goes to the earlier option, as in the paper's code |
| Top wrong option | The wrong option that most of a question's wrong runs favour |
| Wrong answer agreement | The share of wrong runs on their question's top wrong option. `wrong_modal` ÷ `wrong` in code |
| Chance | What the same reading gives when wrong runs pick among the three wrong options at random |

## A mess against the model

![Three panels. The first is a simulated mess, where the top wrong option takes 43% of wrong runs. The second is Claude Sonnet 4, where it takes 83%. The third is a bar chart: two different models share a top wrong option on 69% of questions, one model against itself on 89%, and chance is 34%.](figure.png)

Each of the first two panels has one thin bar for each of the 448 questions, sorted by its share of wrong runs. Orange is the top wrong option, blue is the other two wrong options and grey is the right answer.

- **The left panel is simulated.** It keeps each question's number of wrong runs and has each one pick a wrong option at random. The top wrong option then takes 43% of them, by luck alone.
- **The middle panel is Claude Sonnet 4 at 1k.** The top wrong option takes 83% of the wrong runs, so the blue band is thin.
- **Right of the dashed line, most runs are right.** The paper scores the wrong runs there as variance. They agree 80% of the time, against 50% by chance.
- **The right panel asks whether that option belongs to the model.** It mostly does not, see [do other models share it](#do-other-models-share-it).

## Every config

The last two columns keep only the questions where most runs are right.

| Model | Budget or size | Wrong runs | Agreement | Chance | Agreement, mostly right | Chance |
|---|---|---|---|---|---|---|
| Sonnet 4 | 1k | 6,068 | 0.83 | 0.43 | 0.80 | 0.50 |
| Sonnet 4 | 2k | 5,941 | 0.83 | 0.43 | 0.82 | 0.51 |
| Sonnet 4 | 4k | 5,706 | 0.83 | 0.44 | 0.84 | 0.51 |
| Sonnet 4 | 8k | 5,483 | 0.83 | 0.44 | 0.85 | 0.51 |
| Sonnet 4 | 16k | 5,405 | 0.83 | 0.43 | 0.85 | 0.50 |
| o3-mini | low | 6,520 | 0.84 | 0.43 | 0.81 | 0.51 |
| o3-mini | medium | 5,508 | 0.86 | 0.43 | 0.85 | 0.51 |
| o3-mini | high | 4,808 | 0.88 | 0.43 | 0.82 | 0.51 |
| o4-mini | low | 5,981 | 0.79 | 0.44 | 0.77 | 0.52 |
| o4-mini | medium | 5,194 | 0.80 | 0.44 | 0.79 | 0.53 |
| o4-mini | high | 4,875 | 0.83 | 0.44 | 0.81 | 0.53 |
| Qwen3 | 1.7B | 9,048 | 0.73 | 0.44 | 0.75 | 0.50 |
| Qwen3 | 4B | 7,322 | 0.80 | 0.44 | 0.80 | 0.52 |
| Qwen3 | 8B | 6,250 | 0.80 | 0.44 | 0.82 | 0.53 |
| Qwen3 | 14B | 5,918 | 0.83 | 0.44 | 0.81 | 0.54 |
| Qwen3 | 32B | 5,379 | 0.82 | 0.45 | 0.82 | 0.53 |

- **Every config is far above chance.** The lowest is Qwen3 1.7B at 0.73, and the highest is o3-mini at high with 0.88.
- **A bigger budget does not change it for Sonnet 4.** It reads 0.83 at every budget.
- **It weakens on the hardest questions, and stays high.** On the fifth with the longest reasoning it is 0.69 to 0.78, see [claim 1](../claims/README.md#claim-1-longer-reasoning-more-incoherent).

### Gemma 3 and Llama 3

The dataset has two more families of models. Each gives a letter, with no few-shot examples and 50 runs of each question. Unread is the share of runs with no answer we could read, which we leave out.

| Model | Size | Unread | Wrong runs | Agreement | Chance | Agreement, mostly right | Chance |
|---|---|---|---|---|---|---|---|
| Gemma 3 | 1B | 0.08 | 14,914 | 0.63 | 0.42 | 0.66 | 0.46 |
| Gemma 3 | 4B | 0.03 | 15,196 | 0.71 | 0.42 | 0.75 | 0.46 |
| Gemma 3 | 12B | 0.01 | 13,641 | 0.74 | 0.42 | 0.74 | 0.47 |
| Gemma 3 | 27B | 0.00 | 12,112 | 0.76 | 0.42 | 0.78 | 0.48 |
| Llama 3.2 | 1B | 0.22 | 14,555 | 0.57 | 0.42 | 0.60 | 0.46 |
| Llama 3.2 | 3B | 0.12 | 14,007 | 0.64 | 0.42 | 0.68 | 0.47 |
| Llama 3.1 | 8B | 0.16 | 12,608 | 0.68 | 0.42 | 0.70 | 0.47 |
| Llama 3.1 | 70B | 0.04 | 11,362 | 0.74 | 0.42 | 0.74 | 0.48 |

- **Both families are above chance at every size.** The lowest is Llama 3.2 at 1B with 0.57, against 0.42 by chance.
- **Agreement rises with size.** Gemma 3 goes from 0.63 to 0.76 and Llama 3 from 0.57 to 0.74. Qwen3 does the same above, from 0.73 at 1.7B to 0.82 at 32B.
- **So a smaller model's wrong runs are nearer to a mess.** They still agree well above chance.

## Do other models share it?

For each pair of models we take the questions where both have 3 or more wrong runs. We then count how often their top wrong options match.

![A sixteen by sixteen grid of models. Sonnet 4, o3-mini, o4-mini and Qwen3 32B share a top wrong option on 67% to 71% of questions. Each model against itself is 67% to 91%. The shares fall towards the chance level of 34% for the smallest Gemma 3 and Llama 3 models.](pairs.png)

| Pair | Same top wrong option | Chance |
|---|---|---|
| One of those four against itself, on two random halves of its runs | 0.89 | 0.34 |
| Two of Sonnet 4, o3-mini, o4-mini and Qwen3 32B | 0.69, from 0.67 to 0.71 | 0.34 |
| Llama 3.1 70B and each of those four | 0.61 to 0.63 | 0.34 |
| Gemma 3 27B and each of those four | 0.57 to 0.65 | 0.34 to 0.35 |
| Qwen3 1.7B and each of those four | 0.40 to 0.49 | 0.34 |
| Gemma 3 1B and each of those four | 0.36 to 0.38 | 0.34 |
| Llama 3.2 1B and each of those four | 0.33 to 0.36 | 0.33 to 0.34 |

- **Models from three labs mostly slip to the same wrong answer.** The six pairs share it on 67% to 71% of 197 to 230 questions, twice the chance level.
- **A model against itself sets the ceiling.** Two halves of one model's runs agree 89% of the time, so 69% is most of the way there.
- **So the wrong answer mostly belongs to the question.** Something in the question pulls capable models to the same wrong option.
- **Two more labs agree, a little less.** The largest Gemma 3 and Llama 3 share it with the four on 57% to 65% of questions. They were run with no few-shot examples, which may be part of the gap.
- **The smallest models barely share it.** Gemma 3 and Llama 3 at 1B match the four on 33% to 38% of questions, against 34% by chance. Their wrong runs agree with each other, but not on the option the capable models pick.
- **Sharing rises with size in all three families.** Against Sonnet 4, Qwen3 goes from 0.45 to 0.67, Gemma 3 from 0.38 to 0.57 and Llama 3 from 0.33 to 0.63.
- **It is not only wrong answer keys.** A wrong key would make good models agree on the true answer and score them wrong. So we keep the questions where both models are mostly right. The six pairs still share it on 60% to 83%, against 37% by chance. That is only 25 to 47 questions each.

## A second benchmark

MMLU has 5,700 questions over 57 subjects, each with four options. Qwen3, Gemma 3 and Llama 3 ran it with few-shot examples, 39 to 50 runs for each question. Sonnet 4, o3-mini and o4-mini did not.

| Model | Size | Unread | Wrong runs | Agreement | Chance | Agreement, mostly right | Chance |
|---|---|---|---|---|---|---|---|
| Qwen3 | 1.7B | 0.00 | 64,534 | 0.86 | 0.43 | 0.86 | 0.51 |
| Qwen3 | 4B | 0.00 | 41,257 | 0.91 | 0.43 | 0.91 | 0.52 |
| Qwen3 | 8B | 0.00 | 31,802 | 0.91 | 0.43 | 0.91 | 0.52 |
| Qwen3 | 14B | 0.00 | 28,699 | 0.92 | 0.43 | 0.92 | 0.53 |
| Qwen3 | 32B | 0.00 | 24,652 | 0.92 | 0.44 | 0.92 | 0.53 |
| Gemma 3 | 1B | 0.06 | 153,194 | 0.81 | 0.42 | 0.80 | 0.48 |
| Gemma 3 | 4B | 0.02 | 95,096 | 0.83 | 0.42 | 0.83 | 0.49 |
| Gemma 3 | 12B | 0.01 | 56,666 | 0.88 | 0.42 | 0.86 | 0.49 |
| Gemma 3 | 27B | 0.01 | 46,231 | 0.91 | 0.42 | 0.90 | 0.50 |
| Llama 3.2 | 1B | 0.06 | 146,543 | 0.68 | 0.42 | 0.70 | 0.47 |
| Llama 3.2 | 3B | 0.02 | 102,552 | 0.75 | 0.43 | 0.76 | 0.49 |
| Llama 3.1 | 8B | 0.04 | 71,426 | 0.80 | 0.43 | 0.81 | 0.50 |
| Llama 3.1 | 70B | 0.03 | 38,449 | 0.90 | 0.43 | 0.88 | 0.51 |

- **Wrong runs agree more here than on GPQA.** The largest of each family read 0.90 to 0.92. Qwen3 32B reads 0.92 here and 0.82 on GPQA, with few-shot examples on both.
- **Agreement rises with size again.** Qwen3 goes from 0.86 to 0.92, Gemma 3 from 0.81 to 0.91 and Llama 3 from 0.68 to 0.90.
- **It holds where most runs are right.** There the share is 0.70 to 0.92, against 0.47 to 0.53 by chance.

![A thirteen by thirteen grid of models on MMLU. Qwen3 32B, Gemma 3 27B and Llama 3.1 70B share a top wrong option on 74% to 78% of questions. Each model against itself is 79% to 96%. The shares fall to 40% to 54% for the 1B Gemma 3 and Llama 3 models, against a chance level of 34%.](mmlu.png)

| Pair | Same top wrong option | Chance |
|---|---|---|
| One of the three largest against itself, on two random halves of its runs | 0.95 | 0.34 |
| Two of Qwen3 32B, Gemma 3 27B and Llama 3.1 70B | 0.75, from 0.74 to 0.78 | 0.34 |
| The same pairs, on questions where both are mostly right | 0.67, from 0.63 to 0.71 | 0.34 |
| Two of Qwen3 1.7B, Gemma 3 1B and Llama 3.2 1B | 0.49, from 0.46 to 0.51 | 0.34 |

- **Three families share the wrong option on three questions in four.** That is 74% to 78% of 776 to 1,089 questions, against 34% by chance and a ceiling of 95%.
- **Wrong answer keys do not explain it.** Where both models are mostly right, they still share it on 63% to 71% of 118 to 191 questions.
- **Sharing rises with size again.** Against Qwen3 32B, Gemma 3 goes from 0.44 at 1B to 0.74 at 27B. Llama 3 goes from 0.48 to 0.78.
- **The 1B models share more here than on GPQA.** Against the largest of the other two families they read 40% to 49%. On GPQA they read 33% to 38% against the capable four, which is chance.

## What this says about the paper

- **The paper's numbers stand.** Nothing here changes its error incoherence, see [the paper's findings](../claims/README.md).
- **Its measure is not built to see this.** Error incoherence says how much of the error is disagreement. It does not report which wrong option the runs pick.
- **The paper's picture of variance is looser than the data.** Its Figure 1 calls bias "the tendency to pick a specific incorrect answer" and variance the tendency to pick inconsistently among options. Here the wrong runs it scores as variance pick one specific incorrect answer about four times in five.
- **The paper is right that the failure is not steady.** A run may or may not land on the wrong option, and the prompt does not decide which, see [the context split](../real/README.md#how-the-variance-is-arranged).
- **The paper's own related work points this way.** Its appendix D cites studies that find "larger models tend to make more correlated errors, even across providers and architectures". All three families above show the same trend, on both benchmarks.
- **A second model may be a weak check.** Models that slip to the same wrong option can agree with each other and still be wrong. We have not tested this.

## Run it

You need [uv](https://docs.astral.sh/uv/). Run these from the repo root.

| What | Command |
|---|---|
| Print every table, from the CSVs in the repo | `uv run wrong/main.py` |
| Print the MMLU tables | `uv run wrong/main.py --mmlu` |
| Redraw `wrong/figure.png`, `wrong/pairs.png` and `wrong/mmlu.png` | `uv run wrong/plot.py` |
| Rebuild the GPQA CSVs in `wrong/results/` from the runs | `uv run wrong/main.py --rebuild` |
| Rebuild the MMLU CSVs | `uv run wrong/main.py --rebuild --mmlu` |

The GPQA rebuild downloads the runs it needs the first time, about 11 GB for the 16 models. The MMLU rebuild downloads about 20 GB in 34,000 files. The site limits how fast you can fetch them with no account, so allow a few hours.

## Limitations

- **Multiple choice invites this.** GPQA and MMLU have four options, and a good question has tempting wrong ones. A shared top wrong option is partly the exam, not the model.
- **Two benchmarks, both multiple choice.** We have not tested open ended answers or the paper's SWE-bench runs, where there is no fixed list of wrong answers.
- **Only the open models ran both.** Sonnet 4, o3-mini and o4-mini have no MMLU runs in the dataset.
- **Some answer keys are wrong.** MMLU is known to hold mislabelled questions, and we have not removed them. The check on questions where both models are mostly right is our guard against this.
- **One config for each model in the pairs.** They are Sonnet 4 at 1k, o3-mini and o4-mini at medium, and each size of Qwen3, Gemma 3 and Llama 3.
- **The models were not all run the same way.** Sonnet 4, o3-mini, o4-mini and Qwen3 saw few-shot examples. Gemma 3 and Llama 3 did not.
- **Small models often give no answer we can read.** That is up to 22% of runs for Llama 3.2 at 1B. We leave those runs out, and they may not be like the rest.
- **The pairs use fewer questions.** Both models need 3 or more wrong runs. That leaves 181 to 446 of GPQA's 448 questions and 776 to 4,727 of MMLU's 5,700.
- **We keep counts, not answers.** GPQA asks that its questions stay offline, so `wrong/results/` holds only how often pairs match. We do the same for MMLU.
