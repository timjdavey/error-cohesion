# The real data

Cohesion on the Hot Mess paper's public GPQA runs, to see if [the toy](../toy/README.md) shows up in real models.

- **In this pilot, it seems to.** Real questions with the same error incoherence can have very different Cohesion. Some split into a few clear camps and others are spread out.
- **This is a pilot.** It covers one model at one setting, Claude Sonnet 4 with a 1k thinking budget. [The paper's findings](../claims/README.md) takes it to 11 configs.

## Three questions with the same score

![Three panels of 40 runs each, from real GPQA questions. The first has four loose camps of soft answers and Cohesion 0.19. The second has two camps of mostly certain answers and Cohesion 0.76. The third has two camps of fully certain answers and Cohesion 0.95. All three have an error incoherence between 0.50 and 0.57.](figure.png)

These are three real questions from Sonnet 4 at 1k. Each has an error incoherence between 0.50 and 0.57.

- **On the left, Cohesion is 0.19.** The runs split across all four options, and most of them hedge.
- **In the middle, Cohesion is 0.76.** Nearly every run picks A or B and is sure of it.
- **On the right, Cohesion is 0.95.** Every run is 100% sure, with 14 on A and 26 on D. This looks like the toy's two camps.

## It isn't just three questions

In 337 of the 448 questions, the runs disagree. We group those questions by error incoherence and look at the spread of Cohesion in each group.

| Error incoherence | Questions | Cohesion, 10th to 90th percentile |
|---|---|---|
| 0.0 to 0.2 | 44 | 0.40 to 0.95 |
| 0.2 to 0.4 | 33 | 0.28 to 0.95 |
| 0.4 to 0.6 | 30 | 0.27 to 0.95 |
| 0.6 to 0.8 | 21 | 0.25 to 0.91 |
| 0.8 to 1.0 | 209 | 0.54 to 0.97 |

- **Every group spans a wide range of Cohesion.** The narrowest still runs from 0.54 to 0.97.
- **The two measures pick up different things.** Error incoherence gives the share of error that is variance, and Cohesion asks whether that variance falls into camps. So Cohesion may be a useful second number next to error incoherence, as the toy suggests.
- **Reading error incoherence per question is our choice, not the paper's.** The paper pools it over a question set. Per question, it piles up near 1.0, see [open questions](#open-questions).

## How the variance is arranged

Cohesion is one reading of how the runs are arranged. Three simpler ones sit next to it, pooled over all 448 questions as the paper pools.

| Reading | Sonnet 4 at 1k | By chance |
|---|---|---|
| Share of pooled variance in questions with Cohesion of 0.8 or more | 0.57 | |
| Share of pooled variance in questions with Cohesion under 0.4 | 0.11 | |
| Camps, weighted by variance | 2.42 | |
| Certainty, weighted by variance | 0.95 | |
| Share of wrong runs on their question's most common wrong option | 0.83 | 0.43 |
| The same, in questions where most runs are right | 0.80 | 0.50 |
| Share of pooled variance between few-shot contexts | 0.25 | 0.23 |

- **A camp is the set of runs that favour the same option.** Camps is the effective number of them, from 1 when every run favours one option to 4 when the runs split evenly over all four.
- **Most of the variance is sure runs in two or three camps.** Where the variance sits, a run puts 95% on its top option on average, and the runs fall into 2.4 camps.
- **Wrong runs mostly agree with each other.** Of the 6,068 runs that favour a wrong option, 83% pick their question's most common wrong option. If wrong runs picked among the three wrong options at random, it would be 43%.
- **That holds where the error is variance.** In questions where most runs are right, the paper scores the wrong runs as variance. They still agree 80% of the time, against 50% by chance.
- **Other models pick the same wrong option.** See [wrong the same way](../wrong/README.md) for every config and for each pair of models.
- **The few-shot examples do not pick the camp.** Each question is run with 10 sets of few-shot examples, 4 runs each. Only 25% of the variance lies between those sets, and regrouping the runs at random gives 23%.
- **So this is neither a smear nor a steady response to the prompt.** The runs choose among a few answers, and chance decides which, not the prompt. Whether to call that a mess is the question the [open questions](#open-questions) turn on.

The variance shares use the paper's KL form. The Brier form gives 0.50, 0.15, 0.26 and 0.23 for the four shares, so the reading does not rest on how KL treats certain answers.

## Checking against the paper

Pooled the paper's way, our numbers give the same error incoherence as the paper's own code. The paper's figure for this config shows a slightly lower number, because it pools over half questions.

| How the runs are pooled | Where in the paper | Error incoherence |
|---|---|---|
| All 40 runs of each question, summed over the 448 questions | Eq. 2 | 0.45 |
| Each question's runs split in two at their median reasoning length, then summed over the 896 halves | Fig. 7(a), first Sonnet 4 point | 0.42 |

- **Our CSV gives 0.45.** That is total variance ÷ total error over the 448 questions, 3.25 ÷ (3.98 + 3.25). The paper's text and tables give no pooled number for this config, so this is the figure to check.
- **The paper's own code agrees.** Its loader and `process_question_metrics` from [haeggee/hot-mess-of-ai](https://github.com/haeggee/hot-mess-of-ai) give 0.4496 on the same runs, as we do. They also find the 7 unparsed answers listed for Sonnet 4 at 1k in the paper's Table 1.
- **Fig. 7(a) plots 0.42 for this config.** That figure works out bias and variance on each half of about 20 runs, the shorter and the longer, then pools the halves. The paper's `analyze_action_complexity` gives 0.422 at 1,207 tokens, which is where the point sits.
- **The 0.45 point in Fig. 7(a) is a different config.** It is a Sonnet 4 square, so a medium budget of 4k or 8k, not our 1k.

## The data

The paper's runs are public at [hot-mess/hot-mess-data](https://huggingface.co/datasets/hot-mess/hot-mess-data). We use `claude-sonnet-4-gpqa-prob-fewshot-cot-1k-2`, which has 40 runs of the 448 GPQA questions.

- **Each answer is four probabilities.** The model ends with a line like `<PROB>0.70, 0.05, 0.25, 0.00</PROB>`, so each question gives a 40 × 4 table, the same shape as the toy.
- **Parsing follows the paper's loader.** That is `load_model_data` in [haeggee/hot-mess-of-ai](https://github.com/haeggee/hot-mess-of-ai/blob/main/scripts/utils.py). An answer with no usable probabilities becomes uniform, as in the paper. That happened 7 times in 17,920 answers.
- **The Qwen3 runs give a letter, not probabilities.** Each becomes a sample with 100% on that letter, read with the paper's own patterns.
- **Each run also keeps its length and its few-shot context.** Length is the run's output tokens, which the paper uses as reasoning length. Runs with the same prompt hash saw the same few-shot examples.
- **The measures are the toy's, with the paper's smoothing.** Before taking logs we add 10⁻¹² to every option, as the paper does. The code lives in [`measures.py`](../measures.py), and the toy uses the same file.
- **We keep scores, not questions.** The paper's runs are MIT licensed, so please cite the paper as its [dataset card](https://huggingface.co/datasets/hot-mess/hot-mess-data) asks. GPQA asks that its questions not be posted online, so `real/results/` holds only per-question scores, with no question text, options or model answers.

## Run it

You need [uv](https://docs.astral.sh/uv/). The first run downloads about 550 MB into `data/`, which is gitignored.

| What | Command |
|---|---|
| Print the pooled error incoherence and both tables above | `uv run real/main.py` |
| Redraw the figure to `real/figure.png` | `uv run real/plot.py` |
| Run another config from the dataset | `uv run real/main.py --config o4-mini-gpqa-prob-fewshot-cot-high-2` |
| Run all 11 probability configs, about 6 GB | `uv run real/main.py --all` |
| Run the five Qwen3 model sizes, about 3.5 GB | `uv run real/main.py --sizes` |

Each run writes one row per question to `real/results/<config>.csv`. Parsed answers are cached in `data/cache/`, so a second run takes seconds.

## Open questions

These are worth a look next. We haven't tested any of them.

- **How much does certainty drive Cohesion?** When every run puts 100% on one option, Cohesion reads about 0.95 whatever the split, as [the toy](../toy/README.md#limitations) notes. Certainty is 0.95 where the variance sits, so much of the high Cohesion above may come from that.
- **Is a chance pick among two or three answers a mess?** The runs don't smear, and wrong runs agree. But the prompt doesn't pick the camp, so you can't tell in advance which answer a run will give.
- **Other models, settings and reasoning lengths are now tested.** See [the paper's findings](../claims/README.md), which covers 11 configs, and [the validity checks](../validity/README.md) on Cohesion itself.
- **How much certainty drives Cohesion depends on the model.** It is most of Cohesion for Sonnet 4 and less for o3-mini and o4-mini, see [every model](../validity/README.md#does-that-hold-for-every-model).
- **Per-question error incoherence piles up near 1.0.** When most runs are right and sure, the geometric mean puts almost all its weight on the right answer, so bias is near zero and any disagreement scores near 1. The paper pools over questions, so its numbers don't have this problem.
- **Cohesion still ignores the right answer.** As in the toy, two camps of wrong answers can score the same as one right camp and one wrong camp.
