# error-cohesion

From [Hot Mess of AI](https://arxiv.org/abs/2601.23045) paper:

> AI can fail because it is misaligned, and produces consistent but undesired outcomes, or because it is incoherent, and does not produce consistent outcomes at all. These failures correspond to bias and variance respectively. As we extrapolate risks from AI, it is important to understand whether failures from more capable models performing more complex tasks will be bias or variance dominated. Bias dominated failures will look like model misalignment, while variance dominated failures will resemble industrial accidents.

Error incoherence measures how much of a model's error comes from variance. By design, it doesn't say how that variance is arranged. The answers could be spread at random, or they could fall into a few organised camps.

Cohesion ([easy explainer](https://timjdavey.com/cohesion/), [paper](https://doi.org/10.3390/e25121605), [package](https://github.com/timjdavey/incoherence)) is one way to measure that second question. It's designed to sit alongside Incoherence ([easy explainer](https://timjdavey.com/incoherence/), [paper](https://doi.org/10.3390/e26080683)) a similar measure to the variance above but [differ in specific ways](compare/README.md).

Below shows a [toy example](toy/README.md):

![Three panels of 30 samples each. The first has a different mix in every row, the second has five camps and the third has two camps. All three have the same error incoherence.](toy/figure.png)

In terms of the framing above, high error incoherence with low Cohesion will look like a hot mess. But a high error incoherence with high Cohesion may look more like a few steady behaviours than a hot mess and slightly more like misalignment than industrial accidents.

A [quick trial](real/README.md) of the paper's public GPQA runs show there's likely something here to investigate:

![Three panels of 40 runs each, from real GPQA questions. The first has four loose camps of soft answers and Cohesion 0.19. The second has two camps of mostly certain answers and Cohesion 0.76. The third has two camps of fully certain answers and Cohesion 0.95. All three have an error incoherence between 0.50 and 0.57.](real/figure.png)

## What it says about the paper's findings

We then [went back to the paper's findings](claims/README.md) on its public GPQA runs, across Sonnet 4, o3-mini, o4-mini and five sizes of Qwen3.

![Three panels of lines, one line for each of 11 configs, across questions sorted into fifths by reasoning length. Error incoherence rises, the runs split into more camps, and wrong runs agree less but stay well above chance.](claims/figure.png)

| The paper's finding | Holds here? | How the variance is arranged |
|---|---|---|
| Questions with longer reasoning have more incoherent errors | Yes, in all 11 configs | Messier with length, but far from random. On the longest fifth, wrong runs still agree 69% to 78% of the time, against 43% by chance |
| Within one question, the longer runs are more incoherent | Yes, in all 11 configs | Only a little messier. Longer runs mostly land in the same two or three camps |
| A bigger reasoning budget cuts incoherence a little | Yes, for o3-mini and o4-mini | What it removes is the messier part |
| Bigger models are not more coherent on hard questions | Yes, on Qwen3 | The variance that size does not remove is still in camps. The largest model puts 74% of its wrong runs on one wrong option |
| Averaging runs cuts variance | Yes, exactly as 1 ÷ runs | It removes the camps by hedging between them. Certainty falls from 0.89 to 0.61 |

- **The paper's numbers stand.** We reproduce them from its own runs and code.
- **The variance is not a smear.** Each run is sure of its answer, the runs fall into about 2.4 camps, and wrong runs mostly pick the same wrong option.
- **It is not steady either.** The prompt does not decide which camp a run lands in, so you can't tell in advance what a run will answer.
- **Raw Cohesion could not carry these tests alone.** On this data it is mostly a reading of how sure each run is, see [the validity checks](validity/README.md). The tests use Cohesion above a shuffled baseline, next to two simpler readings.

Thanks again to the Hot Mess authors for publishing their runs and loading code. The pilot would not be possible without both.
