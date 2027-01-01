"""The measures shared by the toy and the real data.

The Hot Mess measures follow the paper's KL form (arXiv:2601.23045). The mean
prediction is the normalised geometric mean of the samples, bias is
KL(truth || mean) and variance is the average KL(mean || sample). Error
incoherence is variance / (bias + variance).

Incoherence and Cohesion come from the `incoherence` package, with each sample
treated as one trial.

`structure` and `split` describe how the variance is arranged. A camp is the
set of samples that favour the same option.
"""

import incoherence as ic
import numpy as np

#: Laplace smoothing the paper uses before taking logs (EPS in its scripts/utils.py).
PAPER_EPS = 1e-12


def softmax(x):
    """Turn rows of log weights into probability vectors."""
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def smooth(p, eps):
    """Add `eps` to every option and renormalise, as the paper does, so logs stay finite."""
    return (p + eps) / (1 + p.shape[-1] * eps)


def hot_mess(p, truth=0, eps=0.0):
    """Return bias, variance and error incoherence for samples `p` (samples x options).

    `truth` is the index of the correct option. Set `eps` to smooth zeros first,
    which real answers need and the toy does not.
    """
    if eps:
        p = smooth(p, eps)
    mean = softmax(np.log(p).mean(0))
    bias = -np.log(mean[truth])
    variance = max(0.0, (mean * (np.log(mean) - np.log(p))).sum(1).mean())
    error = bias + variance
    return bias, variance, variance / error if error > 0 else 0.0


def measure(p, truth=0, eps=0.0):
    """Return the Hot Mess measures, then Incoherence and Cohesion, for samples `p`."""
    result = ic.measure_counts(p)  # each sample is one trial
    return (*hot_mess(p, truth, eps), result.incoherence, result.cohesion)


def brier(p, truth=0):
    """Return the paper's Brier bias and variance for samples `p`.

    The mean prediction is the plain mean here, not the geometric mean. Bias is
    its squared distance to the right answer and variance is the mean squared
    distance from each sample to it.
    """
    mean = p.mean(0)
    return ((np.eye(p.shape[1])[truth] - mean) ** 2).sum(), ((p - mean) ** 2).sum(1).mean()


def structure(p, truth=0):
    """Return certainty, camps, wrong samples and the most on one wrong option.

    Certainty is the mean of each sample's largest probability. Camps is the
    effective number of options the samples favour, from 1 when they all favour
    one to the number of options when they favour each equally. A tie goes to
    the earlier option, as `argmax` does in the paper's code.
    """
    top = p.argmax(1)
    share = np.bincount(top, minlength=p.shape[1]) / len(p)
    camps = np.exp(-(share[share > 0] * np.log(share[share > 0])).sum())
    wrong = np.bincount(top[top != truth], minlength=p.shape[1])
    return p.max(1).mean(), camps, int(wrong.sum()), int(wrong.max())


def _kl_variance(logp):
    """KL variance from log samples, as minus the log of the geometric mean's normaliser."""
    return max(0.0, -np.log(np.exp(logp.mean(0)).sum()))


def split(p, groups, eps=0.0):
    """Return the variance that lies between `groups`, in KL then Brier form.

    Both variances are exactly a between group part plus a within group part,
    for any grouping of the samples. The between part is the variance of the
    group means, weighted by group size. The within part is what is left, and
    the assert checks the two add up.
    """
    logp = np.log(smooth(p, eps) if eps else p)
    labels, counts = np.unique(groups, return_counts=True)
    weights = counts / len(p)
    members = [groups == label for label in labels]

    # The log of a group's geometric mean is its mean log sample, less its own normaliser.
    log_means = np.array([np.log(softmax(logp[m].mean(0))) for m in members])
    kl_between = max(0.0, -np.log(np.exp(weights @ log_means).sum()))
    kl_within = weights @ [_kl_variance(logp[m]) for m in members]
    assert np.isclose(kl_between + kl_within, _kl_variance(logp), atol=1e-8), "KL split is off"

    means = np.array([p[m].mean(0) for m in members])
    brier_between = weights @ ((means - p.mean(0)) ** 2).sum(1)
    return kl_between, brier_between


def cohesion_chance(p, rng, repeats=20):
    """Return the Cohesion `p` gives once each sample's options are shuffled.

    A shuffle keeps how sure every sample is and throws away which option it
    favours. Samples that are each sure of something read high on Cohesion
    whether or not they form camps, so this is the level to read Cohesion against.
    """
    return np.mean([ic.measure_counts(rng.permuted(p, axis=1)).cohesion for _ in range(repeats)])


def shuffled_split(p, groups, rng, eps=0.0, repeats=200):
    """Return the mean of `split` over random regroupings, the level chance alone gives."""
    return np.mean([split(p, rng.permutation(groups), eps) for _ in range(repeats)], 0)


def modal_chance(wrong, rng, options=3, repeats=200):
    """Return the most on one wrong option if `wrong` samples picked among them at random."""
    if wrong == 0:
        return 0.0
    return rng.multinomial(wrong, np.full(options, 1 / options), repeats).max(1).mean()


def readings(p, truth, rng, eps=0.0):
    """Return every reading of one set of samples as a dict, ready to be a CSV row."""
    bias, variance, error_incoherence, incoherence, cohesion = measure(p, truth, eps)
    certainty, camps, wrong, wrong_modal = structure(p, truth)
    brier_bias, brier_variance = brier(p, truth)
    return {
        "samples": len(p),
        "accuracy": (p.argmax(1) == truth).mean(),
        "bias": bias,
        "variance": variance,
        "error_incoherence": error_incoherence,
        "brier_bias": brier_bias,
        "brier_variance": brier_variance,
        "incoherence": incoherence,
        "cohesion": cohesion,
        "cohesion_chance": cohesion_chance(p, rng),
        "certainty": certainty,
        "camps": camps,
        "wrong": wrong,
        "wrong_modal": wrong_modal,
        "wrong_modal_chance": modal_chance(wrong, rng, p.shape[1] - 1),
    }


def pooled(c):
    """Pool per-question readings over a question set, the way the paper pools.

    `c` maps each name from `readings` to an array with one value per question.
    Error incoherence is total variance over total error. Cohesion, camps and
    certainty are means weighted by each question's KL variance, so they
    describe the questions where the paper's variance sits. Wrong answer
    agreement is the share of wrong samples on their question's most common
    wrong option.
    """
    variance, wrong = c["variance"].sum(), c["wrong"].sum()
    weights = c["variance"] / variance
    brier_error = c["brier_bias"].sum() + c["brier_variance"].sum()
    return {
        "accuracy": c["accuracy"].mean(),
        "error_incoherence": variance / (c["bias"].sum() + variance),
        "brier_error_incoherence": c["brier_variance"].sum() / brier_error,
        "cohesion": weights @ c["cohesion"],
        "cohesion_above_chance": weights @ (c["cohesion"] - c["cohesion_chance"]),
        "certainty": weights @ c["certainty"],
        "camps": weights @ c["camps"],
        "wrong_agreement": c["wrong_modal"].sum() / wrong,
        "wrong_agreement_chance": c["wrong_modal_chance"].sum() / wrong,
    }
