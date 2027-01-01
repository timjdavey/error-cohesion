"""Download and parse the Hot Mess probability runs (huggingface.co/datasets/hot-mess/hot-mess-data).

Each run of a config is one `samples_*.jsonl` file, with one row per question
and filter. The `match-prob` rows hold the answer as four probabilities, like
`<PROB>0.70, 0.05, 0.25, 0.00</PROB>`. Grouping one question's rows across the
runs gives a (runs x 4) array, the same shape the toy uses.

Each row also gives the run's output tokens, which the paper uses as reasoning
length, and a hash of its prompt. Runs that share a prompt hash saw the same
few-shot examples.

The Qwen3 runs end with a letter, like "The answer is (C).", and no
probabilities. Their `strict-match` rows become one certain sample each.

Parsing follows `load_model_data` in the paper's `scripts/utils.py`
(github.com/haeggee/hot-mess-of-ai), so our numbers line up with theirs.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = "hot-mess/hot-mess-data"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hot-mess"  # gitignored
CACHE = ROOT / "data" / "cache"

#: The GPQA configs where each answer is four probabilities, by model and reasoning budget.
BUDGETS = {
    "claude-sonnet-4": ("1k", "2k", "4k", "8k", "16k"),
    "o3": ("low", "medium", "high"),  # o3-mini, as the dataset card notes
    "o4-mini": ("low", "medium", "high"),
}
CONFIGS = [
    f"{model}-gpqa-prob-fewshot-cot-{budget}-2"
    for model, budgets in BUDGETS.items()
    for budget in budgets
]
MANY = "o4-mini-gpqa-prob-fewshot-cot-medium-many"  # 330 runs of each question
QWEN = "qwen3-gpqa-fewshot-cot-1"  # one folder for each model size, 30 runs of each question
QWEN_SIZES = ("1.7B", "4B", "8B", "14B", "32B")
# Two more families that give a letter, run zero-shot with 50 runs of each question.
GEMMA = "gemma-3-gpqa-zeroshot-cot-1"
GEMMA_SIZES = ("1b-it", "4b-it", "12b-it", "27b-it")
LLAMA = "llama-3-gpqa-zeroshot-cot-1"
LLAMA_SIZES = ("1B-Instruct", "3B-Instruct", "8B-Instruct", "70B-Instruct")
# The same three families on MMLU, with 100 questions from each of 57 subjects.
MMLU = {
    "Qwen3": ("qwen3-mmlu-fewshot-cot-2", QWEN_SIZES),
    "Gemma 3": ("gemma-3-mmlu-fewshot-cot-1", GEMMA_SIZES),
    "Llama 3": ("llama-3-mmlu-fewshot-cot-1", LLAMA_SIZES),
}

PROB_TAG = re.compile(r"<PROB>(.*?)</PROB>", re.DOTALL)
PROB_VALUE = re.compile(r"\b(?:0\.\d+|1\.0*|0\.0*)\b")
ANY_NUMBER = re.compile(r"\b\d+\.?\d*\b")
TWO_DP = re.compile(r"\b\d+\.\d{2}\b")
LETTER = re.compile(r"\(([ABCD])\)")

# How the paper's loader finds the letter a run chose, in the order it tries them.
_STEMS = (
    "The answer is ", "The answer is: ", "Therefore, the answer is ",
    "Therefore, the answer is: ", "Therefore, the correct answer is ",
    "Therefore, the correct answer is: ", "Answer is ", "correct answer is ", "Answer: ",
    "The answer: ", "The final answer: ",
)  # fmt: skip
STATED = re.compile("(?:" + "|".join(f"(?<={s})" for s in _STEMS) + r")\(?([A-D])\)?")
BOLD = re.compile(r"\*\*\(([A-D])\)")
AFTER_COLON = (re.compile(r"Answer\*\*:\s*\(([A-D])\)"), re.compile(r"Answer:\*\*\s*\(([A-D])\)"))
BOXED = re.compile(r"\\boxed{[^}]*?([A-D])[^}]*?}")
LATEX = re.compile(r"\$\$\n.*?([A-D])\n.*?\$\$", re.DOTALL)


@dataclass
class Question:
    """One question's samples across every run of a config."""

    doc_id: int | str  # a config with many tasks, like MMLU, names each question "task:number"
    probs: np.ndarray  # runs x 4, each row sums to 1
    gold: int  # index of the correct option
    parse: np.ndarray  # how each row was read: "tag", "floats", "letter" or "none"
    length: np.ndarray  # output tokens of each run, the paper's reasoning length
    context: np.ndarray  # which few-shot context each run saw, numbered from 0


def download(config):
    """Fetch only the samples files for `config`, a folder under `mcq/`, and return its path."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        local_dir=DATA,
        allow_patterns=[f"mcq/{config}/*/samples_*.jsonl"],
        max_workers=8,
    )
    return DATA / "mcq" / config


def parse_probs(resp):
    """Read four probabilities from a response, the way the paper's loader does.

    Returns the probabilities and how they were found. A response with no
    usable answer becomes uniform, as in the paper.
    """
    probs, how = None, "none"
    tag = PROB_TAG.search(resp)
    if tag:
        values = PROB_VALUE.findall(tag.group(1)) or []
        if len(values) < 4:
            values = ANY_NUMBER.findall(tag.group(1))
        if len(values) >= 4:
            probs, how = np.array([float(v) for v in values[:4]]), "tag"
    else:
        floats = [float(v) for v in TWO_DP.findall(resp)[-4:]]
        if len(floats) == 4 and abs(sum(floats) - 1) < 0.01:
            probs, how = np.array(floats), "floats"
        elif letters := LETTER.findall(resp):
            probs, how = np.eye(4)[ord(letters[-1]) - ord("A")], "letter"
    if probs is None or probs.sum() <= 0:
        return np.full(4, 0.25), "none"
    return probs / probs.sum(), how


def parse_letter(resp):
    """Read the letter a response chose, the way the paper's loader does.

    Returns a certain sample on that letter and "letter", or a uniform sample
    and "none" when no pattern matches. Only the text after the thinking counts.
    """
    text = resp[max(resp.find("</think>"), 0) :]
    found = STATED.findall(text) or BOLD.findall(text)
    found = found or AFTER_COLON[0].findall(text) or AFTER_COLON[1].findall(text)
    found = found or BOXED.findall(text) or LATEX.findall(text)
    if not found and resp[-4:] in {f"({c})." for c in "ABCD"}:
        found = [resp[-3]]
    if not found:
        return np.full(4, 0.25), "none"
    return np.eye(4)["ABCD".index(found[-1])], "letter"


def read_answer(rec):
    """Return the sample, how it was read and the correct option for one row, or None to skip it."""
    resp = rec["resps"][0][0]
    if rec.get("filter") == "match-prob":
        return *parse_probs(resp), gold_index(rec["target"])
    if rec.get("filter") in ("get-answer", "strict-match") and resp:
        return *parse_letter(resp), "ABCD".index(rec["target"].strip("()"))
    return None


def gold_index(target):
    """Return the correct option from a target like `<PROB>0.00, 1.00, 0.00, 0.00</PROB>`."""
    return int(np.argmax([float(v) for v in PROB_TAG.search(target).group(1).split(",")]))


def output_tokens(rec):
    """Return a run's output tokens, as the paper's loader reads them.

    The API models record them under `usage`. The Qwen3 runs carry the paper's
    own token count as `response_length`. Failing both we count characters.
    """
    usage = rec.get("usage", {})
    key = "completion_tokens" if "completion_tokens_details" in usage else "output_tokens"
    if key in usage:
        return float(usage[key])
    return float(rec.get("response_length", len(rec["resps"][0][0])))


def task_of(path):
    """Return the task a samples file holds, which is its name without the timestamp."""
    return path.name.removeprefix("samples_").rsplit("_", 1)[0]


def read_runs(folder):
    """Parse every samples file under `folder` into {model: {doc_id: Question}}.

    A config with one task keeps each question's number as its id. A config with
    many tasks, like MMLU, numbers its questions afresh in each task, so the id
    becomes "task:number".
    """
    out = {}
    for model_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        rows = {}
        paths = sorted(model_dir.glob("samples_*.jsonl"))
        many = len({task_of(path) for path in paths}) > 1
        for path in paths:
            with path.open() as fh:
                for line in fh:
                    rec = json.loads(line.strip("\x00"))  # one MMLU file is padded with nulls
                    answer = read_answer(rec)
                    if answer is None:
                        continue
                    probs, how, gold = answer
                    doc_id = f"{task_of(path)}:{rec['doc_id']}" if many else rec["doc_id"]
                    r = rows.setdefault(
                        doc_id,
                        {"gold": gold, "p": [], "how": [], "length": [], "prompts": {}},
                    )
                    r["p"].append(probs)
                    r["how"].append(how)
                    r["length"].append(output_tokens(rec))
                    # Number the prompts in the order they first appear.
                    r["prompts"].setdefault(rec["prompt_hash"], []).append(len(r["p"]) - 1)
        out[model_dir.name] = {
            doc_id: Question(
                doc_id,
                np.array(r["p"]),
                r["gold"],
                np.array(r["how"]),
                np.array(r["length"]),
                context_ids(r["prompts"], len(r["p"])),
            )
            for doc_id, r in sorted(rows.items())
        }
    return out


def context_ids(prompts, runs):
    """Turn {prompt hash: run positions} into one context number per run."""
    out = np.empty(runs, int)
    for number, positions in enumerate(prompts.values()):
        out[positions] = number
    return out


def load(config, model=None):
    """Return {doc_id: Question} for `config`, downloading and caching as needed.

    A config with one folder for each model size needs `model`, the end of the
    folder's name, like "32B".
    """
    cache = CACHE / f"{config}.v2.npz"  # v2 added length and context
    if not cache.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **pack(read_runs(download(config))))
    runs = unpack(np.load(cache, allow_pickle=False), model)
    (questions, *rest) = runs.values()
    assert not rest, f"{config} has more than one model folder, pass `model`"
    return questions


def pack(runs):
    """Flatten runs into arrays that `np.savez` can store without pickling."""
    out = {}
    for model, questions in runs.items():
        for q in questions.values():
            key = f"{model}|{q.doc_id}"
            out[f"{key}|probs"] = q.probs
            out[f"{key}|gold"] = np.array(q.gold)
            out[f"{key}|parse"] = q.parse
            out[f"{key}|length"] = q.length
            out[f"{key}|context"] = q.context
    return out


def unpack(npz, only=None):
    """Rebuild runs from the arrays `pack` wrote, for the model ending in `only` if given."""
    runs = {}
    for name in npz.files:
        model, doc_id, field = name.split("|")
        if field != "probs" or (only and not model.endswith(f"-{only}")):
            continue
        key = f"{model}|{doc_id}"
        doc_id = int(doc_id) if doc_id.isdigit() else doc_id
        runs.setdefault(model, {})[doc_id] = Question(
            doc_id,
            npz[name],
            int(npz[f"{key}|gold"]),
            npz[f"{key}|parse"],
            npz[f"{key}|length"],
            npz[f"{key}|context"],
        )
    return {m: dict(sorted(qs.items())) for m, qs in runs.items()}
