"""Task 2: multi-hop question answering (HotpotQA, distractor setting).

Each question comes with 10 Wikipedia paragraphs: 2 contain the facts needed to
answer it, 8 are distractors. The model must combine facts from both relevant
paragraphs. Grading uses the official HotpotQA answer metrics: exact match (EM)
and token F1 after normalization (lower case, no punctuation, no articles).
'correct' is EM; F1 is reported alongside it.

The test split has no answers, so items are sampled from the validation split.
"""

from __future__ import annotations

import random
import re
import string
from collections import Counter

from tasks.common import answer_line

DATASET = "hotpotqa/hotpot_qa"
CONFIG = "distractor"
SPLIT = "validation"
POOL_SIZE = 150

ANSWER_FORMAT = (
    "Finish with a final line of the form: Answer: <short answer>. "
    "The short answer is a name, date, number or short phrase taken from the "
    "documents where possible, or yes/no for yes/no questions."
)

SYSTEM_PROMPT = (
    "You answer questions that need facts from more than one document. "
    "Read the documents, reason step by step about how the facts connect, "
    "and keep the reasoning short. " + ANSWER_FORMAT
)


def format_context(context: dict) -> str:
    """The 10 paragraphs as numbered '[i] Title' blocks."""
    blocks = []
    for i, (title, sentences) in enumerate(zip(context["title"], context["sentences"]), 1):
        blocks.append(f"[{i}] {title}\n{''.join(sentences).strip()}")
    return "\n\n".join(blocks)


def load_items(n: int = POOL_SIZE, seed: int = 0) -> list[dict]:
    """Sample n validation questions with a fixed seed. Same (n, seed) -> same items."""
    from datasets import load_dataset  # imported here so tests don't need it

    ds = load_dataset(DATASET, CONFIG, split=SPLIT)
    indices = random.Random(seed).sample(range(len(ds)), n)
    items = []
    for i in indices:
        row = ds[i]
        items.append({
            "id": f"hotpotqa-{row['id']}",
            "question": row["question"],
            "gold": row["answer"],
            "context": format_context(row["context"]),
            "type": row["type"],                       # bridge or comparison
            "supporting_titles": sorted(set(row["supporting_facts"]["title"])),
        })
    return items


def build_messages(item: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Documents:\n{item['context']}\n\nQuestion: {item['question']}"},
    ]


def agent_inputs(item: dict) -> tuple[str, str]:
    """(question, context) for the multi-agent designs, with the same answer format."""
    return item["question"] + "\n\n" + ANSWER_FORMAT, item["context"]


# ---------------------------------------------------------------- grading (official HotpotQA metrics)

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(gold)


def f1(prediction: str, gold: str) -> float:
    pred, ref = normalize_answer(prediction), normalize_answer(gold)
    special = ("yes", "no", "noanswer")
    if (pred in special or ref in special) and pred != ref:
        return 0.0
    pred_tokens, ref_tokens = pred.split(), ref.split()
    common = Counter(pred_tokens) & Counter(ref_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def extract_answer(text: str | None) -> str | None:
    """The text of the last 'Answer:' line, without quotes or a trailing period."""
    line = answer_line(text)
    if line is None:
        return None
    line = line.strip().rstrip(".").strip().strip("\"'`").rstrip(".").strip()   # '"X".' -> 'X'
    return line or None


def answer_key(text: str | None) -> str | None:
    """Normalized final answer, for majority voting. None if there is no answer."""
    ans = extract_answer(text)
    if ans is None:
        return None
    return normalize_answer(ans) or None


def verify(item: dict, text: str | None) -> bool:
    ans = extract_answer(text)
    return ans is not None and exact_match(ans, item["gold"])


def score(item: dict, text: str | None) -> dict:
    ans = extract_answer(text)
    if ans is None:
        return {"predicted": None, "correct": False, "f1": 0.0}
    return {"predicted": ans, "correct": exact_match(ans, item["gold"]), "f1": f1(ans, item["gold"])}
