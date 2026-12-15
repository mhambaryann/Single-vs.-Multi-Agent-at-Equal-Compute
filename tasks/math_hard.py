"""Task 1, harder version: MATH-500 competition problems with a LaTeX-aware verifier.

MATH-500 (HuggingFaceH4/MATH-500) is the standard 500-problem subset of the MATH
test set. Each problem has a difficulty level (1-5) and a short gold answer,
often in LaTeX (for example \\frac{3\\sqrt{3}}{4} or (0,9) \\cup (9,36)).

Grading: the model's final answer is taken from its last 'Answer:' line (or its
last \\boxed{...}), both answers are normalized (spacing, \\dfrac, \\left/\\right,
degrees, dollar signs, "x =" prefixes, ...), and they match if the normalized
strings are equal, if both are numbers with the same value (0.5 == \\frac{1}{2}),
or if both are the same set of values in any order, with \\pm expanded
(\\{1\\pm\\sqrt{5},-2\\} == \\{-2, 1+\\sqrt{5}, 1-\\sqrt{5}\\}).
Answers that are equal only after algebra (\\pi/2 vs \\frac{\\pi}{2}) are not
matched: such cases count as wrong.
"""

from __future__ import annotations

import random
import re
from fractions import Fraction

from tasks.common import answer_line, strip_think

DATASET = "HuggingFaceH4/MATH-500"
SPLIT = "test"
MIN_LEVEL = 3
POOL_SIZE = 300
# Number of MATH-500 problems with level >= k (levels: 43, 90, 105, 128, 134 problems).
PROBLEMS_AT_LEVEL_OR_ABOVE = {1: 500, 2: 457, 3: 367, 4: 262, 5: 134}


def pool_size(min_level: int = MIN_LEVEL) -> int:
    """Evaluation pool size: 300 problems, or all of them if fewer have this level."""
    return min(POOL_SIZE, PROBLEMS_AT_LEVEL_OR_ABOVE[min_level])

ANSWER_FORMAT = (
    "Finish with a final line of the form: Answer: <final answer>. "
    "Give the final answer in simplest form, using LaTeX if needed "
    "(for example \\frac{3}{4}, 2\\sqrt{5} or (1,2)), without units."
)

SYSTEM_PROMPT = (
    "You are solving a competition math problem. Reason step by step, showing your work. "
    + ANSWER_FORMAT
)


def load_items(n: int = POOL_SIZE, seed: int = 0, min_level: int = MIN_LEVEL) -> list[dict]:
    """Sample n MATH-500 problems of level >= min_level with a fixed seed."""
    from datasets import load_dataset  # imported here so tests don't need it

    ds = load_dataset(DATASET, split=SPLIT)
    pool = [row for row in ds if int(row["level"]) >= min_level]
    if n > len(pool):
        raise ValueError(f"Only {len(pool)} MATH-500 problems have level >= {min_level}; asked for {n}.")
    indices = random.Random(seed).sample(range(len(pool)), n)
    return [
        {
            "id": pool[i]["unique_id"],
            "question": pool[i]["problem"],
            "gold": pool[i]["answer"],
            "level": int(pool[i]["level"]),
            "subject": pool[i]["subject"],
        }
        for i in indices
    ]


def build_messages(item: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": item["question"]},
    ]


def agent_inputs(item: dict) -> tuple[str, str]:
    """(question, context) for the multi-agent designs, with the same answer format."""
    return item["question"] + "\n\n" + ANSWER_FORMAT, ""


# ---------------------------------------------------------------- extraction

def last_boxed(text: str) -> str | None:
    """Contents of the last \\boxed{...} or \\fbox{...}, with nested braces."""
    matches = list(re.finditer(r"\\(?:boxed|fbox)", text))
    if not matches:
        return None
    i = matches[-1].end()
    while i < len(text) and text[i] == " ":
        i += 1
    if i >= len(text):
        return None
    if text[i] != "{":                      # "\boxed 5"
        match = re.match(r"[^\s$]+", text[i:])
        return match.group() if match else None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None                             # unbalanced braces: reply was cut off


def _unwrap(ans: str) -> str:
    """Remove math delimiters and a trailing period around an answer."""
    ans = ans.strip().rstrip(".").strip()     # "$\\frac{3}{4}$." -> "$\\frac{3}{4}$"
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if ans.startswith(left) and ans.endswith(right) and len(ans) >= len(left) + len(right):
            ans = ans[len(left):len(ans) - len(right)].strip()
    return ans.rstrip(".").strip()


def extract_answer(text: str | None) -> str | None:
    """The final answer: the last 'Answer:' line (or the \\boxed{} inside it), else the last \\boxed{}."""
    if not text:
        return None
    line = answer_line(text)
    if line is not None:
        boxed = last_boxed(line)
        ans = _unwrap(boxed if boxed is not None else line)
        if ans:
            return ans
    boxed = last_boxed(strip_think(text))
    if boxed is not None and _unwrap(boxed):
        return _unwrap(boxed)
    return None


# ---------------------------------------------------------------- normalization

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_FRAC = re.compile(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}")
_SLASH = re.compile(r"(-?\d+)/(\d+)")
_NUMBER_WITH_UNIT = re.compile(r"(-?\d+(?:\.\d+)?)[a-zA-Z]+")


def normalize(ans: str) -> str:
    """Canonical string form of a LaTeX answer (see the module docstring)."""
    s = _unwrap(ans).replace("\n", "")
    s = s.replace("\\!", "").replace("\\displaystyle", "")
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", s)            # degrees
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\\(?:text|textbf|textrm|mathrm|mbox)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace(" ", "")
    if s.count("=") == 1:                                     # "x=5" -> "5"
        lhs, rhs = s.split("=")
        if 0 < len(lhs) <= 2 and rhs:
            s = rhs
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)       # \frac12
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)                # \sqrt3
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):     # 10,080
        s = s.replace(",", "")
    s = re.sub(r"(?<![\d}])\.(\d)", r"0.\1", s)                # .5 -> 0.5
    return s.rstrip(".")


def to_number(s: str) -> Fraction | None:
    """Exact value of a normalized answer that is a plain number or a simple fraction."""
    if _NUMBER.fullmatch(s):
        return Fraction(s)
    match = _FRAC.fullmatch(s)
    if match:
        sign, num, den = match.groups()
        if int(den) == 0:
            return None
        value = Fraction(int(num), int(den))
        return -value if sign else value
    match = _SLASH.fullmatch(s)
    if match and int(match.group(2)) != 0:
        return Fraction(int(match.group(1)), int(match.group(2)))
    return None


def split_top_level(s: str) -> list[str]:
    """Split at commas that are not inside (), [] or {}."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def expand_pm(element: str) -> list[str]:
    """'1\\pm\\sqrt{5}' -> ['1+\\sqrt{5}', '1-\\sqrt{5}'] (every \\pm and \\mp, recursively)."""
    for symbol, signs in (("\\pm", ("+", "-")), ("\\mp", ("-", "+"))):
        if symbol in element:
            head, tail = element.split(symbol, 1)
            return [expanded for sign in signs for expanded in expand_pm(head + sign + tail)]
    return [element]


def _canonical_element(element: str) -> str:
    element = element.lstrip("+") or element
    number = to_number(element)
    return str(number) if number is not None else element


def canonical(s: str) -> str:
    """Order-free form of a normalized answer, so equal sets compare equal.

    A set ('\\{a,b\\}'), a bare list of solutions ('a,b') or an answer with
    \\pm ('1\\pm\\sqrt{5}') becomes its sorted elements, with each \\pm expanded
    into its two values. Ordered answers (tuples '(a,b)', intervals '[a,b]',
    vectors) and single answers are left as they are, apart from numbers,
    which become their exact value ('0.5' -> '1/2').
    """
    inner = s
    is_set = s.startswith("\\{") and s.endswith("\\}")
    if is_set:
        inner = s[2:-2]
    parts = split_top_level(inner)
    if not is_set and len(parts) == 1 and "\\pm" not in s and "\\mp" not in s:
        return _canonical_element(s)
    elements = sorted(_canonical_element(value) for part in parts for value in expand_pm(part) if value)
    return "{" + ",".join(elements) + "}"


def is_equiv(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p, g = normalize(pred), normalize(gold)
    if p == g:
        return True
    p_num, g_num = to_number(p), to_number(g)
    if p_num is not None and g_num is not None:
        return p_num == g_num
    if g_num is not None:                                     # "5cm" vs "5"
        match = _NUMBER_WITH_UNIT.fullmatch(p)
        if match:
            return Fraction(match.group(1)) == g_num
    return canonical(p) == canonical(g)                       # same set, other order or \pm


# ---------------------------------------------------------------- task interface

def answer_key(text: str | None) -> str | None:
    """Canonical form of the final answer, for majority voting. None if there is no answer."""
    ans = extract_answer(text)
    if ans is None:
        return None
    s = normalize(ans)
    if not s:
        return None
    return canonical(s)


def verify(item: dict, text: str | None) -> bool:
    return is_equiv(extract_answer(text), item["gold"])


def score(item: dict, text: str | None) -> dict:
    predicted = extract_answer(text)
    return {"predicted": predicted, "correct": is_equiv(predicted, item["gold"])}
