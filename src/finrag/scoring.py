"""Score answers into FinanceBench's three outcomes: correct, incorrect, or refused (NOT FOUND).

- refused: the final answer is NOT FOUND. Free, no judgement needed.
- numeric gold answers ("$1577.00", "24.26", "101.5%"): the first number of the final answer
  is compared with the gold number, within 1% (relative), or within the gold's own rounding
  when that is coarser ("0.01" stands for anything from 0.005 to 0.015). Free, no LLM.
- every other gold answer (explanations, yes/no with reasons, lists): an LLM judge compares
  the reply with the gold answer. The judge is a model too, so its labels are checked
  against hand labels (scripts/check_judge.py) before its numbers are trusted.
"""

import json
import re
from dataclasses import dataclass

NUMERIC_GOLD = re.compile(r"\s*\$?\s*-?[\d,]*\.?\d+\s*%?\s*")
NUMBER = re.compile(r"(\(?)-?\$?\s*(\d[\d,]*\.?\d*|\.\d+)\s*\)?\s*(%?)")
REL_TOL = 0.01


@dataclass(frozen=True)
class Number:
    value: float
    percent: bool
    decimals: int | None = None   # digits after the point as written (gold answers only)


def parse_gold_number(answer: str) -> Number | None:
    """The gold answer as a number, only when it is nothing but a number."""
    if not NUMERIC_GOLD.fullmatch(answer):
        return None
    digits = re.sub(r"[^\d.\-]", "", answer)
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return Number(float(digits), answer.strip().endswith("%"), decimals)


def first_number(text: str) -> Number | None:
    """First number in a final answer: "$1,577 million" -> 1577; "(4.2%)" -> -4.2, percent."""
    m = NUMBER.search(text)
    if not m:
        return None
    value = float(m.group(2).replace(",", ""))
    negative = m.group(1) == "(" or text[max(0, m.start()):m.start(2)].strip().startswith("-")
    return Number(-value if negative else value, m.group(3) == "%")


def close(a: float, b: float, decimals: int | None = None) -> bool:
    rounding = 0.5 * 10 ** -decimals if decimals is not None else 0.0
    return abs(a - b) <= max(REL_TOL * abs(b), rounding * (1 + 1e-9), 1e-9)


def numbers_match(pred: Number, gold: Number) -> bool:
    """Within 1%, or within the gold's rounding ("0.01" vs 1.42% = 0.0142). A ratio written as a
    fraction (1.015) matches a gold percent (101.5%) and back."""
    candidates = [pred.value]
    if gold.percent and not pred.percent:
        candidates.append(pred.value * 100)
    if pred.percent and not gold.percent:
        candidates.append(pred.value / 100)
    return any(close(c, gold.value, gold.decimals) for c in candidates)


JUDGE_SYSTEM = """You grade answers to questions about companies' financial reports against a reference answer written by a financial analyst.

Grade the candidate as "correct" if it reaches the same conclusion as the reference and every figure it states that the reference also states agrees with it (small rounding differences are fine). Extra detail is fine as long as it does not contradict the reference. A different conclusion, a wrong or missing key figure, or a different item where the reference names a specific one, is "incorrect". For lists, the candidate must cover the main items of the reference.

Judge only against the reference answer; do not use your own knowledge of the company."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "One or two sentences: what agrees or differs."},
        "verdict": {"type": "string", "enum": ["correct", "incorrect"]},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}


def judge_request(model: str, question: str, gold: str, justification: str, reply: str) -> dict:
    prompt = (f"<question>\n{question}\n</question>\n\n<reference_answer>\n{gold}\n</reference_answer>\n\n"
              f"<reference_justification>\n{justification}\n</reference_justification>\n\n"
              f"<candidate_answer>\n{reply}\n</candidate_answer>")
    return {
        "model": model,
        "max_tokens": 4000,
        "system": JUDGE_SYSTEM,
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    }


def judge_verdict(response: dict) -> dict:
    text = "".join(b.get("text", "") for b in response["content"] if b.get("type") == "text")
    return json.loads(text)
