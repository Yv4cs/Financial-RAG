"""Check an answer after Claude returns it: is every number in the final answer backed by the
documents? $0, no API call. This is the last guard against invented figures: the prompt
*asks* the model not to guess (answer.py); this code *checks* what it wrote.

Each number in the final answer gets one status:
  quoted       it is in the text of a passage the reply cites (cited_text)
  computed     it is the result of a calculation written in the reply ("a - b = c"), the
               calculation is re-done here and is right, and its inputs are in the documents
  in_context   it is in the retrieved chunks, but not in a cited passage
  unsupported  none of the above: possibly invented, the answer is flagged

Matching respects how the number was written: "12.4" (billion) stands for anything that
rounds to 12.4, so it matches 12,416 (million); "42%" matches 41.7%. Units differ between
statements and answers (millions vs billions, 0.417 vs 41.7%), so values are compared at
x1, x1000, x1/1000, x100 and x1/100. Signs are ignored: statements show negatives in
parentheses, answers say "a decline of".

Any status other than verified / no_numbers is flagged (flag_message), and so is a calculation
that does not add up.

Limits: a short number ("1.4", "11") can match some other figure in a long passage by
coincidence, so a changed small number can slip through; a calculation written in words
("twice the 2021 figure") is not checked; and a number taken from the right page but the
wrong line, or a wrong reading of the question, looks fine here. A flag means "a human
should look", not "wrong".
"""

import ast
import operator
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

SCALES = (1.0, 1e3, 1e-3, 1e6, 1e-6, 100.0, 0.01)
CONSTANTS = {1.0, 2.0, 3.0, 4.0, 12.0, 100.0, 365.0, 1000.0}  # 1 - x, averages, quarters, months, percent, days
NUM = re.compile(r"(?<![A-Za-z\d.])(?<!FY)(?<!Q)\(?-?\$?(\d[\d,]*(?:\.\d+)?|\.\d+)")


@dataclass(frozen=True)
class Num:
    value: float      # absolute value
    half_ulp: float   # half a unit of the last digit written: the rounding interval

    def matches(self, x: float) -> bool:
        """True if x, at some unit scale, rounds to this number as written."""
        tol = self.half_ulp * (1 + 1e-9) + 1e-12
        return any(abs(abs(x) * s - self.value) <= tol for s in SCALES)


def parse(raw: str) -> Num:
    digits = raw.replace(",", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return Num(abs(float(digits)), 0.5 * 10 ** -decimals)


def is_year(raw: str) -> bool:
    return "," not in raw and "." not in raw and 1990 <= int(raw) <= 2035


def numbers(text: str, skip_years: bool = False) -> list[tuple[str, Num]]:
    out = []
    for m in NUM.finditer(text):
        raw = m.group(1)
        if skip_years and is_year(raw):
            continue
        out.append((raw, parse(raw)))
    return out


# --- re-doing the calculations the model wrote ------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_ARITH = r"[\d\s$,.+\-−–×*/÷()%]*"
_TAIL = re.compile(_ARITH + "$")
_HEAD = re.compile(_ARITH)
_UNITS = re.compile(r"\s*(?:million|billion|thousand|mn|bn|[MBK])\b", re.IGNORECASE)
_NOISE = re.compile(r"\*\*|~|approximately|about|roughly", re.IGNORECASE)
ARITH_REL_TOL = 0.002  # the model rounds intermediate steps; 0.2% still catches real slips


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    raise ValueError("not arithmetic")


def _clean(text: str) -> str:
    text = text.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    text = text.replace("$", "").replace(",", "")
    if has_operator(text):
        # Inside a calculation a percent is a fraction: "1 - 24.7%" is 1 - 0.247.
        text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)
    text = text.replace("%", "").strip()
    start = re.search(r"[\d(.]", text)
    text = text[start.start():].rstrip("+-*/( ") if start else ""
    while text.count("(") > text.count(")") and text.startswith("("):
        text = text[1:]
    while text.count(")") > text.count("(") and text.endswith(")"):
        text = text[:-1]
    return text


def _value(expr: str) -> float | None:
    try:
        return _eval(ast.parse(expr, mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def has_operator(expr: str) -> bool:
    return bool(re.search(r"[\d)]\s*[-+*/]\s*[\d(.]", expr.replace("%", "")))


@dataclass(frozen=True)
class Equation:
    expression: str
    result: Num
    correct: bool        # the arithmetic is right (within rounding)
    inputs_found: bool   # every input is in the documents, a known constant, or an earlier result


def arithmetic_ok(written: Num, value: float) -> bool:
    tol = max(written.half_ulp, ARITH_REL_TOL * written.value) + 1e-12
    return any(abs(abs(value) * s - written.value) <= tol for s in SCALES)


def equations(reply: str, grounded: list[float]) -> list[Equation]:
    """Every "expression = result" in the reply, re-computed in order. A chain
    "(253 + 282) / 2 = 535 / 2 = 267.5" gives two equations. Results of correct, grounded
    equations count as inputs for later ones (multi-step calculations)."""
    found = []
    known = list(grounded)
    lines = re.sub(r"\n\s*(?=[=≈→])", " ", reply).splitlines()  # "= 7,616 ÷ 9,542" on its own line
    for line in lines:
        parts = re.split(r"[=≈→]", _UNITS.sub("", _NOISE.sub("", line)))
        for left, right in zip(parts, parts[1:]):
            expr = _clean(re.split(r"\.\s", _TAIL.search(left).group(0))[-1])   # ". " ends a sentence
            head = _clean(re.split(r"\.\s", _HEAD.match(right).group(0))[0])
            if not has_operator(expr) or not head:
                continue
            value = _value(expr)
            if value is None:
                continue
            if has_operator(head):           # "= 535 / 2 = ...": compare the two expressions
                rhs = _value(head)
                if rhs is None:
                    continue
                result = Num(abs(rhs), 0.0)
                correct = abs(abs(value) - abs(rhs)) <= ARITH_REL_TOL * abs(rhs) + 1e-9
            else:
                first = re.search(r"\d[\d]*(?:\.\d+)?", head)
                if not first:
                    continue
                result = parse(first.group(0))
                correct = arithmetic_ok(result, value)
            inputs = [n for _, n in numbers(expr)]
            inputs_found = all(n.value in CONSTANTS or any(n.matches(x) for x in known) for n in inputs)
            found.append(Equation(expr, result, correct, inputs_found))
            if correct and inputs_found:
                known.append(result.value)
    return found

# --- the check ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Verification:
    status: str                            # verified, partly, unverified, no_numbers
    numbers: tuple[tuple[str, str], ...]   # (number as written, its status)
    wrong_arithmetic: tuple[str, ...]      # calculations in the reply that do not add up


def verify_answer(final: str, reply: str, cited_texts: Iterable[str], context_texts: Iterable[str]) -> Verification:
    cited = [n.value for t in cited_texts for _, n in numbers(t)]
    context = [n.value for t in context_texts for _, n in numbers(t)]
    eqs = equations(reply, context)
    computed = [e.result for e in eqs if e.correct and e.inputs_found]
    statuses = []
    for raw, n in numbers(final, skip_years=True):
        if any(n.matches(x) for x in cited):
            s = "quoted"
        elif any(n.matches(c.value) or c.matches(n.value) for c in computed):
            s = "computed"
        elif any(n.matches(x) for x in context):
            s = "in_context"
        else:
            s = "unsupported"
        statuses.append((raw, s))
    kinds = {s for _, s in statuses}
    if not statuses:
        status = "no_numbers"
    elif "unsupported" in kinds:
        status = "unverified"
    elif "in_context" in kinds:
        status = "partly"
    else:
        status = "verified"
    return Verification(status, tuple(statuses), tuple(e.expression for e in eqs if not e.correct))


def cited_texts(response: dict) -> list[str]:
    return [c.get("cited_text", "") for b in response.get("content", []) for c in (b.get("citations") or [])]


def flag_message(v: Verification) -> str | None:
    """What the UI shows next to an answer, or None when there is nothing to warn about."""
    if v.status == "unverified":
        missing = ", ".join(raw for raw, s in v.numbers if s == "unsupported")
        return f"Check this answer: {missing} could not be found in the cited pages or recomputed from them."
    if v.status == "partly":
        loose = ", ".join(raw for raw, s in v.numbers if s == "in_context")
        return f"Check this answer: {loose} appears in the retrieved pages but not in the passages it cites."
    if v.wrong_arithmetic:
        return "Check this answer: a calculation in it does not add up."
    return None


def summarize(statuses: Sequence[tuple[str, str]]) -> str:
    return ", ".join(f"{raw}:{s}" for raw, s in statuses)
