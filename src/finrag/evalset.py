"""The FinanceBench questions of one split, with their gold evidence pages.

The split in eval/split.json is fixed (M0). Dev is for every design decision; test is run
once at the very end, so its questions are only returned when explicitly asked for.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from finrag.documents import load_questions

SPLIT = Path("eval/split.json")


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    doc_name: str
    question_type: str                    # metrics-generated, domain-relevant, novel-generated
    question: str
    evidence: frozenset[tuple[str, int]]  # {(doc_name, 0-based page)}


def load_split(name: str) -> list[EvalQuestion]:
    ids = json.loads(SPLIT.read_text(encoding="utf-8"))[name]
    by_id = {q["financebench_id"]: q for q in load_questions()}
    return [
        EvalQuestion(
            i, by_id[i]["doc_name"], by_id[i]["question_type"], by_id[i]["question"],
            frozenset((e["doc_name"], e["evidence_page_num"]) for e in by_id[i]["evidence"]),
        )
        for i in ids
    ]
