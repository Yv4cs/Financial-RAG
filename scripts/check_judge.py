"""Is the LLM judge right? Compare its verdicts with hand labels. $0 (reads saved results).

    uv run python scripts/check_judge.py

Hand labels live in eval/judge_labels.json, one entry per (run, question):
  {"run": "...", "id": "financebench_id_...", "label": "correct" | "incorrect",
   "by": "owner" | "claude-provisional", "note": "why"}
"claude-provisional" labels were written by Claude while building M4 and still need the
owner's review: a judge checked only against another model is not checked by a human.
Only judged rows count (numbers are scored by rule, NOT FOUND needs no judge).
"""

import json
from collections import Counter
from pathlib import Path

LABELS = Path("eval/judge_labels.json")


def main() -> None:
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["labels"]
    results: dict[str, dict] = {}
    agree, confusion, disagreements = 0, Counter(), []
    for lab in labels:
        if lab["run"] not in results:
            results[lab["run"]] = {r["id"]: r for r in json.loads(
                Path(f"eval/results/m4_{lab['run']}.json").read_text(encoding="utf-8"))["rows"]}
        row = results[lab["run"]][lab["id"]]
        if row["how"] != "judge":
            continue
        confusion[(lab["label"], row["label"])] += 1
        if lab["label"] == row["label"]:
            agree += 1
        else:
            disagreements.append((lab, row))
    n = sum(confusion.values())
    by = Counter(lab["by"] for lab in labels)
    print(f"{n} judged answers with a hand label ({', '.join(f'{v} by {k}' for k, v in by.items())})")
    print(f"Judge agrees with the label on {agree}/{n} ({agree / n:.0%})\n")
    print(f"{'label \\ judge':16} {'correct':>8} {'incorrect':>10}")
    for lab in ("correct", "incorrect"):
        print(f"{lab:16} {confusion[(lab, 'correct')]:>8} {confusion[(lab, 'incorrect')]:>10}")
    for lab, row in disagreements:
        print(f"\n{lab['id']}: label {lab['label']} ({lab['by']}: {lab['note']}), judge {row['label']}: {row['judge_reason']}")


if __name__ == "__main__":
    main()
