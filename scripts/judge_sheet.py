"""Write a blind labelling sheet for checking the LLM judge: question, reference answer and
the model's answer, but NOT the judge's verdict, so the human label is independent. $0.

    uv run python scripts/judge_sheet.py dev_haiku-5-5_auto_k10_medium

The sheet goes to data/answers/<run>/judge_labeling_sheet.md (FinanceBench text: data/,
never committed). Put the labels in eval/judge_labels.json with "by": "owner", then run
scripts/check_judge.py.
"""

import argparse
import json
from pathlib import Path

from finrag.answer import reply_text
from finrag.documents import load_questions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    args = ap.parse_args()
    gold = {q["financebench_id"]: q for q in load_questions()}
    rows = json.loads(Path(f"eval/results/m4_{args.run}.json").read_text(encoding="utf-8"))["rows"]
    out = ["# Judge check: label each answer without looking at the judge", "",
           "Is the model's answer correct against the reference answer? Same rule as the judge: same conclusion, "
           "key figures agree (rounding is fine), lists cover the reference's main items.", ""]
    for row in rows:
        if row["how"] != "judge":
            continue
        q = gold[row["id"]]
        record = json.loads(Path(f"data/answers/{args.run}/{row['id']}.json").read_text(encoding="utf-8"))
        out += [f"## {row['id']}", "", f"**Question:** {q['question']}", "",
                f"**Reference answer:** {q['answer']}", "", f"**Model final answer:** {row['final']}", "",
                "<details><summary>Model's full reply</summary>", "", reply_text(record["response"]), "",
                "</details>", "", "**Your label (correct / incorrect):**", ""]
    path = Path(f"data/answers/{args.run}/judge_labeling_sheet.md")
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"{sum(r['how'] == 'judge' for r in rows)} answers to label: {path}")


if __name__ == "__main__":
    main()
