"""Split the 150 FinanceBench questions into dev (50) and test (100), once.

    uv run python scripts/make_split.py            # refuses to overwrite eval/split.json

Stratified by question type (metrics-generated, domain-relevant, novel-generated), so each
split has the same mix. Seed fixed. The result is committed (ids only, no FinanceBench text),
and never regenerated: a split that changes after you have seen results is no longer a test set.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 20261204
DEV_PER_TYPE = {"metrics-generated": 17, "domain-relevant": 17, "novel-generated": 16}  # 50 total
SRC = Path("data/raw/financebench/financebench_open_source.jsonl")
OUT = Path("eval/split.json")


def main() -> None:
    if OUT.exists() and "--force" not in sys.argv:
        sys.exit(f"{OUT} already exists. The split is fixed; do not regenerate it.")
    questions = [json.loads(line) for line in SRC.read_text(encoding="utf-8").splitlines() if line]
    by_type = defaultdict(list)
    for q in questions:
        by_type[q["question_type"]].append(q["financebench_id"])
    rng = random.Random(SEED)
    dev, test = [], []
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        rng.shuffle(ids)
        dev += ids[:DEV_PER_TYPE[qtype]]
        test += ids[DEV_PER_TYPE[qtype]:]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"seed": SEED, "source": "FinanceBench open sample (150)",
                               "dev": sorted(dev), "test": sorted(test)}, indent=1) + "\n")
    docs = {q["financebench_id"]: q["doc_name"] for q in questions}
    print(f"dev {len(dev)} questions over {len({docs[i] for i in dev})} documents; "
          f"test {len(test)} over {len({docs[i] for i in test})}")


if __name__ == "__main__":
    main()
