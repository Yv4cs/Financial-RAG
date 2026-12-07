"""Does the number check (finrag/verify.py) catch invented numbers? $0, no API call.

    uv run python scripts/check_verifier.py dev_haiku-5-5_auto_k10_medium

No model in our runs invented a number, so the check has nothing real to catch. This plants
errors instead: in every *correct* answer, the first number of the final answer (and of the
reply, where the same text appears) is changed by +7% and by -3%, as an invented or misread
figure would be. Then:
  caught      the changed answer is flagged
  false alarm a correct, unchanged answer is flagged
Needs Postgres (chunk text) and a scored run (eval/results/m4_<run>.json).
"""

import argparse
import json
from pathlib import Path

from finrag.answer import final_answer, reply_text
from finrag.db import connect
from finrag.verify import NUM, cited_texts, flag_message, is_year, verify_answer

FACTORS = (1.07, 0.97)


def change_first_number(final: str, factor: float) -> tuple[str, str, str] | None:
    """Multiply the first non-year number by factor, keeping its format ("1,832" -> "1,960")."""
    for m in NUM.finditer(final):
        raw = m.group(1)
        if is_year(raw):
            continue
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        value = float(raw.replace(",", "")) * factor
        new = f"{value:,.{decimals}f}" if "," in raw else f"{value:.{decimals}f}"
        if new != raw:
            return final[:m.start(1)] + new + final[m.end(1):], raw, new
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    args = ap.parse_args()
    labels = {r["id"]: r["label"] for r in
              json.loads(Path(f"eval/results/m4_{args.run}.json").read_text(encoding="utf-8"))["rows"]}
    conn = connect()
    planted = caught = correct = false_alarms = 0
    missed = []
    for path in sorted(Path(f"data/answers/{args.run}").glob("financebench_id_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if labels[record["id"]] != "correct":
            continue
        ids = [s["chunk_id"] for s in record["sources"]]
        texts = [t for (t,) in conn.execute("SELECT text FROM chunks WHERE id = ANY(%s)", (ids,))]
        cites = cited_texts(record["response"])
        reply = reply_text(record["response"])
        final = final_answer(reply) or ""
        correct += 1
        false_alarms += bool(flag_message(verify_answer(final, reply, cites, texts)))
        for factor in FACTORS:
            changed = change_first_number(final, factor)
            if changed is None:
                continue
            fake, old, new = changed
            planted += 1
            v = verify_answer(fake, reply.replace(final, fake), cites, texts)
            if flag_message(v):
                caught += 1
            else:
                missed.append(f"{record['id']}: {old} -> {new} passed as {dict(v.numbers).get(new)}")
    print(f"{args.run}: false alarms on correct answers {false_alarms}/{correct}")
    print(f"Planted wrong numbers caught: {caught}/{planted} ({caught / max(planted, 1):.0%})")
    for line in missed:
        print("  missed", line)


if __name__ == "__main__":
    main()
