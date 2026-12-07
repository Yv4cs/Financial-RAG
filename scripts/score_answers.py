"""Score a saved answer run: correct / incorrect / refused, citations, cost. Re-scoring is free.

    uv run python scripts/score_answers.py dev_haiku-5-5_auto_k10_medium          # no API: refusals + numbers
    uv run python scripts/score_answers.py dev_haiku-5-5_auto_k10_medium --yes    # + LLM judge (paid, ~$0.01)

Numeric gold answers are scored by rule (within 1%), text answers by an LLM judge whose
verdicts are cached next to the run (data/answers/<run>/judge_<model>/), so a judge call is
paid once. In the wrong-report setting the only correct reply is NOT FOUND; no judge needed.
Every answer also goes through the $0 number check (finrag/verify.py): are the numbers in
the final answer in the cited passages, or recomputed from them? Needs Postgres for the
chunk text. Writes eval/results/m4_<run>.json (labels, final answers, cited pages,
verification; no document text and no reference answers).
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from finrag.answer import PRICES, Source, cited_pages, cost_usd, final_answer, is_not_found, reply_text
from finrag.db import connect
from finrag.documents import load_questions
from finrag.env import load_env_file
from finrag.scoring import first_number, judge_request, judge_verdict, numbers_match, parse_gold_number
from finrag.verify import cited_texts, flag_message, verify_answer

ANSWERS = Path("data/answers")
RESULTS = Path("eval/results")
TYPES = ("metrics-generated", "domain-relevant", "novel-generated")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--judge-model", default="claude-haiku-5-5", choices=PRICES)
    ap.add_argument("--yes", action="store_true", help="call the LLM judge for text answers (costs money)")
    ap.add_argument("--show", action="store_true", help="print every question's final answer and label")
    args = ap.parse_args()

    run_dir = ANSWERS / args.run
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(run_dir.glob("*.json"))]
    if not records:
        raise SystemExit(f"no answers in {run_dir}")
    gold = {q["financebench_id"]: q for q in load_questions()}
    judge_dir = run_dir / f"judge_{args.judge_model.removeprefix('claude-')}"
    client = None
    judge_cost = 0.0
    pending = 0

    conn = connect()
    ids = sorted({s["chunk_id"] for r in records for s in r["sources"]})
    chunk_text = dict(conn.execute("SELECT id, text FROM chunks WHERE id = ANY(%s)", (ids,)).fetchall())

    rows = []
    for r in records:
        q = gold[r["id"]]
        resp = r["response"]
        reply = reply_text(resp)
        final = final_answer(reply)
        sources = [Source(s["chunk_id"], s["doc_name"], s["page"], s["header"], "") for s in r["sources"]]
        evidence = {(e["doc_name"], e["evidence_page_num"]) for e in q["evidence"]}
        cited = cited_pages(resp, sources)
        row = {"id": r["id"], "type": q["question_type"], "final": final, "gold": q["answer"],
               "stop_reason": resp["stop_reason"], "cited": cited,
               "cites_gold_page": bool(set(cited) & evidence),
               "context_has_gold_page": bool({(s.doc_name, s.page) for s in sources} & evidence),
               "cost_usd": r["cost_usd"], "usage": resp["usage"]}
        v = verify_answer(final or "", reply, cited_texts(resp), [chunk_text[s.chunk_id] for s in sources])
        row["verify"], row["verify_numbers"], row["flag"] = v.status, v.numbers, flag_message(v)
        if resp["stop_reason"] != "end_turn":
            row["label"], row["how"] = "incorrect", f"stop_reason {resp['stop_reason']}"
        elif r["setting"] == "wrong-report":
            row["label"], row["how"] = ("refused" if is_not_found(final) else "guessed"), "wrong-report"
        elif is_not_found(final):
            row["label"], row["how"] = "refused", "NOT FOUND"
        elif (g := parse_gold_number(q["answer"])) is not None:
            p = first_number(final or "")
            row["label"], row["how"] = ("correct" if p and numbers_match(p, g) else "incorrect"), "number"
        else:
            cache = judge_dir / f"{r['id']}.json"
            if cache.exists():
                j = json.loads(cache.read_text(encoding="utf-8"))
            elif args.yes:
                if client is None:
                    import anthropic
                    load_env_file()
                    client = anthropic.Anthropic()
                jresp = client.messages.create(**judge_request(
                    args.judge_model, q["question"], q["answer"], q.get("justification") or "", reply)).to_dict()
                j = {"verdict": judge_verdict(jresp), "cost_usd": cost_usd(args.judge_model, jresp["usage"])}
                judge_cost += j["cost_usd"]
                judge_dir.mkdir(exist_ok=True)
                cache.write_text(json.dumps(j, indent=1), encoding="utf-8")
            else:
                j = None
                pending += 1
            row["label"] = j["verdict"]["verdict"] if j else "unjudged"
            row["how"] = "judge"
            row["judge_reason"] = j["verdict"]["reason"] if j else None
        rows.append(row)

    setting = records[0]["setting"]
    print(f"{args.run}: {len(rows)} questions, setting {setting}, model {records[0]['model']}")
    if pending:
        print(f"{pending} text answers not judged yet: add --yes (judge {args.judge_model}, about $0.0003 each)")
    labels = ("refused", "guessed") if setting == "wrong-report" else ("correct", "incorrect", "refused", "unjudged")
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[row["type"]].append(row)
    print(f"\n{'questions':18} {'n':>3} " + " ".join(f"{lab:>10}" for lab in labels))
    for t in ("all", *TYPES):
        c = Counter(row["label"] for row in groups[t])
        n = len(groups[t])
        print(f"{t:18} {n:>3} " + " ".join(f"{c[lab]:>4} {c[lab] / n:>4.0%}" for lab in labels))

    answered = [row for row in rows if row["label"] in ("correct", "incorrect")]
    if setting != "wrong-report" and answered:
        print(f"\nAnswers with at least one citation: {sum(bool(row['cited']) for row in answered)}/{len(answered)};"
              f" citing a gold evidence page: {sum(row['cites_gold_page'] for row in answered)}/{len(answered)}")
        print("Correct, by whether the gold page was in the context:")
        for has in (True, False):
            sub = [row for row in rows if row["context_has_gold_page"] == has]
            c = Counter(row["label"] for row in sub)
            print(f"  gold page {'in' if has else 'not in'} context: {len(sub):>2} questions, correct {c['correct']},"
                  f" incorrect {c['incorrect']}, refused {c['refused']}")
    if setting != "wrong-report" and answered:
        print("Number check (flagged = a number not found in the cited passages, or bad arithmetic):")
        for lab in ("correct", "incorrect"):
            sub = [row for row in rows if row["label"] == lab]
            c = Counter(row["verify"] for row in sub)
            print(f"  {lab:9} {len(sub):>2}: flagged {sum(bool(row['flag']) for row in sub)},"
                  f" verified {c['verified']}, no numbers {c['no_numbers']}")
    usage = Counter()
    for row in rows:
        usage.update({k: v or 0 for k, v in row["usage"].items() if isinstance(v, int)})
    run_cost = sum(row["cost_usd"] for row in rows)
    print(f"\nTokens: input {usage['input_tokens']:,}, cache write {usage['cache_creation_input_tokens']:,},"
          f" cache read {usage['cache_read_input_tokens']:,}, output {usage['output_tokens']:,}")
    print(f"Cost: answers ${run_cost:.4f} (${run_cost / len(rows):.5f} per question)"
          + (f", judge this time ${judge_cost:.4f}" if judge_cost else ""))

    if args.show:
        for row in rows:
            print(f"\n{row['id']} [{row['label']} by {row['how']}] {row['type']}\n  model: {row['final']}\n  gold:  {row['gold'][:200]}"
                  + (f"\n  judge: {row['judge_reason']}" if row.get("judge_reason") else "")
                  + (f"\n  FLAG:  {row['flag']}" if row["flag"] else ""))

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"m4_{args.run}.json"
    out.write_text(json.dumps({"run": args.run, "setting": setting, "model": records[0]["model"],
                               "judge_model": args.judge_model,
                               # The FinanceBench reference answer is not saved: the dataset is CC BY-NC and
                               # stays in data/. --show joins it back from there.
                               "rows": [{k: v for k, v in row.items() if k != "gold"} for row in rows]}, indent=1), encoding="utf-8")
    print(f"\nLabels saved to {out}")


if __name__ == "__main__":
    main()
