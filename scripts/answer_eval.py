"""Answer the eval questions with Claude over the M3 retrieval pipeline. PAID: costs API credit.

    uv run python scripts/answer_eval.py                          # dry run: cost estimate only, no API call
    uv run python scripts/answer_eval.py --yes                    # Haiku 5.5, dev, filter from the question
    uv run python scripts/answer_eval.py --setting oracle --yes   # gold evidence pages only
    uv run python scripts/answer_eval.py --setting wrong-report --yes

Settings (where the search results come from):
  auto          the M3 pipeline over the reports the question names (the product's setting)
  single        the M3 pipeline over the question's own report (the user picked it)
  oracle        exactly the chunks on the gold evidence pages: is the model right when
                retrieval is perfect? Separates retrieval errors from answering errors.
  wrong-report  the M3 pipeline over another company's report: the answer is not there, so
                the only correct reply is NOT FOUND. Measures guessing.

Without --yes nothing is sent: the script builds every request, prints the estimated cost
and stops. Each raw response is saved to data/answers/<run>/<question id>.json as soon as
it arrives (FinanceBench text, so under data/, never committed); a re-run skips questions
already answered, so a crash never pays twice. Score with scripts/score_answers.py.
"""

import argparse
import json
import time
from pathlib import Path

from finrag.answer import PRICES, PROMPTS, Source, build_request, cost_usd, estimate_usd
from finrag.db import connect
from finrag.documents import load_documents
from finrag.env import load_env_file
from finrag.evalset import load_split
from finrag.pipeline import PIPELINES, Retriever
from finrag.query_filter import report_filter

ANSWERS = Path("data/answers")
SETTINGS = ("auto", "single", "oracle", "wrong-report")



def other_company_report(doc_name: str, documents) -> str:
    """A report of the next company in alphabetical order (deterministic), same form if possible."""
    by_name = {d.doc_name: d for d in documents}
    companies = sorted({d.company for d in documents})
    me = by_name[doc_name]
    other = companies[(companies.index(me.company) + 1) % len(companies)]
    candidates = sorted((d for d in documents if d.company == other),
                        key=lambda d: (d.doc_type != me.doc_type, abs(d.fiscal_year - me.fiscal_year), d.doc_name))
    return candidates[0].doc_name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="claude-haiku-5-5", choices=PRICES)
    ap.add_argument("--setting", default="auto", choices=SETTINGS)
    ap.add_argument("--pipeline", default="vec-meta-qwen3", choices=PIPELINES)
    ap.add_argument("--k", type=int, default=10, help="chunks given to the model")
    ap.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    ap.add_argument("--prompt", default="v2", choices=PROMPTS,
                    help="system prompt version (finrag/answer.py); v2 chosen on dev, see EXPERIMENTS.md")
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--run", help="run name (default: model_setting_k_effort)")
    ap.add_argument("--yes", action="store_true", help="really call the API (costs money)")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("the test split runs once, at the end: add --final if this is that run")

    run = args.run or f"{args.split}_{args.model.removeprefix('claude-')}_{args.setting}_k{args.k}_{args.effort}"
    if args.prompt != "v1":
        run += f"_{args.prompt}"
    out_dir = ANSWERS / run
    questions = load_split(args.split)[:args.limit]
    documents = load_documents()
    todo = [q for q in questions if not (out_dir / f"{q.id}.json").exists()]
    print(f"run {run}: {len(questions)} questions, {len(questions) - len(todo)} already answered")

    pipeline = PIPELINES[args.pipeline]
    requests = []
    with connect() as conn:
        retriever = Retriever(conn)
        for q in todo:
            if args.setting == "oracle":
                rows = conn.execute(
                    "SELECT id, doc_name, page, header, text FROM chunks WHERE strategy = %s"
                    " AND (doc_name, page) IN (SELECT * FROM unnest(%s::text[], %s::int[])) ORDER BY doc_name, page, seq",
                    (pipeline.strategy, [d for d, _ in q.evidence], [p for _, p in q.evidence])).fetchall()
            else:
                docs = {"auto": report_filter(q.question, documents).docs,
                        "single": [q.doc_name],
                        "wrong-report": [other_company_report(q.doc_name, documents)]}[args.setting]
                hits = retriever.search(pipeline, q.question, docs, args.k)
                by_id = {r[0]: r for r in conn.execute(
                    "SELECT id, doc_name, page, header, text FROM chunks WHERE id = ANY(%s)", ([h.chunk_id for h in hits],))}
                rows = [by_id[h.chunk_id] for h in hits]
            sources = [Source(*r) for r in rows]
            req = build_request(args.model, q.question, sources, args.effort, args.prompt)
            chars = len(req["system"][0]["text"]) + len(q.question) + sum(len(s.header) + len(s.text) + 40 for s in sources)
            requests.append((q, sources, req, chars))

    estimate = sum(estimate_usd(args.model, chars) for *_, chars in requests)
    print(f"{len(requests)} requests to {args.model}: ~{sum(c for *_, c in requests) / len(requests or [1]) / 2.0:,.0f}"
          f" input tokens each, estimated cost ${estimate:.3f} (+/-30%)")
    if not args.yes:
        print("Dry run: nothing sent. Add --yes to run it.")
        return

    import anthropic
    load_env_file()
    client = anthropic.Anthropic()
    out_dir.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    started = time.perf_counter()
    for i, (q, sources, req, _) in enumerate(requests, 1):
        try:
            response = client.messages.create(**req)
        except anthropic.RateLimitError:
            print("Rate limited after retries: stopping; re-run to continue where it stopped.")
            break
        except anthropic.APIStatusError as e:
            print(f"{q.id}: API error {e.status_code}: {e.message}; stopping (request id {e.request_id})")
            break
        resp = response.to_dict()
        cost = cost_usd(args.model, resp["usage"])
        spent += cost
        record = {"id": q.id, "run": run, "model": args.model, "setting": args.setting, "k": args.k,
                  "effort": args.effort, "prompt": args.prompt, "pipeline": args.pipeline, "question": q.question,
                  "sources": [{"chunk_id": s.chunk_id, "doc_name": s.doc_name, "page": s.page, "header": s.header}
                              for s in sources],
                  "request_id": response._request_id, "cost_usd": cost, "response": resp}
        (out_dir / f"{q.id}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        u = resp["usage"]
        print(f"  [{i}/{len(requests)}] {q.id} {resp['stop_reason']}: in {u['input_tokens']}"
              f" (cache read {u.get('cache_read_input_tokens') or 0}), out {u['output_tokens']}, ${cost:.4f}")
    print(f"\nSpent ${spent:.4f} in {time.perf_counter() - started:.0f}s. Raw responses in {out_dir}")


if __name__ == "__main__":
    main()
