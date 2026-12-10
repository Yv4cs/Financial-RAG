"""Embed every chunk that has no vector yet for the chosen model, on the local GPU. $0, no API.

    uv run python scripts/embed.py                     # bge-small, all strategies
    uv run python scripts/embed.py --model bge-small --strategies page
    uv run python scripts/embed.py --meta              # embed "header + text" (M3), stored as bge-small+meta

Resumable: work is committed in blocks, and only chunks without a vector for this model are
embedded, so a crash or a re-ingest costs only the missing part. At the end it prints how
many chunks were longer than the model can read (the tail of those chunks is invisible to
vector search).
"""

import argparse
import time
from statistics import median

from finrag.chunking import STRATEGIES
from finrag.db import connect, init_schema
from finrag.embed import MODELS, Embedder, index_key, to_pgvector

BLOCK = 2048


def pct(values: list[int], p: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bge-small", choices=MODELS)
    ap.add_argument("--strategies", nargs="*", default=list(STRATEGIES), choices=STRATEGIES)
    ap.add_argument("--meta", action="store_true", help="prepend the chunk's metadata header to its text")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    model = MODELS[args.model]
    key = index_key(model.name, args.meta)

    with connect(autocommit=True) as conn:  # so each block below really commits
        init_schema(conn)
        todo = [r[0] for r in conn.execute(
            "SELECT c.id FROM chunks c WHERE c.strategy = ANY(%s) AND c.workspace_id = current_workspace() AND NOT EXISTS"
            " (SELECT 1 FROM embeddings e WHERE e.model = %s AND e.chunk_id = c.id) ORDER BY c.id",
            (args.strategies, key),
        )]
        print(f"{key} ({model.hf_id}): {len(todo)} chunks to embed")
        if todo:
            emb = Embedder(model)
            print(f"device: {emb.device}")
            started = time.perf_counter()
            for start in range(0, len(todo), BLOCK):
                ids = todo[start:start + BLOCK]
                rows = conn.execute("SELECT id, header, text FROM chunks WHERE id = ANY(%s) ORDER BY id",
                                    (ids,)).fetchall()
                texts = [f"{h}\n{t}" if args.meta else t for _, h, t in rows]
                n_tokens = emb.count_tokens(texts)
                vectors = emb.passages(texts, batch_size=args.batch_size)
                with conn.transaction(), conn.cursor() as cur, cur.copy(
                    "COPY embeddings (model, chunk_id, embedding, n_tokens, truncated) FROM STDIN"
                ) as copy:
                    for (cid, _, _), vec, n in zip(rows, vectors, n_tokens):
                        copy.write_row((key, cid, to_pgvector(vec), n, n > model.max_tokens))
                done = start + len(ids)
                rate = done / (time.perf_counter() - started)
                print(f"  {done}/{len(todo)} ({rate:.0f} chunks/s)")
            print(f"Embedded {len(todo)} chunks in {time.perf_counter() - started:.0f}s")

        print(f"\nTokens per chunk ({key}, limit {model.max_tokens}):")
        print(f"{'strategy':9} {'chunks':>7} {'median':>7} {'p90':>6} {'max':>6} {'truncated':>10}")
        for strategy, tokens in conn.execute(
            "SELECT c.strategy, array_agg(e.n_tokens) FROM embeddings e JOIN chunks c ON c.id = e.chunk_id"
            " WHERE e.model = %s GROUP BY c.strategy ORDER BY c.strategy", (key,),
        ):
            cut = sum(t > model.max_tokens for t in tokens)
            print(f"{strategy:9} {len(tokens):>7} {median(tokens):>7.0f} {pct(tokens, .9):>6} {max(tokens):>6}"
                  f" {cut:>6} ({cut / len(tokens):.0%})")


if __name__ == "__main__":
    main()
