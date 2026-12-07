"""How heavy is each model at question time? Parameters, size in memory, and latency on the
CPU, because the free host of M8 has no GPU (and 512 MB of RAM on Render's free plan).
Indexing speed on the GPU is printed by scripts/embed.py. $0.

    uv run python scripts/bench_models.py
    uv run python scripts/bench_models.py --models bge-small --no-reranker
"""

import argparse
import time
from statistics import median

from finrag.embed import MODELS, Embedder
from finrag.evalset import load_split


def size(module) -> tuple[float, float]:
    params = sum(p.numel() for p in module.parameters())
    return params / 1e6, params * 4 / 2**20  # millions, MB in float32


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=MODELS)
    ap.add_argument("--no-reranker", action="store_true")
    ap.add_argument("--n", type=int, default=20, help="questions to time")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)  # a small cloud machine, not this desktop's full CPU
    questions = [q.question for q in load_split("dev")][:args.n]

    print(f"CPU, 4 threads, float32, one question at a time ({args.n} dev questions)\n")
    print(f"{'model':22} {'params':>8} {'MB fp32':>8} {'load s':>7} {'median ms':>10}")
    for name in args.models:
        started = time.perf_counter()
        emb = Embedder(MODELS[name], device="cpu")
        load = time.perf_counter() - started
        emb.queries(questions[:1])  # warm-up
        times = []
        for q in questions:
            t = time.perf_counter()
            emb.queries([q])
            times.append((time.perf_counter() - t) * 1000)
        m, mb = size(emb.st)
        print(f"{name:22} {m:>7.0f}M {mb:>8.0f} {load:>7.1f} {median(times):>10.0f}  (embed the question)")
        del emb

    if not args.no_reranker:
        from sentence_transformers import CrossEncoder
        started = time.perf_counter()
        ce = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=1024, device="cpu")
        load = time.perf_counter() - started
        passage = " ".join(["Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420)"] * 25)
        pairs = [(questions[0], passage)] * 50  # ~300 words each, like a fixed chunk
        t = time.perf_counter()
        ce.predict(pairs, batch_size=16, show_progress_bar=False)
        ms = (time.perf_counter() - t) * 1000
        m, mb = size(ce.model)
        print(f"{'bge-reranker-v2-m3':22} {m:>7.0f}M {mb:>8.0f} {load:>7.1f} {ms:>10.0f}  (rerank 50 chunks)")


if __name__ == "__main__":
    main()
