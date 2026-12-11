"""Local embedding models: text -> vector on the GPU, $0 per run, data never leaves the machine.

An embedding model reads at most `max_tokens` tokens. Anything after that is silently
dropped: the vector describes only the start of the chunk. `count_tokens` makes that
visible, because a FinanceBench page chunk is often longer than bge-small's 512 tokens.

Models are loaded lazily, so importing this module does not need torch.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class EmbeddingModel:
    name: str            # short name stored in the embeddings table, e.g. bge-small
    hf_id: str           # Hugging Face model id
    dim: int             # vector size
    max_tokens: int      # input limit, including the model's special tokens
    query_prefix: str = ""   # some models want an instruction in front of the question only
    dtype: str = "float16"   # GPU precision; Qwen3 was trained in bfloat16


MODELS = {
    m.name: m
    for m in [
        # BGE v1.5: the instruction goes in front of short queries, never in front of passages.
        EmbeddingModel(
            "bge-small", "BAAI/bge-small-en-v1.5", 384, 512,
            "Represent this sentence for searching relevant passages: ",
        ),
        # Qwen3: decoder-based, 0.6B parameters, last-token pooling; the instruction is the
        # model card's generic default (not tuned on our dev questions). Its limit is 32k
        # tokens; 1,024 covers 99%+ of our chunks and keeps GPU memory small.
        EmbeddingModel(
            "qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", 1024, 1024,
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
            "bfloat16",
        ),
        # BGE-M3: XLM-RoBERTa large, 568M parameters, dense vectors only here; no instruction.
        EmbeddingModel("bge-m3", "BAAI/bge-m3", 1024, 1024),
    ]
}


def index_key(model: str, meta: bool) -> str:
    """Name of a set of vectors in the embeddings table: the model, plus "+meta" when each chunk
    was embedded with its metadata header in front of the text."""
    return f"{model}+meta" if meta else model


class Embedder:
    """One loaded model. Vectors are L2-normalised, so cosine distance = 1 - dot product."""

    def __init__(self, model: EmbeddingModel, device: str | None = None, cpu_dtype: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # On the CPU, float32 by default: Qwen3's config says bfloat16, which most CPUs run slowly
        # (M8, this desktop, 4 threads: 280 ms vs 1,363 ms per question). FINRAG_CPU_DTYPE=bfloat16
        # halves the memory (Qwen3: 2.4 GB -> 1.2 GB) for a small server; the question vectors
        # barely change (cosine >= 0.998 against float32 on 20 dev questions).
        # On the GPU: load in float32, then cast to model.dtype below.
        load = os.getenv("FINRAG_CPU_DTYPE", "float32") if cpu_dtype is None else cpu_dtype
        if self.device != "cpu":
            load = "float32"
        self.st = SentenceTransformer(model.hf_id, device=self.device, model_kwargs={"dtype": getattr(torch, load)})
        self.st.max_seq_length = model.max_tokens
        if self.device == "cuda":
            # half precision: about 2x faster on the GPU; rankings do not change in practice
            self.st.to(getattr(torch, model.dtype))

    def count_tokens(self, texts: list[str]) -> list[int]:
        """Tokens the model would need to read each whole text (special tokens included)."""
        enc = self.st.tokenizer(texts, add_special_tokens=True, truncation=False)["input_ids"]
        return [len(ids) for ids in enc]

    def passages(self, texts: list[str], batch_size: int = 64):
        return self.st.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)

    def queries(self, texts: list[str]):
        return self.passages([self.model.query_prefix + t for t in texts])


def to_pgvector(vec) -> str:
    """pgvector text format: '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{x:.6g}" for x in vec) + "]"
