# P2 learning journal

Write in your own words. Tick ✅ only when you can explain it without notes.

## Core knowledge
### Retrieval
- [ ] Embeddings: what a vector represents, cosine similarity, why the same model must embed documents and questions
- [ ] Chunking: size, overlap, page vs section; why tables are hard
- [ ] Keyword (full-text / BM25) vs vector search, and hybrid with Reciprocal Rank Fusion
- [ ] Rerankers (cross-encoders) vs embedding models (bi-encoders): speed vs accuracy
- [ ] Metadata filtering; why a shared index over many companies is harder than one document
- [ ] Vector indexes in pgvector (HNSW vs IVFFlat), exact vs approximate search
### Evaluation
- [ ] Retrieval metrics: recall@k, MRR; why retrieval is measured separately from answers
- [ ] Answer metrics: correct / incorrect / refused; numeric tolerance; LLM-as-judge and how to check the judge
### Generation
- [ ] Grounding and citations (`search_result` blocks); refusing when the context lacks the answer
- [ ] Prompt caching: what is cached, when it saves money
- [ ] Follow-up questions: rewriting "and in 2019?" into a standalone query
### Production
- [ ] Streaming responses (SSE)
- [ ] Multi-tenancy and row-level security
- [ ] Prompt injection: direct vs indirect; why retrieved text is data, not instructions

## Journal

<!-- Write from here -->
