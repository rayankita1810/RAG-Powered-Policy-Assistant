# Deliverable 1 — Architecture Sketch

## Pipeline

```
                          INGESTION (offline, re-run on policy update)
 ┌──────────┐   ┌─────────────┐   ┌──────────────┐   ┌───────────────┐   ┌──────────────────┐
 │ 50 policy│──▶│ PDF parse + │──▶│ structure-   │──▶│ embed each    │──▶│ Postgres+pgvector│
 │  PDFs    │   │ text extract│   │ aware chunk  │   │ chunk (ST)    │   │ chunks + metadata│
 └──────────┘   └─────────────┘   └──────────────┘   └───────────────┘   └──────────────────┘
                 pdfplumber/        ~500 tok chunks,    sentence-          id, policy_id,
                 unstructured       carries policy_id,  transformers       section, version,
                                    section, page       (bge-small)        text, embedding,
                                                                           page, effective_date

                          QUERY (online, per request)
 ┌──────┐  ┌──────────┐  ┌─────────────────────────────┐  ┌──────────────┐  ┌────────────────┐
 │ user │─▶│ embed    │─▶│ HYBRID RETRIEVAL            │─▶│ assemble     │─▶│ Claude Opus 4.8│
 │ query│  │ query    │  │  dense (pgvector cosine) ┐  │  │ context block│  │ (cached system │
 └──────┘  └──────────┘  │  BM25 (Postgres FTS)     ├─▶│  │ w/ chunk IDs │  │  + grounded    │
                         │  fuse via RRF → top-k≈12 ┘  │  └──────────────┘  │  generation)   │
                         │  + metadata filter          │                    └───────┬────────┘
                         └─────────────────────────────┘                            ▼
                                                                    JSON: answer + citations
                                                                          + conflict + refusal flag
```

## Tech choices and justification

- **Parsing — `pdfplumber` + `unstructured`.** Policy PDFs are heading- and
  table-heavy; I need structure (section titles, tables for expense limits)
  preserved, not just a text blob. Scanned/image PDFs are flagged at ingest and
  routed to OCR or a human — silently embedding empty text is the #1 hygiene failure.

- **Chunking — structure-aware, ~500 tokens, ~75 token overlap, never split across a
  policy boundary.** Each chunk carries `policy_id`, `section`, `page`, `version`,
  `effective_date`. The chunk *is* the citation unit, so its metadata is load-bearing.
  Overlap prevents answers being cut in half mid-sentence.

- **Embeddings — `sentence-transformers` (`bge-small-en-v1.5`).** Open-source, runs
  locally, no per-call cost, and ~50 PDFs (a few thousand chunks) is trivial to embed
  and re-embed. A hosted embedding API adds cost and a dependency for zero recall
  benefit at this scale.

- **Store — Postgres + `pgvector`.** The client likely already runs Postgres; one
  system instead of a separate vector DB. At a few thousand chunks, exact cosine
  search is instant — no HNSW index needed in v1 (pgvector supports it when they
  grow). Metadata filtering (by department, by `effective_date`) is just SQL `WHERE`.

- **Retrieval — hybrid dense + BM25, fused with Reciprocal Rank Fusion (RRF).** Dense
  vectors capture meaning but are soft on literal tokens; policy queries are full of
  literals — dollar figures (`$75`), section numbers (`§3.2`), acronyms (`VPN`, `PTO`),
  rigid phrases (`international travel`). BM25 (via Postgres full-text search,
  `ts_rank_cd`) nails exactly those. We run both retrievers, take ~30 candidates each,
  and fuse with RRF (`Σ 1/(k+rank)`, `k=60`) — fusion by *rank* sidesteps the fact that
  cosine and BM25 scores aren't on the same scale, with no weight tuning. **This costs
  nothing extra in infra:** BM25 is native Postgres, and we're already there for
  pgvector. For policy QA the lexical signal is worth enough that hybrid is the right
  v1 default, not a v1.5 add-on.

- **Generation — Claude Opus 4.8 (`claude-opus-4-8`).** The task is citation-faithful
  synthesis and conflict reasoning over retrieved text — the part where correctness
  matters most. The large system prompt is **prompt-cached** (stable prefix), so we
  pay the ~1.25× cache write once and ~0.1× cache reads thereafter.

- **Eval judge — Claude Haiku 4.5 (`claude-haiku-4-5`).** LLM-as-judge grading runs
  frequently; Haiku keeps that cheap without affecting the production answer path.

## Deliberate non-decisions (v1 scope discipline)

- **No cross-encoder reranker in v1.** Hybrid + RRF (above) gives most of the
  precision win cheaply; a heavyweight cross-encoder rerank on top is a v1.5 lever,
  not a v1 necessity at 50 docs. (Note: I *do* include BM25+RRF in v1 — it's nearly
  free in Postgres and the policy domain rewards lexical matching heavily.)
- **No HNSW index in v1.** Exact search is fast enough at this corpus size.
- **No hosted embedding API.** Local embeddings are free and sufficient here.

The hard problems in this system are **citation correctness** and **refusal
calibration**, not retrieval scale — so that's where the engineering effort goes.
