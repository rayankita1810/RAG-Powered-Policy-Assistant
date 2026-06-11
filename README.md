# Policy Assistant (RAG) — v1

A retrieval-augmented Policy Assistant. Employees ask plain-language questions
("What's the daily expense limit for international travel?") and get answers
drawn **only** from the company's ~50 policy PDFs, with a citation for every claim.

This repository is the **scoping + skeleton** for v1. Embedding and database calls
are stubbed (`NotImplementedError`), but function signatures, types, control flow,
and error paths are real and correct — a reviewer can read this and know exactly
what the production version looks like.

---

## Deliverables map

The assignment asks for six things. Here's where each one lives:

| # | Deliverable          | Location |
|---|----------------------|----------|
| 1 | Architecture sketch  | [`docs/01_architecture.md`](docs/01_architecture.md) |
| 2 | Answering prompt     | [`docs/02_answering_prompt.md`](docs/02_answering_prompt.md) · code in [`src/prompts.py`](src/prompts.py), [`src/schema.py`](src/schema.py) |
| 3 | Implementation skeleton | [`src/`](src/) — see [`src/pipeline.py`](src/pipeline.py) for the end-to-end flow |
| 4 | Evals (6)            | [`docs/04_evals.md`](docs/04_evals.md) · code in [`evals/`](evals/) |
| 5 | Failure recovery     | [`docs/05_failure_recovery.md`](docs/05_failure_recovery.md) |
| 6 | Client message       | [`docs/06_client_message.md`](docs/06_client_message.md) |

Mock policy data (3 snippets, including a deliberate conflict) is in
[`data/mock_policies.md`](data/mock_policies.md).

---

## Architecture at a glance

```
                          INGESTION (offline, re-run on policy update)
 ┌──────────┐   ┌─────────────┐   ┌──────────────┐   ┌───────────────┐   ┌──────────────────┐
 │ 50 policy│──▶│ PDF parse + │──▶│ structure-   │──▶│ embed each    │──▶│ Postgres+pgvector│
 │  PDFs    │   │ text extract│   │ aware chunk  │   │ chunk (ST)    │   │ chunks + metadata│
 └──────────┘   └─────────────┘   └──────────────┘   └───────────────┘   └──────────────────┘

                          QUERY (online, per request)
 ┌──────┐  ┌──────────┐  ┌─────────────────────────┐  ┌──────────────┐  ┌────────────────┐
 │ user │─▶│ embed    │─▶│ HYBRID: dense (pgvector)│─▶│ assemble     │─▶│ Claude Opus 4.8│
 │ query│  │ query    │  │  + BM25 (Postgres FTS)  │  │ context block│  │ (cached system)│
 └──────┘  └──────────┘  │  fused via RRF → top-k  │  │ w/ chunk IDs │  └───────┬────────┘
                         └─────────────────────────┘  └──────────────┘          ▼
                                                          JSON: answer + citations + flags
```

Full reasoning for every tech choice is in [`docs/01_architecture.md`](docs/01_architecture.md).

**Generation model:** Claude Opus 4.8 (`claude-opus-4-8`).
**Eval judge:** Claude Haiku 4.5 (`claude-haiku-4-5`), to keep eval cost low.

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env              # then add your ANTHROPIC_API_KEY
```

## Run the demo

`demo/` ships a self-contained backend (`demo/local_store.py`) that implements the
three stubbed retrieval functions in-memory over the mock policies: a real Okapi BM25
keyword retriever, a local embedding (uses `sentence-transformers` if installed, else
a labeled char-n-gram fallback), and the real RRF fusion from `src/retrieval.py`.

```powershell
# Offline: hybrid retrieval + the exact prompt that WOULD be sent to Claude,
# for four sample questions (exact-fact, multi-doc, conflict, refusal):
python -m demo.run_demo

# Ask your own question:
python -m demo.run_demo "Do I need approval to buy a monitor?"

# Add the live Claude generation step (needs ANTHROPIC_API_KEY in .env):
python -m demo.run_demo --live
```

Each question prints the fused ranking with per-retriever provenance (`via=dense`,
`via=keyword`, `via=dense+keyword`), which chunks pass the relevance gate, and the
assembled context block — or an early refusal when nothing relevant is retrieved.

> The char-n-gram fallback is a stand-in, not a real semantic model; the demo
> re-calibrates the similarity floor for it (`FALLBACK_MIN_SIMILARITY`). Install
> `sentence-transformers` for true semantic dense retrieval.

### Other entry points

```powershell
# Inspect the assembled prompt + schema for one question (no API call):
python -m src.pipeline --dry-run "What is the daily meal limit for domestic travel?"

# List the six evals and their grading strategy:
python -m evals.run_evals --list
```

## Going fully live (production)

Wire the three stubs in `src/retrieval.py` (`embed_query`, `vector_search`,
`keyword_search`) to a Postgres+pgvector instance — the SQL is in their docstrings.
Everything else (fusion, generation, citation validation, evals) is already real.

## Project layout

```
policy-assistant/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   └── mock_policies.md          # 3 mock policy snippets (1 deliberate conflict)
├── docs/                         # deliverables 1, 2, 4, 5, 6
│   ├── 01_architecture.md
│   ├── 02_answering_prompt.md
│   ├── 04_evals.md
│   ├── 05_failure_recovery.md
│   └── 06_client_message.md
├── src/                          # deliverable 3: implementation skeleton
│   ├── __init__.py
│   ├── config.py                 # model IDs, k, thresholds
│   ├── schema.py                 # output JSON schema + typed data contracts
│   ├── prompts.py                # the generation system prompt
│   ├── ingest.py                 # PDF → chunks → embeddings → DB (stubbed)
│   ├── retrieval.py              # hybrid: dense + BM25 + RRF fusion (search stubbed, fusion real)
│   └── pipeline.py               # answer_question(): retrieve → generate → validate
├── evals/                        # deliverable 4: eval definitions + harness
│   ├── __init__.py
│   ├── eval_cases.py
│   └── run_evals.py
└── demo/                         # runnable offline demo (no DB, no API key)
    ├── __init__.py
    ├── local_store.py            # in-memory BM25 + local embedding backend
    └── run_demo.py               # prints hybrid ranking + assembled prompt
```
