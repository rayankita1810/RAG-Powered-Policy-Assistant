"""Central configuration: model IDs, retrieval knobs, thresholds.

Keeping these in one place makes them easy to tune and easy to read off in evals.
"""
from __future__ import annotations

import os

# Load a local .env if present so ANTHROPIC_API_KEY / POLICY_DB_URL are picked up
# automatically. Best-effort: if python-dotenv isn't installed, real environment
# variables still work.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ModuleNotFoundError:
    pass

# --- Models ---
# Generation runs on Opus 4.8 — citation-faithful synthesis is the part where
# correctness matters most.
GEN_MODEL = "claude-opus-4-8"
# LLM-as-judge grading runs on Haiku 4.5 to keep eval cost low.
JUDGE_MODEL = "claude-haiku-4-5"

# --- Embeddings ---
# Same model MUST be used at ingest and query time, or recall silently collapses.
EMBED_MODEL = "bge-small-en-v1.5"   # via sentence-transformers
EMBED_DIM = 384                      # bge-small-en-v1.5 dimensionality

# --- Retrieval (hybrid: dense + BM25, fused with RRF) ---
TOP_K = 12              # final chunks handed to the model after fusion
CANDIDATE_POOL = 30     # how many each retriever returns before fusion
RRF_K = 60              # Reciprocal Rank Fusion constant (standard default)
# Dense-cosine floor; a chunk is also "relevant" if BM25 found it. Calibrated for
# bge-small-en-v1.5 (with the query instruction prefix), whose cosines run high:
# true matches ~0.6-0.85, unrelated ~0.4-0.5. Tune on real labeled data per model.
MIN_SIMILARITY = 0.55
# BM25 floor: a keyword hit only counts as "relevant" above this score. Without it, a
# single common-term overlap (e.g. "expense") would mark half the corpus relevant and
# the early-refusal path would almost never fire. Corpus-dependent — tune on real data.
MIN_BM25 = 0.5

# --- Generation ---
MAX_TOKENS = 2000

# --- Secrets / connections ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
POLICY_DB_URL = os.environ.get("POLICY_DB_URL")
