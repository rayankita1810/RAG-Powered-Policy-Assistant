"""Offline demo runner — hybrid retrieval + assembled prompt over the mock policies.

No database and no API key needed. For each sample question it shows:
  1. the fused hybrid ranking (dense + BM25 via RRF), with per-retriever provenance,
  2. which chunks pass the relevance gate,
  3. the exact context block + question that WOULD be sent to Claude,
     OR an early refusal when nothing relevant was retrieved.

  python -m demo.run_demo            # all sample questions
  python -m demo.run_demo "..."      # one custom question
  python -m demo.run_demo --live     # also call Claude (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import json

from src import config, retrieval
from src.pipeline import _is_relevant, build_context_block

from . import local_store

SAMPLE_QUESTIONS = [
    ("Exact-fact recall", "What's the daily meal limit for domestic travel?"),
    ("Multi-doc synthesis", "What do I need to do before international travel?"),
    ("Conflict handling", "What's the laptop spend limit?"),
    ("Out-of-scope refusal", "What is the dress code policy?"),
]

BAR = "=" * 78


def show_retrieval(question: str) -> list:
    q_emb = retrieval.embed_query(question)
    fused = retrieval.hybrid_search(question, q_emb, k=config.TOP_K)

    print("  fused ranking (RRF of dense + BM25):")
    if not fused:
        print("    (no candidates from either retriever)")
    for c in fused:
        flag = "✓" if _is_relevant(c) else "·"
        via = "+".join(c.retrievers)
        print(f"    {flag} {c.chunk_id:18s} rrf={c.rrf_score:.5f} "
              f"dense_sim={c.similarity:.2f} bm25={c.keyword_score:.2f}  via={via}")

    relevant = [c for c in fused if _is_relevant(c)]
    print(f"  relevance gate: keep if bm25 >= {config.MIN_BM25} OR "
          f"dense_sim >= {config.MIN_SIMILARITY}")
    print(f"  -> {len(relevant)} chunk(s) pass\n")
    return relevant


def run_offline(question: str) -> None:
    relevant = show_retrieval(question)
    if not relevant:
        print("  RESULT: early refusal — nothing relevant retrieved, so the model is")
        print("          never called. Returns answer_found=false, no citations.\n")
        return
    print("  CONTEXT BLOCK that would be sent to Claude:")
    print("  " + build_context_block(relevant).replace("\n", "\n  "))
    print()


def run_live(question: str) -> None:
    import anthropic

    client = anthropic.Anthropic()
    from src.pipeline import answer_question
    ans = answer_question(client, question)
    print("  LIVE ANSWER (Claude Opus 4.8):")
    print("  " + json.dumps(ans.__dict__, indent=2).replace("\n", "\n  "))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Policy Assistant demo")
    parser.add_argument("question", nargs="?", help="A single custom question.")
    parser.add_argument("--live", action="store_true",
                        help="Also call Claude for a real answer (needs API key).")
    args = parser.parse_args()

    local_store.activate()
    backend = ("sentence-transformers" if local_store.USING_REAL_EMBEDDINGS
               else "char-n-gram fallback (stand-in for a semantic model)")
    print(BAR)
    print(f"Offline demo — dense backend: {backend}")
    print(f"Corpus: {len(local_store._DOCS)} mock policy chunks | top_k={config.TOP_K}")
    print(BAR)

    questions = ([("Custom", args.question)] if args.question else SAMPLE_QUESTIONS)
    for label, q in questions:
        print(f"\n[{label}]  {q}")
        print("-" * 78)
        run_offline(q)
        if args.live:
            run_live(q)


if __name__ == "__main__":
    main()
