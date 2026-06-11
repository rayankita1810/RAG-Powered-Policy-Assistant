"""End-to-end query pipeline: retrieve (hybrid) -> generate (grounded) -> validate.

Three design decisions worth noticing:
  (a) FAIL CLOSED — if retrieval breaks, we error rather than let the model answer
      ungrounded.
  (b) REFUSE BEFORE CALLING THE MODEL when retrieval is empty — the cheapest, most
      reliable hallucination guard there is.
  (c) APPLICATION-LAYER CITATION VALIDATOR — strip any cited chunk we never supplied,
      so the prompt AND the code both defend against phantom citations.

Run a no-API preview of the assembled prompt:
    python -m src.pipeline --dry-run "What is the daily meal limit for domestic travel?"
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anthropic

from . import config, retrieval
from .config import GEN_MODEL, MAX_TOKENS, TOP_K
from .prompts import SYSTEM_PROMPT
from .schema import OUTPUT_SCHEMA, AssistantAnswer, Chunk

logger = logging.getLogger("policy_assistant.pipeline")


class RetrievalError(RuntimeError):
    """Raised when retrieval fails — we never fall back to ungrounded generation."""


class GenerationError(RuntimeError):
    """Raised when the model call fails or is refused by safety classifiers."""


def build_context_block(chunks: list[Chunk]) -> str:
    """Render retrieved chunks into the <context> block, exposing the chunk_id the
    model must cite. Best-first so the model sees strongest evidence first."""
    parts = []
    for c in chunks:
        parts.append(
            f'<excerpt chunk_id="{c.chunk_id}" policy_id="{c.policy_id}" '
            f'section="{c.section}" effective_date="{c.effective_date}">\n'
            f"{c.text}\n</excerpt>"
        )
    return "<context>\n" + "\n\n".join(parts) + "\n</context>"


def _is_relevant(c: Chunk) -> bool:
    """A chunk is relevant if it has a strong-enough keyword OR dense match. BOTH
    paths are floored: a bare BM25 hit on a single common term (e.g. "expense") is
    not enough — it must clear config.MIN_BM25 — and a dense hit must clear
    config.MIN_SIMILARITY. Floors are read at call time so the demo can re-calibrate
    for its lightweight fallback embedding.

    Note: this gate is only the FIRST refusal layer (it catches zero-relevant-result
    queries before we call the model). Weakly-relevant retrieval still reaches the
    model, where the grounding rules + citation validator are the second layer."""
    keyword_ok = "keyword" in c.retrievers and c.keyword_score >= config.MIN_BM25
    dense_ok = c.similarity >= config.MIN_SIMILARITY
    return keyword_ok or dense_ok


def _normalize_text(s: str) -> str:
    """Normalize for substring comparison: NFKC, unify smart quotes/dashes, collapse
    whitespace, lowercase. Prevents false citation rejections when the model reproduces
    a quote with different whitespace, curly quotes, or casing."""
    s = unicodedata.normalize("NFKC", s)
    for fancy, plain in (("‘", "'"), ("’", "'"), ("“", '"'),
                         ("”", '"'), ("–", "-"), ("—", "-")):
        s = s.replace(fancy, plain)
    return re.sub(r"\s+", " ", s).strip().lower()


def validate_citations(citations: list[dict], chunks: list[Chunk]) -> list[dict]:
    """Drop any citation that (a) points at a chunk we never supplied, or (b) carries a
    `quote` that isn't actually present in that chunk. Both are application-layer
    defenses against citation/quote hallucination. Comparison is normalized so genuine
    quotes with cosmetic differences are NOT wrongly dropped."""
    text_by_id = {c.chunk_id: _normalize_text(c.text) for c in chunks}
    kept: list[dict] = []
    for cit in citations:
        cid = cit.get("chunk_id")
        if cid not in text_by_id:
            continue  # fabricated chunk id
        quote = _normalize_text(cit.get("quote", ""))
        if quote and quote not in text_by_id[cid]:
            continue  # quote not actually in the cited chunk
        kept.append(cit)
    return kept


def answer_question(
    client: anthropic.Anthropic,
    question: str,
    department: str | None = None,
) -> AssistantAnswer:
    """Retrieve relevant policy, then generate a grounded, cited answer."""
    import anthropic  # imported lazily so --dry-run works without the SDK installed

    # 1. Retrieve (hybrid dense + BM25, fused with RRF).
    try:
        q_emb = retrieval.embed_query(question)
        chunks = retrieval.hybrid_search(question, q_emb, k=TOP_K, department=department)
    except Exception:
        logger.exception("retrieval_failed")
        raise RetrievalError("Could not search policy documents right now.")

    relevant = [c for c in chunks if _is_relevant(c)]

    # 2. Early refusal: nothing relevant retrieved -> don't even call the model.
    if not relevant:
        logger.info("no_relevant_chunks question=%r", question)
        return AssistantAnswer(
            answer_found=False,
            answer_markdown=("I couldn't find anything about this in current policy. "
                             "Please contact the relevant policy owner."),
            conflict_detected=False,
            citations=[],
            retrieved_chunk_ids=[],
        )

    context_block = build_context_block(relevant)
    valid_ids = {c.chunk_id for c in relevant}

    # 3. Generate. System prompt is cached (stable prefix); volatile context + question
    #    go in the user turn, after the cache breakpoint.
    try:
        resp = client.messages.create(
            model=GEN_MODEL,
            max_tokens=MAX_TOKENS,
            system=[{
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{
                "role": "user",
                "content": f"{context_block}\n\nQuestion: {question}",
            }],
            output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        )
    except anthropic.APIError:
        # Base class — covers APIStatusError, APIConnectionError, APITimeoutError.
        logger.exception("generation_failed")
        raise GenerationError("The assistant is temporarily unavailable.")

    if resp.stop_reason == "refusal":   # safety classifier declined
        logger.warning("model_refusal stop_details=%s", resp.stop_details)
        raise GenerationError("Request could not be processed.")

    # 4. Parse structured output (schema guarantees valid JSON in the text block).
    raw = next(b.text for b in resp.content if b.type == "text")
    data = json.loads(raw)

    # 5. Citation validator: drop citations with a fabricated chunk id OR a quote that
    #    isn't actually in the cited chunk (normalized comparison).
    clean_citations = validate_citations(data["citations"], relevant)
    if len(clean_citations) != len(data["citations"]):
        logger.warning("dropped_invalid_citations question=%r", question)

    # 5b. No-citation-then-no-answer guard (failure mode #2): if the model claims an
    #     answer but every citation was invalid, downgrade to a refusal.
    answer_found = data["answer_found"]
    answer_md = data["answer_markdown"]
    if answer_found and not clean_citations:
        logger.warning("answer_without_valid_citations question=%r", question)
        answer_found = False
        answer_md = ("I couldn't find this supported by current policy. "
                     "Please contact the relevant policy owner.")

    return AssistantAnswer(
        answer_found=answer_found,
        answer_markdown=answer_md,
        conflict_detected=data["conflict_detected"],
        citations=clean_citations,
        retrieved_chunk_ids=sorted(valid_ids),
    )


# --- Sample chunks for --dry-run (mirror data/mock_policies.md) ---

def _sample_chunks() -> list[Chunk]:
    return [
        Chunk("FIN-TRAVEL#3.2", "FIN-TRAVEL", "3.2 Meal Allowance", 4, "2024-03",
              "2024-03-01",
              "Domestic travel meal allowance is reimbursed up to $75 per day.",
              similarity=0.71, retrievers=("dense", "keyword")),
        Chunk("ITSEC-DEVICE#2.4", "ITSEC-DEVICE", "2.4 Hardware Procurement", 2,
              "2024-01", "2024-01-15",
              "Employee laptop purchases are capped at $1,500 without VP approval.",
              similarity=0.44, retrievers=("keyword",)),
    ]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Policy Assistant pipeline")
    parser.add_argument("question")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the assembled prompt + schema; no API call.")
    args = parser.parse_args()

    if args.dry_run:
        ctx = build_context_block(_sample_chunks())
        print("=" * 70, "\nSYSTEM PROMPT (cached):\n", "=" * 70, sep="")
        print(SYSTEM_PROMPT)
        print("\n" + "=" * 70, "\nUSER MESSAGE:\n", "=" * 70, sep="")
        print(f"{ctx}\n\nQuestion: {args.question}")
        print("\n" + "=" * 70, "\nOUTPUT SCHEMA:\n", "=" * 70, sep="")
        print(json.dumps(OUTPUT_SCHEMA, indent=2))
    else:
        import anthropic

        logging.basicConfig(level=logging.INFO)
        client = anthropic.Anthropic()
        answer = answer_question(client, args.question)
        print(json.dumps(answer.__dict__, indent=2))
