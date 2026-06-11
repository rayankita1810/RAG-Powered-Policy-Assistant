"""Typed data contracts and the structured-output JSON schema.

The schema is the contract between the model and the application: structured outputs
guarantee the response is valid JSON in this exact shape, so downstream code never
parses free text.
"""
from __future__ import annotations

from dataclasses import dataclass


# --- Internal data contracts ---

@dataclass(frozen=True)
class Chunk:
    """One retrievable unit of a policy document. The chunk IS the citation unit,
    so every field except `text`/`embedding` is provenance metadata."""
    chunk_id: str
    policy_id: str
    section: str
    page: int
    version: str
    effective_date: str   # ISO 8601
    text: str
    similarity: float            # dense cosine similarity (0.0 if found only by BM25)
    keyword_score: float = 0.0   # raw BM25 score (0.0 if not found by keyword search)
    rrf_score: float = 0.0       # fused rank score (set by reciprocal_rank_fusion)
    retrievers: tuple[str, ...] = ()   # which retrievers surfaced it: "dense"/"keyword"


@dataclass(frozen=True)
class AssistantAnswer:
    """Validated, application-ready answer returned by the pipeline."""
    answer_found: bool
    answer_markdown: str
    conflict_detected: bool
    citations: list[dict]
    retrieved_chunk_ids: list[str]   # what we *gave* the model — for eval/audit


# --- Structured-output schema (passed to Claude via output_config.format) ---

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "answer_found": {"type": "boolean"},
        "answer_markdown": {"type": "string"},
        "conflict_detected": {"type": "boolean"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "policy_id": {"type": "string"},
                    "section": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["chunk_id", "policy_id", "section", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer_found", "answer_markdown", "conflict_detected", "citations"],
    "additionalProperties": False,
}
