"""Offline ingestion: PDF -> text -> structure-aware chunks -> embeddings -> DB.

Re-run whenever a policy changes. Parsing, embedding, and DB writes are STUBBED, but
the stage boundaries and the metadata each chunk must carry are real. The metadata is
load-bearing: it becomes the citation provenance at query time.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger("policy_assistant.ingest")


@dataclass(frozen=True)
class RawDocument:
    """A parsed policy document before chunking."""
    policy_id: str          # e.g. "FIN-TRAVEL"
    version: str            # e.g. "2024-03"
    effective_date: str     # ISO 8601
    department: str         # "finance" | "hr" | "it-security"
    pages: list[str]        # text per page (empty string => likely scanned/image)


def parse_pdf(path: str, policy_id: str, version: str,
              effective_date: str, department: str) -> RawDocument:
    """Extract structured text from a policy PDF.

    Production: pdfplumber for text/tables, `unstructured` for section detection.
    CRITICAL hygiene gate: if a page yields empty/near-empty text, the PDF is likely
    scanned — flag it for OCR or human review instead of embedding emptiness.
    """
    raise NotImplementedError("Wire to pdfplumber / unstructured (see docstring).")


def flag_low_text_pages(doc: RawDocument) -> list[int]:
    """Return indices of pages that look like un-extractable (scanned) content.
    These should NOT be silently embedded — route them to OCR / a human."""
    return [i for i, page in enumerate(doc.pages) if len(page.strip()) < 30]


def chunk_document(doc: RawDocument) -> list[dict]:
    """Structure-aware chunking: ~500 tokens, ~75 overlap, never cross a policy
    boundary. Each chunk dict carries the provenance needed for citations.

    Returns dicts (not Chunk objects) because embeddings aren't attached yet:
        {chunk_id, policy_id, section, page, version, effective_date,
         department, text}
    """
    raise NotImplementedError("Implement structure-aware splitter (see docstring).")


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Attach an `embedding` vector to each chunk dict (sentence-transformers,
    config.EMBED_MODEL). Batch-encode for speed."""
    raise NotImplementedError("Wire to sentence-transformers batch encode.")


def upsert_chunks(chunks: list[dict]) -> int:
    """Insert/update chunks in Postgres+pgvector. When a new version of a policy_id
    is ingested, mark prior versions is_active = FALSE so stale policy isn't served.
    Returns the number of chunks written."""
    raise NotImplementedError("Wire to Postgres upsert + supersede-old-versions.")


def ingest_one(path: str, policy_id: str, version: str,
               effective_date: str, department: str) -> int:
    """Full ingestion for a single PDF. Orchestrates the stages above."""
    doc = parse_pdf(path, policy_id, version, effective_date, department)

    low_text = flag_low_text_pages(doc)
    if low_text:
        logger.warning("low_text_pages policy_id=%s pages=%s — route to OCR/human",
                       policy_id, low_text)

    chunks = chunk_document(doc)
    chunks = embed_chunks(chunks)
    written = upsert_chunks(chunks)
    logger.info("ingested policy_id=%s version=%s chunks=%d", policy_id, version, written)
    return written
