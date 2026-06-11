"""Query-time retrieval: hybrid dense + BM25, fused with Reciprocal Rank Fusion.

Why hybrid for policy QA: dense vectors capture meaning but are soft on literal
tokens — dollar figures ($75), section numbers (§3.2), acronyms (VPN, PTO), rigid
phrases ("international travel"). BM25 nails exactly those. Policy questions lean
heavily on literal matches, so we run both retrievers and fuse their rankings.

Why RRF: cosine scores and BM25 scores aren't on the same scale, so you can't just
add them. RRF fuses by *rank* (1/(k+rank)), which sidesteps score normalization and
is the robust, no-tuning default.

embed_query / vector_search / keyword_search are STUBBED (NotImplementedError) but the
signatures, return types, and SQL shapes are exactly what production uses. The fusion
logic is real and fully implemented — it needs no external services.
"""
from __future__ import annotations

from dataclasses import replace

from .config import CANDIDATE_POOL, RRF_K, TOP_K
from .schema import Chunk


# --- Dense retrieval (embeddings) ---

def embed_query(text: str) -> list[float]:
    """Embed a query with the SAME model used at ingest (bge-small-en-v1.5).

    A model/dimension mismatch here silently destroys recall, so production should
    assert len(vector) == config.EMBED_DIM before returning.

    Production body (note: bge retrieval models want an instruction prefix on the
    QUERY only — passages are embedded without it):
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL)   # load once, module-level
        prefix = "Represent this sentence for searching relevant passages: "
        return _model.encode(prefix + text, normalize_embeddings=True).tolist()
    """
    raise NotImplementedError("Wire to sentence-transformers (see docstring).")


def vector_search(
    query_embedding: list[float],
    k: int = CANDIDATE_POOL,
    department: str | None = None,
) -> list[Chunk]:
    """pgvector cosine search. Returns chunks tagged retrievers=("dense",), best-first.

    Production body (psycopg + pgvector):

        SELECT chunk_id, policy_id, section, page, version, effective_date, text,
               1 - (embedding <=> %(q)s) AS similarity
        FROM policy_chunks
        WHERE is_active = TRUE                       -- excludes superseded versions
          AND (%(dept)s IS NULL OR department = %(dept)s)
        ORDER BY embedding <=> %(q)s
        LIMIT %(k)s;

    `<=>` is pgvector's cosine-distance operator; `1 - distance` gives similarity.
    Map each row to Chunk(..., similarity=row.similarity, retrievers=("dense",)).
    """
    raise NotImplementedError("Wire to Postgres+pgvector (see docstring SQL).")


# --- Sparse / lexical retrieval (BM25 via Postgres full-text) ---

def keyword_search(
    query: str,
    k: int = CANDIDATE_POOL,
    department: str | None = None,
) -> list[Chunk]:
    """BM25-style lexical search using Postgres full-text ranking. No new system
    needed — we're already in Postgres for pgvector. Returns chunks tagged
    retrievers=("keyword",), best-first. similarity is left 0.0 (BM25 has no cosine).

    Production body (ts_rank_cd over a precomputed tsvector column):

        SELECT chunk_id, policy_id, section, page, version, effective_date, text,
               ts_rank_cd(text_tsv, websearch_to_tsquery('english', %(q)s)) AS rank
        FROM policy_chunks
        WHERE is_active = TRUE
          AND text_tsv @@ websearch_to_tsquery('english', %(q)s)
          AND (%(dept)s IS NULL OR department = %(dept)s)
        ORDER BY rank DESC
        LIMIT %(k)s;

    Map each row to Chunk(..., similarity=0.0, keyword_score=row.rank,
    retrievers=("keyword",)). Carry the raw rank as `keyword_score` so the relevance
    gate (`pipeline._is_relevant`) can apply config.MIN_BM25 — a bare term match is
    not automatically "relevant". (`text_tsv` is a generated tsvector column built at
    ingest with a GIN index.)
    """
    raise NotImplementedError("Wire to Postgres full-text search (see docstring SQL).")


# --- Fusion (fully implemented, no external deps) ---

def reciprocal_rank_fusion(
    ranked_lists: list[list[Chunk]],
    k: int = RRF_K,
) -> list[Chunk]:
    """Fuse several ranked chunk lists into one via Reciprocal Rank Fusion.

    Each chunk gets score Σ 1/(k + rank) summed across the lists it appears in
    (rank is 1-based). Duplicates are merged: we keep the max dense similarity and
    the union of `retrievers`, and set `rrf_score`. Returns fused, best-first.
    """
    scores: dict[str, float] = {}
    merged: dict[str, Chunk] = {}

    for chunks in ranked_lists:
        for rank, c in enumerate(chunks, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
            if c.chunk_id not in merged:
                merged[c.chunk_id] = c
            else:
                prev = merged[c.chunk_id]
                merged[c.chunk_id] = replace(
                    prev,
                    similarity=max(prev.similarity, c.similarity),
                    keyword_score=max(prev.keyword_score, c.keyword_score),
                    retrievers=tuple(sorted(set(prev.retrievers) | set(c.retrievers))),
                )

    fused = [replace(merged[cid], rrf_score=score) for cid, score in scores.items()]
    fused.sort(key=lambda c: c.rrf_score, reverse=True)
    return fused


def hybrid_search(
    query: str,
    query_embedding: list[float],
    k: int = TOP_K,
    department: str | None = None,
) -> list[Chunk]:
    """Run dense + BM25, fuse with RRF, return the top-k fused chunks."""
    dense = vector_search(query_embedding, k=CANDIDATE_POOL, department=department)
    keyword = keyword_search(query, k=CANDIDATE_POOL, department=department)
    fused = reciprocal_rank_fusion([dense, keyword])
    return fused[:k]
