"""In-memory retrieval backend for the offline demo.

Replaces the three stubbed functions in `src/retrieval.py` (embed_query,
vector_search, keyword_search) with working implementations over the mock policies —
no Postgres, no embedding-server required.

  - keyword_search: a real Okapi BM25 over the 5 mock chunks (pure Python).
  - vector_search:  uses sentence-transformers if installed; otherwise a clearly
                    labeled char-n-gram hashing embedding as a lightweight stand-in.
  - reciprocal_rank_fusion / hybrid_search: reused unchanged from src.retrieval.

`activate()` monkeypatches the three functions onto the retrieval module so the real
pipeline runs against this store.
"""
from __future__ import annotations

import hashlib
import math
import re

from src import retrieval
from src.schema import Chunk

# (chunk_id, policy_id, section, page, version, effective_date, department, text)
_RAW: list[tuple] = [
    ("FIN-TRAVEL#3.2", "FIN-TRAVEL", "3.2 Meal Allowance", 4, "2024-03",
     "2024-03-01", "finance",
     "Domestic travel meal allowance is reimbursed up to $75 per day. "
     "Receipts are required for any single meal over $25."),
    ("FIN-TRAVEL#4.1", "FIN-TRAVEL", "4.1 International Travel", 5, "2024-03",
     "2024-03-01", "finance",
     "All international travel must receive written manager pre-approval before "
     "booking. Per-diem rates for international destinations are listed in Appendix B."),
    ("ITSEC-DEVICE#2.4", "ITSEC-DEVICE", "2.4 Hardware Procurement", 2, "2024-01",
     "2024-01-15", "it-security",
     "Employee laptop purchases are capped at $1,500 without VP approval."),
    ("ITSEC-DEVICE#5.1", "ITSEC-DEVICE", "5.1 Travel with Company Devices", 6,
     "2024-01", "2024-01-15", "it-security",
     "When travelling internationally, employees must connect only through the "
     "company VPN and must register the device with IT before departure."),
    ("FIN-EQUIP#6.3", "FIN-EQUIP", "6.3 Personal Equipment Spend", 3, "2024-02",
     "2024-02-01", "finance",
     "Employees may expense work equipment, including laptops, up to $2,000 per year."),
]

# --- Embedding backend selection ---------------------------------------------

_EMBED_DIM = 512
try:  # real embeddings if available
    from sentence_transformers import SentenceTransformer

    _ST: SentenceTransformer | None = SentenceTransformer("BAAI/bge-small-en-v1.5")
    USING_REAL_EMBEDDINGS = True
except Exception:  # noqa: BLE001 — any failure (not installed, no weights) -> fallback
    _ST = None
    USING_REAL_EMBEDDINGS = False


def _char_ngrams(text: str, lo: int = 3, hi: int = 5) -> list[str]:
    t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    grams: list[str] = []
    for n in range(lo, hi + 1):
        grams.extend(t[i:i + n] for i in range(len(t) - n + 1))
    return grams


def _embed_fallback(text: str) -> list[float]:
    """L2-normalized char-n-gram hashing vector. A stand-in for a semantic embedding:
    it captures fuzzy token overlap (international~internationally, travel~travelling)
    without needing a model download."""
    vec = [0.0] * _EMBED_DIM
    for g in _char_ngrams(text):
        idx = int(hashlib.blake2b(g.encode(), digest_size=4).hexdigest(), 16) % _EMBED_DIM
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# bge retrieval models are trained with an instruction prefix on the QUERY only;
# passages are embedded with no prefix. Using it sharpens query↔passage separation.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _embed_passage(text: str) -> list[float]:
    """Embed a document/chunk (no query prefix)."""
    if _ST is not None:
        return _ST.encode(text, normalize_embeddings=True).tolist()
    return _embed_fallback(text)


def embed_query(text: str) -> list[float]:
    """Embed a query (bge instruction prefix when a real model is loaded)."""
    if _ST is not None:
        return _ST.encode(_BGE_QUERY_PREFIX + text, normalize_embeddings=True).tolist()
    return _embed_fallback(text)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both vectors are L2-normalized


# --- BM25 over the mock corpus -----------------------------------------------

_TOKEN = re.compile(r"[a-z0-9$]+")
_BM25_K1, _BM25_B = 1.5, 0.75

# Mirror what Postgres `to_tsvector('english', ...)` does: lowercase, drop stopwords,
# light stemming. Stemming is what makes "laptops" match a query for "laptop" — the
# morphology gap that otherwise needs the dense retriever to bridge.
_STOP = {
    "the", "a", "an", "of", "for", "to", "do", "i", "we", "you", "your", "get",
    "is", "are", "am", "what", "s", "how", "many", "my", "can", "could", "will",
    "would", "be", "in", "on", "at", "and", "or", "with", "this", "that", "it",
    "if", "when", "need", "about", "me", "us", "before", "after",
}


def _stem(t: str) -> str:
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]   # laptops->laptop, employees->employee, rates->rate
    return t


def _tok(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower())
            if t not in _STOP and len(t) > 1]


# --- Build the in-memory index once ------------------------------------------

class _Doc:
    __slots__ = ("base", "dept", "embedding", "tokens", "tf")

    def __init__(self, row: tuple):
        cid, pid, section, page, version, eff, dept, text = row
        self.base = (cid, pid, section, page, version, eff, text)
        self.dept = dept
        self.embedding = _embed_passage(text)
        self.tokens = _tok(text)
        self.tf: dict[str, int] = {}
        for tk in self.tokens:
            self.tf[tk] = self.tf.get(tk, 0) + 1


_DOCS = [_Doc(r) for r in _RAW]
_AVGDL = sum(len(d.tokens) for d in _DOCS) / len(_DOCS)
_DF: dict[str, int] = {}
for _d in _DOCS:
    for _term in set(_d.tokens):
        _DF[_term] = _DF.get(_term, 0) + 1
_N = len(_DOCS)


def _bm25_score(query_terms: list[str], doc: _Doc) -> float:
    score = 0.0
    dl = len(doc.tokens)
    for term in query_terms:
        if term not in doc.tf:
            continue
        df = _DF.get(term, 0)
        idf = math.log(1 + (_N - df + 0.5) / (df + 0.5))
        tf = doc.tf[term]
        denom = tf + _BM25_K1 * (1 - _BM25_B + _BM25_B * dl / _AVGDL)
        score += idf * (tf * (_BM25_K1 + 1)) / denom
    return score


def _to_chunk(doc: _Doc, similarity: float, retriever: str,
              keyword_score: float = 0.0) -> Chunk:
    cid, pid, section, page, version, eff, text = doc.base
    return Chunk(cid, pid, section, page, version, eff, text,
                 similarity=similarity, keyword_score=keyword_score,
                 retrievers=(retriever,))


# --- The three functions that replace the stubs ------------------------------

def vector_search(query_embedding, k=retrieval.CANDIDATE_POOL, department=None):
    scored = [
        (_cosine(query_embedding, d.embedding), d)
        for d in _DOCS
        if department is None or d.dept == department
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [_to_chunk(d, sim, "dense") for sim, d in scored[:k]]


def keyword_search(query, k=retrieval.CANDIDATE_POOL, department=None):
    terms = _tok(query)
    scored = [
        (_bm25_score(terms, d), d)
        for d in _DOCS
        if department is None or d.dept == department
    ]
    scored = [(s, d) for s, d in scored if s > 0]   # only real term matches
    scored.sort(key=lambda x: x[0], reverse=True)
    # Carry the BM25 score so the relevance gate can apply config.MIN_BM25.
    return [_to_chunk(d, 0.0, "keyword", keyword_score=s) for s, d in scored[:k]]


# The char-n-gram fallback produces higher baseline cosines than a real semantic
# model, so the production floor (config.MIN_SIMILARITY = 0.35, tuned for bge-small)
# is too low for it. Re-calibrate when the fallback is active so off-topic chunks are
# correctly rejected. (No-op when real sentence-transformers embeddings are used.)
FALLBACK_MIN_SIMILARITY = 0.42


def activate() -> None:
    """Monkeypatch the local backend onto the retrieval module so the real pipeline
    runs against this in-memory store."""
    retrieval.embed_query = embed_query
    retrieval.vector_search = vector_search
    retrieval.keyword_search = keyword_search
    if not USING_REAL_EMBEDDINGS:
        from src import config
        config.MIN_SIMILARITY = FALLBACK_MIN_SIMILARITY
