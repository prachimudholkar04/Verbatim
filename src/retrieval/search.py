"""Hybrid (FAISS + BM25) retrieval, fused with reciprocal rank fusion and
reranked with a cross-encoder."""

import json
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src import config

_TOKEN_RE = re.compile(r"\w+")
_RRF_K = 60

# BGE embedding models expect queries (not passages) to carry this
# instruction prefix for retrieval tasks -- passages were embedded
# without it in index.py.
_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class _Index:
    """Lazily-loaded, process-wide handle on the built indexes and models."""

    def __init__(self):
        self.chunks: list[dict] | None = None
        self.faiss_index: faiss.Index | None = None
        self.bm25_index: BM25Okapi | None = None
        self.embedding_model: SentenceTransformer | None = None
        self.reranker: CrossEncoder | None = None

    def load(self) -> None:
        if self.chunks is not None:
            return
        with open(config.CHUNKS_PATH, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.faiss_index = faiss.read_index(str(config.FAISS_INDEX_PATH))
        with open(config.BM25_INDEX_PATH, "rb") as f:
            self.bm25_index = pickle.load(f)
        self.embedding_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
        self.reranker = CrossEncoder(config.RERANKER_MODEL_NAME)


_index = _Index()


def ensure_loaded() -> None:
    """Load the index/models if not already loaded. Idempotent."""
    _index.load()


def get_chunks() -> list[dict]:
    """Return the loaded chunks (e.g. for a UI to list indexed doc names)."""
    ensure_loaded()
    return _index.chunks


def reset() -> None:
    """Drop the cached index/models so the next call reloads from disk --
    use after index.py has rebuilt the index files."""
    global _index
    _index = _Index()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _faiss_search(question: str, top_k: int) -> list[int]:
    query_embedding = _index.embedding_model.encode(
        [_QUERY_INSTRUCTION + question], normalize_embeddings=True
    )
    query_embedding = np.asarray(query_embedding, dtype="float32")
    _, indices = _index.faiss_index.search(query_embedding, top_k)
    return [int(i) for i in indices[0] if i != -1]


def _bm25_search(question: str, top_k: int) -> list[int]:
    scores = _index.bm25_index.get_scores(_tokenize(question))
    ranked = np.argsort(scores)[::-1][:top_k]
    return [int(i) for i in ranked]


def _reciprocal_rank_fusion(rank_lists: list[list[int]], k: int = _RRF_K) -> list[int]:
    fused_scores: dict[int, float] = {}
    for ranks in rank_lists:
        for rank, idx in enumerate(ranks):
            fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return [idx for idx, _ in sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)]


def _rerank_text(chunk: dict) -> str:
    """Reranker input text: retrieval_text, prefixed with its section
    title in Title Case when known (e.g. "Tenant Break Option: The Tenant
    may terminate..."). Measured against eval/run_retrieval_eval.py: this
    beat bare retrieval_text (recall@5 micro 0.732 vs 0.707, macro 0.812
    vs 0.792), so it's the one kept."""
    section_title = chunk.get("section_title")
    if not section_title:
        return chunk["retrieval_text"]
    return f"{section_title.title()}: {chunk['retrieval_text']}"


def search(question: str, doc_filter: str | list[str] | None = None) -> list[dict]:
    """Hybrid search over the indexed chunks.

    Retrieves config.TOP_K candidates from FAISS and config.TOP_K from
    BM25, fuses them with reciprocal rank fusion (k=60), optionally
    restricts to doc_filter (a single doc name or a list of doc names),
    and reranks the result with a cross-encoder.

    Returns up to config.RERANK_TOP_N chunks (each with an added
    "rerank_score" key), most relevant first. Does not apply
    config.RELEVANCE_THRESHOLD -- that's the caller's decision.
    """
    ensure_loaded()

    faiss_ranked = _faiss_search(question, config.TOP_K)
    bm25_ranked = _bm25_search(question, config.TOP_K)
    fused = _reciprocal_rank_fusion([faiss_ranked, bm25_ranked])

    candidates = [_index.chunks[i] for i in fused]
    if doc_filter is not None:
        allowed = {doc_filter} if isinstance(doc_filter, str) else set(doc_filter)
        candidates = [c for c in candidates if c["doc_name"] in allowed]
    if not candidates:
        return []

    pairs = [[question, _rerank_text(c)] for c in candidates]
    rerank_scores = _index.reranker.predict(pairs)

    scored = sorted(zip(candidates, rerank_scores), key=lambda cs: cs[1], reverse=True)

    results = []
    for chunk, score in scored[: config.RERANK_TOP_N]:
        result = dict(chunk)
        result["rerank_score"] = float(score)
        results.append(result)
    return results
