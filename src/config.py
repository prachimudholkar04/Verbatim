"""Central configuration for thresholds, model names, and storage paths."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Chunk / index storage paths
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.jsonl"
FAISS_INDEX_PATH = VECTORSTORE_DIR / "faiss.index"
BM25_INDEX_PATH = VECTORSTORE_DIR / "bm25.pkl"

# Retrieval
TOP_K = 20
RERANK_TOP_N = 8
# Set just below the lowest top rerank score observed among answerable
# questions in eval/run_retrieval_eval.py (0.0475). This is only a cheap,
# coarse filter to skip the LLM call for obviously irrelevant questions --
# it is not a precision relevance classifier, and the answerable/
# unanswerable score distributions overlap a lot below it. The real
# correctness gate is downstream: the LLM's own groundedness plus
# rapidfuzz quote verification against the cited chunk.
RELEVANCE_THRESHOLD = 0.04
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

# Quote verification (rapidfuzz partial-ratio score, 0-100)
QUOTE_MATCH_THRESHOLD = 90

# Generation
MODEL_NAME = "claude-sonnet-5-5"
