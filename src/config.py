"""Central configuration for thresholds, model names, and storage paths."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Chunk / index storage paths
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
CHUNKS_PATH = VECTORSTORE_DIR / "chunks.jsonl"
FAISS_INDEX_PATH = VECTORSTORE_DIR / "faiss.index"

# Retrieval
TOP_K = 20
RERANK_TOP_N = 5
RELEVANCE_THRESHOLD = 0.5

# Quote verification (rapidfuzz partial-ratio score, 0-100)
QUOTE_MATCH_THRESHOLD = 90

# Generation
MODEL_NAME = "claude-sonnet-5"
