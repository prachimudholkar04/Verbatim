"""Build the FAISS + BM25 retrieval indexes from parsed/chunked documents.

CLI: python -m src.retrieval.index --folder samples
"""

import argparse
import json
import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src import config
from src.ingest.chunk import chunk_pages
from src.ingest.parse import parse_pdf

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _embedding_prefix(chunk: dict) -> str:
    """Context prefix so the embedding knows which doc/section/clause a
    chunk's text came from, not just the text in isolation."""
    return f"[{chunk['doc_name']} | {chunk.get('section_title') or ''} | {chunk.get('clause') or ''}]"


def build_chunks(folder: Path) -> list[dict]:
    """Parse and chunk every PDF in `folder`, in a stable (sorted) order."""
    chunks: list[dict] = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        pages = parse_pdf(pdf_path)
        chunks.extend(chunk_pages(pages))
    return chunks


def save_chunks(chunks: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")


def build_faiss_index(chunks: list[dict]) -> faiss.Index:
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    # retrieval_text (not text) -- text may have a bare section heading
    # merged onto the front for citation purposes, which hurts embedding
    # relevance; retrieval_text is always the clause's own sentence.
    texts = [_embedding_prefix(chunk) + " " + chunk["retrieval_text"] for chunk in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def build_bm25_index(chunks: list[dict]) -> BM25Okapi:
    tokenized_corpus = [_tokenize(chunk["text"]) for chunk in chunks]
    return BM25Okapi(tokenized_corpus)


def main(folder: str) -> None:
    chunks = build_chunks(Path(folder))
    save_chunks(chunks, config.CHUNKS_PATH)

    faiss_index = build_faiss_index(chunks)
    config.FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))

    bm25_index = build_bm25_index(chunks)
    config.BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25_index, f)

    print(f"Indexed {len(chunks)} chunks from {folder!r}")
    print(f"  chunks -> {config.CHUNKS_PATH}")
    print(f"  faiss  -> {config.FAISS_INDEX_PATH}")
    print(f"  bm25   -> {config.BM25_INDEX_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="samples")
    args = parser.parse_args()
    main(args.folder)
