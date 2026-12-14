# Legal RAG – Project Instructions

## Purpose
A question-answering assistant over a solicitor's documents (contracts, case files). It answers ONLY from the documents and says "I couldn't find this in the provided documents" when the answer is not there. Never guess, never use outside legal knowledge.

## Non-negotiable rules
- NEVER read, print, commit or upload anything in `data/` or `vectorstore/` beyond what a task strictly needs. These hold confidential client material.
- NEVER commit `.env`, PDFs, or index files. Check `.gitignore` before every commit.
- Use dummy/public sample contracts (in `samples/`) for development and tests.
- Every answer the system produces must include verbatim quotes with document name, page and clause.
- Quotes must be programmatically verified against the source chunk before an answer is shown.
- If retrieval confidence is below the threshold in `config.py`, return the "not found" message without calling the LLM.

## Tech stack
- Python 3.11, virtualenv in `.venv`
- Parsing: PyMuPDF; OCR fallback with Tesseract (pytesseract) for scanned pages
- Chunking: clause/section-aware (split on headings like "12.", "12.3", "Schedule 2"), with metadata: doc_name, matter, page, clause, doc_type, date
- Retrieval: hybrid search = pgvector (or FAISS locally) embeddings + BM25 (rank_bm25), fused with reciprocal rank fusion, then a cross-encoder reranker (bge-reranker)
- Generation: LLM API returning strict JSON: {found, answer, quotes:[{text, doc_name, page, clause}]}
- Verification: rapidfuzz partial match of each quote against its cited chunk (threshold in config)
- UI: Streamlit (`app.py`)
- Evaluation: `eval/questions.json` includes answerable AND unanswerable questions; report correct answers, correct refusals, false answers

## Project structure
```
src/ingest/parse.py, chunk.py
src/retrieval/index.py, search.py
src/generation/prompt.py, answer.py, verify.py
src/config.py
eval/questions.json, run_eval.py
app.py
```

## Working style
- Build one module at a time; write pytest tests for each before moving on.
- Keep functions small and typed; docstrings on public functions.
- Config values (thresholds, model names, top_k) live in `src/config.py`, secrets in `.env`.
- Commit after each working step with a clear message.
