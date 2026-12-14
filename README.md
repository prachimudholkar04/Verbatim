# Verbatim-Legal RAG

A question-answering assistant over a solicitor's documents (contracts, case files). It answers **only** from the documents it's given, and says "I couldn't find this in the provided documents" when the answer isn't there. It never guesses, never falls back on general legal knowledge, and never shows an answer whose quotes it couldn't verify against the source text.

> **The sample documents in `samples/` are entirely fictional** — invented parties, invented matters, invented figures — generated for development and testing. Nothing in this repo is a real client document.

## No-bluff design

Each of these exists specifically to stop the system from asserting something it can't back up:

- **Hybrid search** (`src/retrieval/search.py`): every query runs against both a FAISS vector index (`BAAI/bge-small-en-v1.5` embeddings, cosine similarity via `IndexFlatIP`) and a BM25 lexical index (`rank_bm25`) in parallel, each returning `config.TOP_K` (20) candidates. Neither signal alone is trusted — semantic search misses exact clause numbers and defined terms; lexical search misses paraphrases. The two ranked lists are merged with **Reciprocal Rank Fusion** (k=60), not a weighted score blend, so neither index can dominate just because its raw scores happen to be numerically larger.
- **Cross-encoder reranker**: the fused candidates are rescored by `BAAI/bge-reranker-base`, which reads the question and each candidate passage together (unlike the embedding model, which encodes them separately). Measured directly against `eval/run_retrieval_eval.py`: feeding the reranker `"{Section Title}: {chunk text}"` instead of bare chunk text raised recall@5 from 0.707→0.732 (micro) and 0.792→0.812 (macro) — kept as the default. Only the top `config.RERANK_TOP_N` (8) chunks go to the LLM.
- **Relevance threshold** (`config.RELEVANCE_THRESHOLD = 0.04`): if the top reranked chunk scores below this, the LLM is never called — the system returns "not found" directly. This is a cheap, coarse filter for obviously irrelevant questions, not a precision classifier: the answerable/unanswerable score distributions overlap well above this value. It exists to save a wasted API call on the clearest cases, not to be the system's main judgment of relevance.
- **Strict JSON prompt** (`src/generation/prompt.py`): the system prompt requires the model to answer only from the supplied excerpts, cite a verbatim quote with its `chunk_id` for every claim, use the exact string "I couldn't find this in the provided documents." when the excerpts don't answer the question, say explicitly what's missing on a partial answer, and correct the question if it contains a false premise (e.g. attributing a clause to the wrong document). The model returns `{"found", "answer", "quotes": [{"chunk_id", "text"}]}` — nothing else.
- **Quote verification** (`src/generation/verify.py`): the model's own claim that a quote is accurate is never trusted. Every quote is checked with `rapidfuzz.fuzz.partial_ratio` against the actual text of the chunk it cites (`chunk_id`), after normalising whitespace, curly quotes, and case, and must score ≥ `config.QUOTE_MATCH_THRESHOLD` (90). A quote citing a `chunk_id` that wasn't even in the excerpts shown to the model fails automatically. If **any** quote fails, or the model says `found: true` with zero quotes, the whole answer is discarded and replaced with the not-found message plus a `verification_failed` flag — the UI shows this as a withheld-answer warning, never as an answer.

## Architecture

```mermaid
flowchart TD
    A["PDFs in samples/"] --> B["parse.py<br/>PyMuPDF + Tesseract OCR fallback"]
    B --> C["chunk.py<br/>clause/section-aware chunking"]
    C --> D["chunks.jsonl"]

    subgraph IDX["index.py — python -m src.retrieval.index"]
        D --> E["FAISS IndexFlatIP<br/>bge-small-en-v1.5 embeddings"]
        D --> F["BM25 index<br/>rank_bm25"]
    end

    subgraph SEARCH["search.py"]
        E --> G["Reciprocal Rank Fusion<br/>k = 60"]
        F --> G
        G --> H["Cross-encoder rerank<br/>bge-reranker-base"]
    end

    subgraph GEN["answer.py"]
        H --> I{"top rerank score ≥<br/>RELEVANCE_THRESHOLD?"}
        I -- no --> J["not found<br/>(no LLM call)"]
        I -- yes --> K["Claude (claude-sonnet-5-5)<br/>strict JSON prompt"]
        K --> L["verify.py<br/>rapidfuzz quote check"]
        L -- any quote fails --> M["withheld<br/>verification_failed"]
        L -- all quotes pass --> N["verified answer + quotes"]
    end

    J --> O["app.py — Streamlit UI"]
    M --> O
    N --> O
```

## Setup

```bash
# OCR engine (system binary, not pip-installable)
brew install tesseract

# Python 3.12 virtualenv
brew install python@3.12   # if not already installed
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# Secrets
cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=sk-ant-...
```

## Running

**Build the index** (parses and chunks every PDF in a folder, embeds, and writes `vectorstore/chunks.jsonl` + `faiss.index` + `bm25.pkl`):

```bash
.venv/bin/python -m src.retrieval.index --folder samples
```

**Run the app**:

```bash
.venv/bin/streamlit run app.py
```

**Run the evals** (both read `eval/questions.json`, 30 questions — 24 answerable, 6 not):

```bash
.venv/bin/python -m eval.run_retrieval_eval   # retrieval-only: recall@N, no LLM calls
.venv/bin/python -m eval.run_answer_eval      # full pipeline: calls Claude for every question
```

## Latest eval results

**Retrieval** (`eval/run_retrieval_eval.py` — deterministic, no LLM involved):

| Metric | Value |
|---|---|
| Recall@8 (micro — hits / total expected sources) | 0.829 |
| Recall@8 (macro — mean of per-question recall) | 0.875 |

7 misses, all partial-credit on multi-source questions (clause not found, but at least one sibling clause was): lease guarantor clause (LR3), two employment-contract clauses (7.3, 9.3), an MSA schedule paragraph (Schedule 1 para 3), and two MSA clauses (5.1, 12.1).

**Answer pipeline** (`eval/run_answer_eval.py`, model `claude-sonnet-5-5`):

| Metric | Value |
|---|---|
| Unanswerable questions refused correctly | 5/6 |
| Answerable questions answered with verified quotes from an expected doc | 24/24 |
| Verification failures (any question) | 0/30 |

**This is not fully reproducible run-to-run**, and that's worth saying plainly rather than hiding it: `claude-sonnet-5-5` doesn't accept a `temperature` parameter at all (confirmed against the live API — the field doesn't exist on this model), so there's no way to pin sampling for determinism. Across repeated runs, the one question that has flipped is consistently the same one — "What rent is payable under the NDA?" (unanswerable, since no NDA document discusses rent). Sometimes the model refuses outright; sometimes it corrects the false premise by citing the real rent clause from the *Commercial Lease* instead and is scored as "answered" rather than "refused." Both behaviors are arguably reasonable for that question, but only one of them matches this eval's strict "refused = found: false" metric. In every run so far, **verification failures have stayed at 0/30** — the one metric this project treats as load-bearing (an unverified answer is never shown) hasn't wavered.
