"""Verify that every quote in a model answer is genuinely present in its
cited chunk, so an unverified answer is never shown to the user."""

import re

from rapidfuzz import fuzz

from src import config

NOT_FOUND_ANSWER = "I couldn't find this in the provided documents."

_CURLY_QUOTES = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"'}
)


def _normalize(text: str) -> str:
    text = text.translate(_CURLY_QUOTES)
    return re.sub(r"\s+", " ", text).strip().lower()


def _not_found(verification_failed: bool) -> dict:
    return {
        "found": False,
        "answer": NOT_FOUND_ANSWER,
        "quotes": [],
        "verification_failed": verification_failed,
    }


def verify_answer(parsed: dict, excerpts: list[dict]) -> dict:
    """Verify `parsed` (the model's {found, answer, quotes} JSON) against
    the chunks it was actually shown.

    - found=false passes through unchanged (nothing to verify).
    - found=true with no quotes, any quote citing a chunk_id not in
      `excerpts`, or any quote whose text doesn't fuzzy-match
      (rapidfuzz partial_ratio >= config.QUOTE_MATCH_THRESHOLD) its cited
      chunk's text after normalising whitespace/curly quotes/case -- all
      of these replace the whole answer with the not-found message and
      set verification_failed=True. One failing quote fails the answer.
    - Otherwise, each verified quote is enriched with doc_name, clause,
      page_start, and page_end from its cited chunk.
    """
    if not parsed.get("found", False):
        return {"found": False, "answer": NOT_FOUND_ANSWER, "quotes": [], "verification_failed": False}

    quotes = parsed.get("quotes") or []
    if not quotes:
        return _not_found(verification_failed=True)

    chunks_by_id = {c["chunk_id"]: c for c in excerpts}
    verified_quotes = []

    for quote in quotes:
        chunk = chunks_by_id.get(quote.get("chunk_id"))
        if chunk is None:
            return _not_found(verification_failed=True)

        score = fuzz.partial_ratio(_normalize(quote.get("text", "")), _normalize(chunk["text"]))
        if score < config.QUOTE_MATCH_THRESHOLD:
            return _not_found(verification_failed=True)

        verified_quotes.append(
            {
                "chunk_id": quote["chunk_id"],
                "text": quote["text"],
                "doc_name": chunk["doc_name"],
                "clause": chunk.get("clause"),
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
            }
        )

    return {
        "found": True,
        "answer": parsed.get("answer", ""),
        "quotes": verified_quotes,
        "verification_failed": False,
    }
