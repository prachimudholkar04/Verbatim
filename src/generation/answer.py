"""Answer a question from the indexed documents, with quote verification."""

import json

import anthropic
from dotenv import load_dotenv

from src import config
from src.generation.prompt import SYSTEM_PROMPT, build_user_message
from src.generation.verify import NOT_FOUND_ANSWER, verify_answer
from src.retrieval.search import search

load_dotenv()

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        # Zero-arg constructor resolves ANTHROPIC_API_KEY from the
        # environment -- load_dotenv() above puts it there from .env.
        _client = anthropic.Anthropic()
    return _client


def _not_found(reason: str, excerpts: list[dict]) -> dict:
    return {
        "found": False,
        "answer": NOT_FOUND_ANSWER,
        "quotes": [],
        "verification_failed": False,
        "reason": reason,
        "excerpts": excerpts,
    }


def _call_claude(question: str, chunks: list[dict]) -> str:
    client = _get_client()
    # No temperature param: claude-sonnet-5 rejects non-default
    # temperature/top_p/top_k with a 400, so "temperature 0" isn't
    # possible on this model -- omitted rather than passed as 0.
    message = client.messages.create(
        model=config.MODEL_NAME,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_user_message(question, chunks)}],
    )
    return next(block.text for block in message.content if block.type == "text")


def _parse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def answer(question: str, doc_filter: str | list[str] | None = None) -> dict:
    """Answer `question` from the indexed documents.

    Retrieves candidates via src.retrieval.search.search(); if the top
    rerank score is below config.RELEVANCE_THRESHOLD, returns the
    not-found result without calling the LLM. Otherwise calls Claude and
    parses strict JSON, retrying the call once if the response isn't
    valid JSON. The parsed result is always passed through
    verify.verify_answer() before being returned -- an unverified answer
    is never returned.

    The returned dict always carries an "excerpts" key: the chunks
    search() retrieved (and, when the LLM was called, the exact chunks
    sent to it) -- for UI transparency into what the model actually saw.
    """
    results = search(question, doc_filter=doc_filter)
    if not results or results[0]["rerank_score"] < config.RELEVANCE_THRESHOLD:
        return _not_found("below_relevance_threshold", results)

    parsed = _parse_json(_call_claude(question, results))
    if parsed is None:
        parsed = _parse_json(_call_claude(question, results))
    if parsed is None:
        return _not_found("invalid_json_from_model", results)

    verified = verify_answer(parsed, results)
    verified["excerpts"] = results
    return verified
