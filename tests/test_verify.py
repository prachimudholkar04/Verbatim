from src.generation.verify import verify_answer

NOT_FOUND = "I couldn't find this in the provided documents."

SAMPLE_CHUNK = {
    "chunk_id": "doc.pdf::0001",
    "doc_name": "doc.pdf",
    "clause": "5.1",
    "page_start": 2,
    "page_end": 2,
    "text": "The Supplier shall invoice the Customer monthly in advance.",
}

EXCERPTS = [SAMPLE_CHUNK]


def test_not_found_passes_through_unchanged():
    result = verify_answer({"found": False, "answer": "irrelevant", "quotes": []}, EXCERPTS)
    assert result == {"found": False, "answer": NOT_FOUND, "quotes": [], "verification_failed": False}


def test_found_with_no_quotes_fails_verification():
    result = verify_answer({"found": True, "answer": "Some claim.", "quotes": []}, EXCERPTS)
    assert result["found"] is False
    assert result["answer"] == NOT_FOUND
    assert result["quotes"] == []
    assert result["verification_failed"] is True


def test_quote_citing_unknown_chunk_id_fails():
    parsed = {
        "found": True,
        "answer": "Some claim.",
        "quotes": [{"chunk_id": "nonexistent::0099", "text": "anything"}],
    }
    result = verify_answer(parsed, EXCERPTS)
    assert result["found"] is False
    assert result["verification_failed"] is True


def test_quote_text_not_matching_chunk_fails():
    parsed = {
        "found": True,
        "answer": "Some claim.",
        "quotes": [
            {
                "chunk_id": "doc.pdf::0001",
                "text": "This sentence does not appear anywhere in the cited chunk.",
            }
        ],
    }
    result = verify_answer(parsed, EXCERPTS)
    assert result["found"] is False
    assert result["verification_failed"] is True


def test_valid_quote_passes_and_is_enriched():
    parsed = {
        "found": True,
        "answer": "The Supplier must invoice monthly in advance.",
        "quotes": [
            {
                "chunk_id": "doc.pdf::0001",
                "text": "The Supplier shall invoice the Customer monthly in advance.",
            }
        ],
    }
    result = verify_answer(parsed, EXCERPTS)
    assert result["found"] is True
    assert result["verification_failed"] is False
    assert result["answer"] == parsed["answer"]
    (quote,) = result["quotes"]
    assert quote["chunk_id"] == "doc.pdf::0001"
    assert quote["text"] == "The Supplier shall invoice the Customer monthly in advance."
    assert quote["doc_name"] == "doc.pdf"
    assert quote["clause"] == "5.1"
    assert quote["page_start"] == 2
    assert quote["page_end"] == 2


def test_normalization_tolerates_curly_quotes_case_and_whitespace():
    chunk = dict(SAMPLE_CHUNK, text='The Supplier shall provide the "Services" promptly.')
    parsed = {
        "found": True,
        "answer": "claim",
        "quotes": [
            {
                "chunk_id": chunk["chunk_id"],
                "text": "the supplier shall   provide the “Services” promptly.",
            }
        ],
    }
    result = verify_answer(parsed, [chunk])
    assert result["found"] is True
    assert result["verification_failed"] is False


def test_any_failing_quote_fails_the_whole_answer():
    parsed = {
        "found": True,
        "answer": "claim",
        "quotes": [
            {
                "chunk_id": "doc.pdf::0001",
                "text": "The Supplier shall invoice the Customer monthly in advance.",
            },
            {"chunk_id": "doc.pdf::0001", "text": "Completely unrelated nonsense text."},
        ],
    }
    result = verify_answer(parsed, EXCERPTS)
    assert result["found"] is False
    assert result["verification_failed"] is True


def test_missing_quotes_key_treated_as_no_quotes():
    result = verify_answer({"found": True, "answer": "claim"}, EXCERPTS)
    assert result["found"] is False
    assert result["verification_failed"] is True
