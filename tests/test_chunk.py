from pathlib import Path

from src.ingest.chunk import _detect_boilerplate_norms, chunk_pages
from src.ingest.parse import parse_pdf

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"

ALL_PDFS = [
    "Attendance_Note_Harwell_Client_Meeting.pdf",
    "Commercial_Lease_Unit4_Kingsway_Trade_Park.pdf",
    "Employment_Contract_Jordan_Ellis_Harwell.pdf",
    "Letter_of_Claim_Harwell_v_Northbridge_SCANNED.pdf",
    "Master_Services_Agreement_Northbridge_Harwell.pdf",
    "Mutual_NDA_Quillon_Brightway.pdf",
]


def _chunks_for(filename):
    pages = parse_pdf(SAMPLES_DIR / filename)
    return chunk_pages(pages)


def test_every_chunk_has_required_fields():
    chunks = _chunks_for("Mutual_NDA_Quillon_Brightway.pdf")
    assert chunks
    for c in chunks:
        assert set(c.keys()) == {
            "doc_name",
            "page_start",
            "page_end",
            "clause",
            "section_title",
            "text",
            "retrieval_text",
            "chunk_id",
        }
        assert c["text"].strip()
        assert c["doc_name"] == "Mutual_NDA_Quillon_Brightway.pdf"
        assert isinstance(c["page_start"], int)
        assert isinstance(c["page_end"], int)
        assert c["page_start"] <= c["page_end"]


def test_chunk_ids_are_unique_and_sequential():
    chunks = _chunks_for("Master_Services_Agreement_Northbridge_Harwell.pdf")
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "Master_Services_Agreement_Northbridge_Harwell.pdf::0001"


def test_numbered_clauses_are_detected_in_order():
    chunks = _chunks_for("Employment_Contract_Jordan_Ellis_Harwell.pdf")
    clauses = [c["clause"] for c in chunks if c["clause"]]
    assert clauses == [
        "1.1", "1.2", "2.1", "3.1", "4.1", "4.2", "4.3", "4.4",
        "5.1", "5.2", "6.1", "6.2", "7.1", "7.2", "7.3",
        "8.1", "9.1", "9.2", "9.3", "10.1", "11.1", "Execution",
    ]


def test_schedule_headings_are_captured():
    chunks = _chunks_for("Master_Services_Agreement_Northbridge_Harwell.pdf")
    schedule_titles = {
        c["section_title"]
        for c in chunks
        if c["section_title"] and c["section_title"].startswith("SCHEDULE")
    }
    assert schedule_titles == {
        "SCHEDULE 1 - THE SERVICES",
        "SCHEDULE 2 - CHARGES",
        "SCHEDULE 3 - SERVICE LEVELS AND SERVICE CREDITS",
    }


def test_lr_prescribed_clauses_are_captured():
    chunks = _chunks_for("Commercial_Lease_Unit4_Kingsway_Trade_Park.pdf")
    lr_clauses = [c["clause"] for c in chunks if c["clause"] and c["clause"].startswith("LR")]
    assert lr_clauses == ["LR1", "LR2", "LR3", "LR4"]


def test_no_bare_heading_echo_chunks_survive():
    # A chunk whose entire text is just its own top-level section title
    # (e.g. a bare "1. DEFINITIONS" heading with no body before "1.1")
    # must never appear standalone -- it should have been merged.
    for filename in ALL_PDFS:
        for c in _chunks_for(filename):
            if c["clause"] and c["clause"].isdigit():
                assert c["text"].strip() != (c["section_title"] or "").strip()


def test_retrieval_text_excludes_merged_heading_echo():
    # "text" (citation/display) may have a bare section heading merged
    # onto the front (e.g. clause 5.1 starts "CHARGES AND PAYMENT ..."),
    # but "retrieval_text" (embedding/reranking) must hold only the
    # clause's own sentence -- a leading heading fragment measurably
    # hurts cross-encoder relevance scoring.
    chunks = _chunks_for("Master_Services_Agreement_Northbridge_Harwell.pdf")
    by_clause = {c["clause"]: c for c in chunks}

    c = by_clause["5.1"]
    assert c["text"].startswith("CHARGES AND PAYMENT ")
    assert not c["retrieval_text"].startswith("CHARGES AND PAYMENT")
    assert c["retrieval_text"].startswith("In consideration of the Services")

    # For a chunk that was never part of a merge, the two fields match.
    c = by_clause["5.2"]
    assert c["text"] == c["retrieval_text"]


def test_clause_numbers_are_not_duplicated_within_a_section():
    # Each clause boundary is only ever opened once within its own section
    # (clause "1" can legitimately recur across different schedules, but
    # never twice under the same section_title) -- a real clause should
    # never be split into two separate chunks.
    for filename in ALL_PDFS:
        keys = [
            (c["section_title"], c["clause"])
            for c in _chunks_for(filename)
            if c["clause"]
        ]
        assert len(keys) == len(set(keys)), filename


def test_empty_pages_produce_no_chunks():
    assert chunk_pages([]) == []


def test_scanned_letter_is_chunked_from_ocr_text():
    chunks = _chunks_for("Letter_of_Claim_Harwell_v_Northbridge_SCANNED.pdf")
    assert chunks
    assert any(c["clause"] for c in chunks)


# --- Fix 1: generic (non-hard-coded) boilerplate detection ---------------


def test_generic_boilerplate_detection_strips_repeated_footer_without_hardcoding():
    # A synthetic footer/watermark with no digits must be detected purely
    # by recurring on >=60% of pages -- there is no hard-coded string match
    # for it anywhere in chunk.py.
    pages = [
        {
            "doc_name": "x.pdf",
            "page": 1,
            "text": "ACME WATERMARK - CONFIDENTIAL\nPage 1\n1. FOO\n1.1 Real content one.",
            "ocr_used": False,
        },
        {
            "doc_name": "x.pdf",
            "page": 2,
            "text": "ACME WATERMARK - CONFIDENTIAL\nPage 2\n1.2 Real content two.",
            "ocr_used": False,
        },
    ]
    norms = _detect_boilerplate_norms(pages)
    assert "ACME WATERMARK - CONFIDENTIAL" in norms
    assert "Page #" in norms

    chunks = chunk_pages(pages)
    assert chunks
    for c in chunks:
        assert "ACME WATERMARK" not in c["text"]
        assert "Page 1" not in c["text"] and "Page 2" not in c["text"]


def test_lone_page_number_is_stripped_even_below_frequency_threshold():
    # A "Page N" line on only 1 of 3 pages is below the 60% threshold, so
    # it must be caught by the small standalone fallback instead.
    pages = [
        {"doc_name": "x.pdf", "page": 1, "text": "1. FOO\n1.1 Real content one.", "ocr_used": False},
        {"doc_name": "x.pdf", "page": 2, "text": "Page 2\n1.2 Real content two.", "ocr_used": False},
        {"doc_name": "x.pdf", "page": 3, "text": "1.3 Real content three.", "ocr_used": False},
    ]
    chunks = chunk_pages(pages)
    for c in chunks:
        assert "Page 2" not in c["text"]


# --- Fix 2: schedule-scoped clause ids ------------------------------------


def test_schedule_clause_ids_are_scoped_to_their_schedule():
    chunks = _chunks_for("Master_Services_Agreement_Northbridge_Harwell.pdf")
    schedule_clauses = [
        c["clause"] for c in chunks if c["clause"] and c["clause"].startswith("Schedule")
    ]
    assert schedule_clauses == [
        "Schedule 1, para 1", "Schedule 1, para 2", "Schedule 1, para 3", "Schedule 1, para 4",
        "Schedule 2, para 1", "Schedule 2, para 2", "Schedule 2, para 3",
        "Schedule 3, para 1", "Schedule 3, para 2", "Schedule 3, para 3",
    ]
    # None of them collide with a bare main-body clause id anymore.
    assert not any(c["clause"] and c["clause"].isdigit() for c in chunks)


# --- Fix 3: page_start/page_end -------------------------------------------


def test_clause_spanning_a_page_break_records_both_pages():
    chunks = _chunks_for("Master_Services_Agreement_Northbridge_Harwell.pdf")
    by_clause = {c["clause"]: c for c in chunks}
    # The bare "9. INSURANCE" heading (page 2, no body of its own) is
    # merged into "9.1" (page 3) -- the merged chunk must span both.
    c = by_clause["9.1"]
    assert c["page_start"] == 2
    assert c["page_end"] == 3


# --- Fix 4: signature/execution lines get their own chunk ----------------


def test_signature_lines_are_split_into_their_own_execution_chunk():
    for filename in ALL_PDFS:
        chunks = _chunks_for(filename)
        execution_chunks = [c for c in chunks if c["clause"] == "Execution"]
        # Every sample document ends with exactly one signature block, so
        # all of its lines must be collected into a single chunk.
        assert len(execution_chunks) == 1, filename
        c = execution_chunks[0]
        assert c["section_title"] == "Signatures"
        # None of the real substantive clauses should have had a
        # signature line swept into their text.
        for other in chunks:
            if other is not c:
                assert "Signed by" not in other["text"]
                assert "Executed as a deed" not in other["text"]
                assert "Yours faithfully" not in other["text"]
                assert "Note prepared by" not in other["text"]


def test_execution_chunk_collects_multiple_signature_lines():
    chunks = _chunks_for("Master_Services_Agreement_Northbridge_Harwell.pdf")
    execution = next(c for c in chunks if c["clause"] == "Execution")
    assert "Signed by Amelia Thorne" in execution["text"]
    assert "Signed by Rupert Vance" in execution["text"]
