from pathlib import Path

import pytest

from src.ingest.parse import parse_pdf

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"

TEXT_PDFS = [
    "Attendance_Note_Harwell_Client_Meeting.pdf",
    "Commercial_Lease_Unit4_Kingsway_Trade_Park.pdf",
    "Employment_Contract_Jordan_Ellis_Harwell.pdf",
    "Master_Services_Agreement_Northbridge_Harwell.pdf",
    "Mutual_NDA_Quillon_Brightway.pdf",
]


@pytest.mark.parametrize("filename", TEXT_PDFS)
def test_text_pdfs_do_not_trigger_ocr(filename):
    pages = parse_pdf(SAMPLES_DIR / filename)
    assert all(not p["ocr_used"] for p in pages)
    assert all(len(p["text"].strip()) > 0 for p in pages)


def test_page_numbers_and_doc_name_are_correct():
    pages = parse_pdf(SAMPLES_DIR / "Employment_Contract_Jordan_Ellis_Harwell.pdf")
    assert [p["page"] for p in pages] == [1, 2]
    assert all(
        p["doc_name"] == "Employment_Contract_Jordan_Ellis_Harwell.pdf" for p in pages
    )


def test_scanned_pdf_is_ocrd():
    pages = parse_pdf(SAMPLES_DIR / "Letter_of_Claim_Harwell_v_Northbridge_SCANNED.pdf")
    assert all(p["ocr_used"] for p in pages)
    # OCR should recover readable text, not leave the page blank.
    assert len(pages[0]["text"].strip()) > 50
    assert "claim" in pages[0]["text"].lower()
