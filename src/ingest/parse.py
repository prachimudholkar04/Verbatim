"""Parse PDFs into per-page text, OCRing pages with little or no embedded text."""

import io
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

OCR_DPI = 300
OCR_MIN_CHARS = 50


def _ocr_page(page: pymupdf.Page) -> str:
    pix = page.get_pixmap(dpi=OCR_DPI)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(image)


def parse_pdf(path: str | Path) -> list[dict]:
    """Extract text page by page.

    Any page with fewer than OCR_MIN_CHARS characters of embedded text is
    assumed to be a scanned image and is OCR'd at OCR_DPI instead.

    Returns a list of {doc_name, page, text, ocr_used}, one entry per page,
    with page numbers starting at 1.
    """
    path = Path(path)
    doc = pymupdf.open(path)
    pages = []
    try:
        for i, page in enumerate(doc):
            text = page.get_text()
            ocr_used = len(text.strip()) < OCR_MIN_CHARS
            if ocr_used:
                text = _ocr_page(page)
            pages.append(
                {
                    "doc_name": path.name,
                    "page": i + 1,
                    "text": text,
                    "ocr_used": ocr_used,
                }
            )
    finally:
        doc.close()
    return pages
