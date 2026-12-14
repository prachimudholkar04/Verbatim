"""Clause/section-aware chunking of parsed PDF pages."""

import re

_BOILERPLATE_FREQUENCY_THRESHOLD = 0.6
# Small fallback kept regardless of frequency: a lone page-number line
# should never survive into a chunk even on a document too short for the
# frequency check above to kick in reliably.
_LONE_PAGE_NUMBER_RE = re.compile(r"^Page\s+\d+$", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")

# Recognised heading styles, checked in priority order per line:
_SCHEDULE_RE = re.compile(r"^SCHEDULE\s+(\d+[A-Z]?)\b\s*[-–—:]?\s*(.*)$")
_LR_CLAUSE_RE = re.compile(r"^(LR\d+)\.\s*(.*)$")
_SUBCLAUSE_RE = re.compile(r"^(\d+(?:\.\d+){1,3})\s+(.*)$")
_TOP_LEVEL_RE = re.compile(r"^(\d+)\.\s+(.*)$")
# A bare heading line: no lowercase letters anywhere, reasonably short.
_BARE_HEADING_RE = re.compile(r"^[^a-z]{2,80}$")
# Common corporate-name suffixes that can land alone on a wrapped line and
# must never be mistaken for a section heading.
_CORPORATE_SUFFIX_RE = re.compile(r"^(LIMITED|PLC|LLP|LLC|LTD|INC|CORP)\.?$")
# Signature / execution block lines go in their own "Execution" chunk
# rather than being swept into whatever clause happened to be open last.
_SIGNATURE_RE = re.compile(
    r"^(Signed by|Signed as a deed|Executed as a deed|Yours faithfully|Note prepared by)\b"
)


def _normalize(line: str) -> str:
    """Collapse digit runs so e.g. "Page 3" and "Page 12" are the same key."""
    return _DIGITS_RE.sub("#", line)


def _detect_boilerplate_norms(pages: list[dict], threshold: float = _BOILERPLATE_FREQUENCY_THRESHOLD) -> set[str]:
    """Find normalised lines (e.g. running headers/footers) that recur on
    at least `threshold` of the document's pages, so they can be stripped
    without hard-coding any document-specific wording."""
    page_count = len(pages)
    if page_count == 0:
        return set()
    counts: dict[str, int] = {}
    for page_dict in pages:
        seen_on_this_page = set()
        for raw_line in page_dict["text"].splitlines():
            line = raw_line.strip()
            if line:
                seen_on_this_page.add(_normalize(line))
        for norm in seen_on_this_page:
            counts[norm] = counts.get(norm, 0) + 1
    return {norm for norm, count in counts.items() if count / page_count >= threshold}


def _is_boilerplate(line: str, boilerplate_norms: set[str]) -> bool:
    if _LONE_PAGE_NUMBER_RE.match(line):
        return True
    return _normalize(line) in boilerplate_norms


def _is_bare_heading(line: str) -> bool:
    if not _BARE_HEADING_RE.match(line):
        return False
    if _CORPORATE_SUFFIX_RE.match(line):
        return False
    # Reject wrapped numeric/reference fragments (dates, money, matter
    # numbers like "2025." or "HAR/0412-7") that happen to contain no
    # lowercase letters but aren't real headings.
    if "/" in line or not re.search(r"[A-Z]{2,}", line):
        return False
    return True


class _OpenClause:
    __slots__ = ("clause", "section_title", "page_start", "page_end", "parts")

    def __init__(self, clause, section_title, page):
        self.clause = clause
        self.section_title = section_title
        self.page_start = page
        self.page_end = page
        self.parts: list[str] = []

    def add(self, text: str, page: int) -> None:
        self.parts.append(text)
        self.page_end = page

    def text(self) -> str:
        return " ".join(" ".join(self.parts).split())


def chunk_pages(pages: list[dict]) -> list[dict]:
    """Split a document's parsed pages into clause-aware chunks.

    Headings recognised: top-level numbered sections ("5."), multi-level
    sub-clauses ("5.3", "12.2.1"), "SCHEDULE N - Title", and prescribed
    "LRn." clauses. A clause's text is never split across the regex that
    detects the *next* clause boundary, so each clause stays whole even
    when it wraps across lines or pages.

    Clauses found inside a schedule carry the schedule in their clause id
    (e.g. "Schedule 3, para 1") so paragraph "1" in Schedule 1 can never be
    confused with paragraph "1" in Schedule 2, or with a main-body clause
    "1".

    Running headers/footers (e.g. a document watermark repeated on every
    page) are detected generically: any line whose digit-normalised form
    recurs on >= 60% of the document's pages is dropped, plus a small
    fallback that always drops a lone "Page N" line. Page numbers are not
    lost -- they live in each chunk's page_start/page_end instead.

    A bare top-level heading line with no body text before its first
    sub-clause (e.g. "1. DEFINITIONS" immediately followed by "1.1 ...")
    is a pure heading echo -- it is merged into the neighbouring real
    chunk rather than kept as a near-empty chunk of its own. The merge
    only affects "text" (used for citation/display); "retrieval_text"
    always holds the clause's own sentence with no heading echo prepended,
    since embedding/reranking on a passage led by a bare section-title
    fragment (e.g. "CHARGES AND PAYMENT ...") measurably hurts cross-
    encoder relevance scoring.

    Signature/execution lines (e.g. "Signed by ...", "Executed as a deed
    by ...", "Yours faithfully", "Note prepared by ...") are collected into
    their own chunk with clause="Execution" and section_title="Signatures",
    rather than being swept into whichever real clause happened to be open
    when the signature block starts.

    Returns a list of
    {chunk_id, doc_name, page_start, page_end, clause, section_title, text,
    retrieval_text}.
    """
    if not pages:
        return []
    doc_name = pages[0]["doc_name"]
    boilerplate_norms = _detect_boilerplate_norms(pages)

    section_title: str | None = None
    in_schedule = False
    schedule_number: str | None = None
    open_clause: _OpenClause | None = None
    raw_chunks: list[dict] = []

    def flush():
        nonlocal open_clause
        if open_clause is not None:
            text = open_clause.text()
            if text:
                raw_chunks.append(
                    {
                        "doc_name": doc_name,
                        "page_start": open_clause.page_start,
                        "page_end": open_clause.page_end,
                        "clause": open_clause.clause,
                        "section_title": open_clause.section_title,
                        "text": text,
                        # The clause's own text, never including a merged-in
                        # heading echo. Retrieval (embedding/reranking) uses
                        # this; "text" (used for citation/display) may have
                        # a heading echo prepended by the merge below.
                        "retrieval_text": text,
                    }
                )
            open_clause = None

    for page_dict in pages:
        page_num = page_dict["page"]
        for raw_line in page_dict["text"].splitlines():
            line = raw_line.strip()
            if not line or _is_boilerplate(line, boilerplate_norms):
                continue

            if _SIGNATURE_RE.match(line):
                if open_clause is not None and open_clause.clause == "Execution":
                    open_clause.add(line, page_num)
                else:
                    flush()
                    open_clause = _OpenClause("Execution", "Signatures", page_num)
                    open_clause.add(line, page_num)
                continue

            m = _SCHEDULE_RE.match(line)
            if m:
                flush()
                number, title = m.groups()
                schedule_number = number
                section_title = f"SCHEDULE {number}" + (f" - {title}" if title else "")
                in_schedule = True
                continue

            m = _LR_CLAUSE_RE.match(line)
            if m:
                flush()
                clause, rest = m.groups()
                open_clause = _OpenClause(clause, section_title, page_num)
                if rest:
                    open_clause.add(rest, page_num)
                continue

            m = _SUBCLAUSE_RE.match(line)
            if m:
                flush()
                clause, rest = m.groups()
                if in_schedule:
                    clause = f"Schedule {schedule_number}, para {clause}"
                open_clause = _OpenClause(clause, section_title, page_num)
                if rest:
                    open_clause.add(rest, page_num)
                continue

            m = _TOP_LEVEL_RE.match(line)
            if m:
                flush()
                clause, rest = m.groups()
                if in_schedule:
                    clause = f"Schedule {schedule_number}, para {clause}"
                else:
                    section_title = rest
                open_clause = _OpenClause(clause, section_title, page_num)
                if rest:
                    open_clause.add(rest, page_num)
                continue

            if _is_bare_heading(line):
                flush()
                section_title = line
                in_schedule = False
                schedule_number = None
                continue

            # Continuation of the currently open clause (or of a
            # non-numbered preamble block, e.g. "PARTIES" recitals).
            if open_clause is None:
                open_clause = _OpenClause(None, section_title, page_num)
            open_clause.add(line, page_num)

    flush()

    return _merge_heading_echoes(raw_chunks)


def _merge_heading_echoes(chunks: list[dict]) -> list[dict]:
    """Fold bare top-level heading chunks (text identical to section_title)
    into the neighbouring chunk so they never appear as standalone near-empty
    chunks."""
    result: list[dict] = []
    i, n = 0, len(chunks)
    while i < n:
        chunk = chunks[i]
        is_echo = (
            chunk["clause"] is not None
            and re.fullmatch(r"\d+", chunk["clause"])
            and chunk["text"].strip() == (chunk["section_title"] or "").strip()
        )
        if is_echo:
            if i + 1 < n:
                merged = dict(chunks[i + 1])
                merged["text"] = chunk["text"] + " " + merged["text"]
                merged["page_start"] = min(chunk["page_start"], merged["page_start"])
                merged["page_end"] = max(chunk["page_end"], merged["page_end"])
                result.append(merged)
                i += 2
                continue
            if result:
                result[-1]["text"] = result[-1]["text"] + " " + chunk["text"]
                result[-1]["page_end"] = max(result[-1]["page_end"], chunk["page_end"])
                i += 1
                continue
        result.append(chunk)
        i += 1

    for idx, chunk in enumerate(result, start=1):
        chunk["chunk_id"] = f"{chunk['doc_name']}::{idx:04d}"
    return result
