"""Streamlit UI for the Legal RAG assistant."""

import os
from datetime import datetime
from html import escape

import streamlit as st

from src import config
from src.generation.answer import answer
from src.generation.prompt import format_excerpt
from src.retrieval import index as index_module
from src.retrieval import search as search_module

FIRM_NAME = "[Firm name]"

_DOC_TYPE_KEYWORDS = [
    ("agreement", "Agreement"),
    ("lease", "Lease"),
    ("contract", "Contract"),
    ("nda", "NDA"),
    ("letter", "Letter"),
    ("note", "Attendance Note"),
]

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,400;0,600;0,700;1,400;1,500&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --navy: #13233D;
    --gold: #C9A961;
    --ink: #1B1B1F;
    --card-border: #D9D2C3;
    --parchment: #FBF8F1;
    --verified-bg: #E6F0EC;
    --verified-text: #1F5C4C;
    --slate: #5A6B85;
    --amber: #A5652A;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    visibility: hidden;
    height: 0;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.lrag-header {
    background-color: var(--navy);
    border-bottom: 3px solid var(--gold);
    border-radius: 6px 6px 0 0;
    padding: 1.1rem 1.5rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: baseline;
    gap: 1rem;
}
.lrag-header .firm {
    font-family: 'Source Serif 4', serif;
    font-size: 1.5rem;
    font-weight: 600;
    color: #FFFFFF;
}
.lrag-header .tagline {
    font-family: 'Inter', sans-serif;
    font-variant: small-caps;
    letter-spacing: 0.12em;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--gold);
}

.lrag-answer-card {
    background: #FFFFFF;
    border: 1px solid var(--card-border);
    border-top: 4px solid var(--navy);
    border-radius: 6px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.lrag-answer-card .answer-text {
    font-family: 'Source Serif 4', serif;
    font-size: 18px;
    line-height: 1.6;
    color: var(--ink);
    white-space: pre-wrap;
    margin-bottom: 0.9rem;
}
.lrag-badge-verified {
    display: inline-block;
    background: var(--verified-bg);
    color: var(--verified-text);
    font-family: 'Inter', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
}

.lrag-quote-card {
    background: var(--parchment);
    border: 1px solid var(--card-border);
    border-radius: 6px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.lrag-quote-card blockquote {
    font-family: 'Source Serif 4', serif;
    font-style: italic;
    font-size: 17px;
    color: var(--ink);
    margin: 0 0 0.6rem 0;
    line-height: 1.55;
}
.lrag-quote-caption {
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    color: var(--slate);
}

.lrag-state-card {
    background: #FFFFFF;
    border: 1px solid var(--card-border);
    border-radius: 6px;
    padding: 1rem 1.25rem;
    margin-bottom: 1rem;
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
}
.lrag-state-card.notfound { border-top: 4px solid var(--slate); }
.lrag-state-card.withheld { border-top: 4px solid var(--amber); }
.lrag-state-card .icon { font-size: 1.3rem; line-height: 1.3; }
.lrag-state-card .message {
    font-family: 'Inter', sans-serif;
    font-size: 0.95rem;
    color: var(--ink);
}

.lrag-sidebar-card-title {
    font-family: 'Source Serif 4', serif;
    font-weight: 600;
    font-size: 1.05rem;
    color: var(--navy);
    margin-bottom: 0.4rem;
}
.lrag-doc-meta {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    color: var(--slate);
    margin: -0.5rem 0 0.6rem 1.9rem;
}
.lrag-index-meta {
    font-family: 'Inter', sans-serif;
    font-size: 0.88rem;
    color: var(--ink);
    margin-bottom: 0.3rem;
}

.lrag-footer {
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    color: var(--slate);
    text-align: center;
    padding-top: 0.75rem;
    border-top: 1px solid var(--card-border);
    margin-top: 2rem;
}
</style>
"""


def inject_global_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header(firm_name: str) -> None:
    st.markdown(
        f"""<div class="lrag-header">
            <span class="firm">{escape(firm_name)}</span>
            <span class="tagline">Document Q&A</span>
        </div>""",
        unsafe_allow_html=True,
    )


def doc_type_label(doc_name: str) -> str:
    # Exact-token match, not substring -- "nda" is a substring of
    # "attendance" and a naive `in` check misclassifies it as an NDA.
    tokens = doc_name.lower().rsplit(".", 1)[0].split("_")
    for keyword, label in _DOC_TYPE_KEYWORDS:
        if keyword in tokens:
            return label
    return "Document"


def display_name(doc_name: str) -> str:
    return doc_name.rsplit(".", 1)[0].replace("_", " ")


def format_pages(page_start: int, page_end: int) -> str:
    return f"Page {page_start}" if page_start == page_end else f"Pages {page_start}-{page_end}"


def render_answer_card(answer_text: str, quote_count: int) -> None:
    plural = "" if quote_count == 1 else "s"
    st.markdown(
        f"""<div class="lrag-answer-card">
            <div class="answer-text">{escape(answer_text)}</div>
            <span class="lrag-badge-verified">All {quote_count} quote{plural} verified against the source text</span>
        </div>""",
        unsafe_allow_html=True,
    )


def render_quote_card(quote: dict) -> None:
    pages = format_pages(quote["page_start"], quote["page_end"])
    clause = quote.get("clause") or "-"
    st.markdown(
        f"""<div class="lrag-quote-card">
            <blockquote>&ldquo;{escape(quote['text'])}&rdquo;</blockquote>
            <div class="lrag-quote-caption"><strong>{escape(quote['doc_name'])}</strong> &middot; Clause {escape(str(clause))} &middot; {pages}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def render_state_card(kind: str, icon: str, message: str) -> None:
    st.markdown(
        f"""<div class="lrag-state-card {kind}">
            <span class="icon">{icon}</span>
            <span class="message">{escape(message)}</span>
        </div>""",
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        '<div class="lrag-footer">Research aid only. Always check answers against the '
        "source documents. Not legal advice.</div>",
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="Legal Document Q&A", page_icon="⚖️", layout="wide")
inject_global_styles()
render_header(FIRM_NAME)


@st.cache_resource(show_spinner="Loading models and index...")
def load_chunks() -> list[dict]:
    """Load the index/models once per process and return the chunks --
    used here to list indexed doc names/types/page counts, but loading
    it up front means the first real question doesn't pay the cold-start
    cost."""
    return search_module.get_chunks()


chunks = load_chunks()
all_doc_names = sorted({c["doc_name"] for c in chunks})
page_counts = {
    doc: max(c["page_end"] for c in chunks if c["doc_name"] == doc) for doc in all_doc_names
}

with st.sidebar:
    with st.container(border=True):
        st.markdown('<div class="lrag-sidebar-card-title">Documents</div>', unsafe_allow_html=True)
        selected_docs = []
        for doc in all_doc_names:
            checked = st.checkbox(display_name(doc), value=True, key=f"doc_{doc}")
            st.markdown(
                f'<div class="lrag-doc-meta">{escape(doc_type_label(doc))} &middot; '
                f'{page_counts[doc]} page{"" if page_counts[doc] == 1 else "s"}</div>',
                unsafe_allow_html=True,
            )
            if checked:
                selected_docs.append(doc)

    with st.container(border=True):
        st.markdown('<div class="lrag-sidebar-card-title">Index</div>', unsafe_allow_html=True)
        built_at = datetime.fromtimestamp(os.path.getmtime(config.CHUNKS_PATH))
        st.markdown(
            f'<div class="lrag-index-meta">Indexed chunks: {len(chunks)}</div>'
            f'<div class="lrag-index-meta">Last built: {built_at.strftime("%b %d, %Y · %H:%M")}</div>',
            unsafe_allow_html=True,
        )
        if st.button("Rebuild index"):
            with st.spinner("Rebuilding index from samples/..."):
                index_module.main("samples")
                search_module.reset()
            load_chunks.clear()
            st.success("Index rebuilt.")
            st.rerun()

doc_filter = None if set(selected_docs) == set(all_doc_names) else selected_docs

with st.form("ask_form"):
    question = st.text_input("Ask a question about the indexed documents")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching and generating answer..."):
        result = answer(question, doc_filter=doc_filter)

    if result.get("verification_failed"):
        render_state_card(
            "withheld",
            "⚠️",
            "An answer was generated but could not be verified against the documents, "
            "so it has been withheld.",
        )
    elif not result["found"]:
        render_state_card("notfound", "🔍", result["answer"])
    else:
        render_answer_card(result["answer"], len(result["quotes"]))
        for quote in result["quotes"]:
            render_quote_card(quote)

    excerpts = result.get("excerpts") or []
    with st.expander(f"Retrieved excerpts ({len(excerpts)})"):
        if not excerpts:
            st.caption("No excerpts retrieved.")
        for chunk in excerpts:
            st.text(format_excerpt(chunk))

render_footer()
