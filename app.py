"""Streamlit UI for the Legal RAG assistant."""

import streamlit as st

from src.generation.answer import answer
from src.generation.prompt import format_excerpt
from src.retrieval import index as index_module
from src.retrieval import search as search_module

st.set_page_config(page_title="Legal Document Q&A", page_icon="⚖️")


@st.cache_resource(show_spinner="Loading models and index...")
def load_chunks() -> list[dict]:
    """Load the index/models once per process and return the chunks --
    used here only to list indexed doc names, but loading it up front
    means the first real question doesn't pay the cold-start cost."""
    return search_module.get_chunks()


st.title("Legal Document Q&A")

with st.sidebar:
    st.header("Filters")
    all_doc_names = sorted({c["doc_name"] for c in load_chunks()})
    selected_docs = st.multiselect("Documents", options=all_doc_names, default=all_doc_names)

    st.divider()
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

    st.subheader("Answer")
    if result.get("verification_failed"):
        st.warning(
            "An answer was generated but could not be verified against the documents, "
            "so it has been withheld."
        )
    elif not result["found"]:
        st.info(result["answer"])
    else:
        st.write(result["answer"])
        for quote in result["quotes"]:
            pages = (
                f"page {quote['page_start']}"
                if quote["page_start"] == quote["page_end"]
                else f"pages {quote['page_start']}-{quote['page_end']}"
            )
            with st.container(border=True):
                st.markdown(f"> {quote['text']}")
                st.caption(f"{quote['doc_name']} — {quote['clause'] or '-'} — {pages}")

    excerpts = result.get("excerpts") or []
    with st.expander(f"Retrieved excerpts ({len(excerpts)})"):
        if not excerpts:
            st.caption("No excerpts retrieved.")
        for chunk in excerpts:
            st.text(format_excerpt(chunk))

st.divider()
st.caption("Research aid only. Always check answers against the source documents. Not legal advice.")
