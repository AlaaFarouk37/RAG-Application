"""Small Streamlit interface for asking questions about indexed PDFs."""

import streamlit as st

import config
import rag

st.set_page_config(page_title="Book Q&A")
st.title("Ask your books")

books = rag.list_books()
if not books:
    st.error("No books have been ingested yet. Add PDFs to books/ and run python ingest.py.")
if not config.LLM_API_KEY:
    st.error("LLM_API_KEY is missing. Add it to your environment or .env file.")

selected_books = st.sidebar.multiselect(
    "Books to search",
    options=list(books),
    default=list(books),
    format_func=books.__getitem__,
)

with st.form("question_form"):
    question = st.text_input("Question")
    submitted = st.form_submit_button(
        "Ask", disabled=not books or not selected_books or not config.LLM_API_KEY
    )

if submitted and question.strip():
    response, chunks = rag.answer(question.strip(), books=selected_books)
    st.subheader("Answer")
    st.write(response)
    if chunks:
        with st.expander("Sources"):
            for index, chunk in enumerate(chunks, start=1):
                metadata = chunk["metadata"]
                chapter = metadata["chapter"] or "Unknown"
                st.markdown(
                    f"**[{index}] {metadata['book_title']}** — "
                    f"Chapter: {chapter}; Page: {metadata['page']}; "
                    f"Score: {chunk['score']:.3f}"
                )
                st.text(chunk["text"])
