# Local Book Q&A

This app searches PDF books you add to a local folder and answers questions using their text. Answers include source references to the book, chapter when available, and page.

Flow: question -> embed -> search -> LLM -> answer + sources

## Setup and run

1. Use Python 3.11 or newer. Create and activate a virtual environment:
   `python -m venv .venv`
   `.\.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS/Linux).
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `LLM_API_KEY`. The default provider is Gemini; `LLM_PROVIDER` and `LLM_MODEL` can also be set there.
4. Put one or more PDF books in `books/`.
5. Index the PDFs: `python ingest.py`. Use `python ingest.py --rebuild` to recreate the index.
6. Start the interface: `streamlit run app.py`.

To add another book, put its PDF in `books/` and run `python ingest.py` again. Unchanged books are skipped.

## Limitations

Images, diagrams, and text inside images are ignored. Only the text layer of the PDF is used.
Scanned PDFs are not supported because there is no OCR. Tables and figures are not extracted, and retrieval does not use reranking.
