"""Extract, chunk, embed, and persist PDFs from books/."""

import argparse
import hashlib
import math
import re
import shutil
from collections import Counter

import chromadb
import fitz
from sentence_transformers import SentenceTransformer

import config


def _clean_pages(pages):
    """Drop standalone page numbers and lines repeated on many pages."""
    counts = Counter(
        line.strip().casefold()
        for page in pages
        for line in {line.strip() for line in page.splitlines() if line.strip()}
    )
    threshold = max(3, math.ceil(len(pages) * 0.5))
    repeated = {line for line, count in counts.items() if count >= threshold}
    cleaned = []
    for page in pages:
        lines = [
            line.strip()
            for line in page.splitlines()
            if line.strip()
            and not re.fullmatch(r"\d{1,5}", line.strip())
            and line.strip().casefold() not in repeated
        ]
        cleaned.append("\n".join(lines))
    return cleaned


def _read_book(path):
    with fitz.open(path) as pdf:
        raw_pages = [page.get_text("text") for page in pdf]
        empty_count = sum(not text.strip() for text in raw_pages)
        if raw_pages and empty_count / len(raw_pages) > config.EMPTY_PAGE_LIMIT:
            raise ValueError(f"{path.name} looks scanned; more than {config.EMPTY_PAGE_LIMIT:.0%} "
                             "of pages have no extractable text and need OCR")
        if config.START_PAGE > len(raw_pages):
            raise ValueError(f"{path.name} has fewer than {config.START_PAGE} pages")
        title = ((pdf.metadata or {}).get("title") or "").strip() or path.stem
        toc = pdf.get_toc()

    pages = _clean_pages(raw_pages[config.START_PAGE - 1:])
    page_numbers = range(config.START_PAGE, len(raw_pages) + 1)
    skipped_pages = []
    usable_pages = []
    for page_number, text in zip(page_numbers, pages):
        if not raw_pages[page_number - 1].strip() or len(text.split()) < 20:
            skipped_pages.append(page_number)
        else:
            usable_pages.append((page_number, text))

    chapter_starts = [(page, title) for level, title, page in toc if level == 1]
    segments = []
    current_chapter = None
    current_pages = []
    for page_number, text in usable_pages:
        chapter = ""
        for start_page, chapter_title in chapter_starts:
            if start_page <= page_number:
                chapter = chapter_title
            else:
                break
        if current_pages and chapter != current_chapter:
            segments.append((current_chapter or "", current_pages))
            current_pages = []
        current_chapter = chapter
        current_pages.append((page_number, text))
    if current_pages:
        segments.append((current_chapter or "", current_pages))
    return title, segments, skipped_pages


def _make_chunks(segments, tokenizer):
    """Keep chunks within chapters and overlap their edges to retain context."""
    chunks = []
    step = config.CHUNK_SIZE - config.CHUNK_OVERLAP
    for chapter, pages in segments:
        token_ids, page_numbers = [], []
        for page_number, text in pages:
            ids = tokenizer.encode(text, add_special_tokens=False)
            token_ids.extend(ids)
            page_numbers.extend([page_number] * len(ids))
        for start in range(0, len(token_ids), step):
            part = token_ids[start : start + config.CHUNK_SIZE]
            if not part:
                continue
            chunks.append((tokenizer.decode(part).strip(), chapter, page_numbers[start]))
            if start + config.CHUNK_SIZE >= len(token_ids):
                break
    return [chunk for chunk in chunks if chunk[0]]


def ingest(rebuild=False):
    config.BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    if rebuild and config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = client.get_or_create_collection(
        config.COLLECTION_NAME, embedding_function=None, metadata={"hnsw:space": "cosine"})
    state = client.get_or_create_collection(config.STATE_COLLECTION_NAME, embedding_function=None)
    paths = sorted(config.BOOKS_DIR.glob("*.pdf"))
    if not paths:
        print(f"No PDFs found in {config.BOOKS_DIR}")
        print(f"Total chunks stored: {collection.count()}")
        return

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    # The model's default sequence length is shorter than these chunks.
    model.max_seq_length = config.EMBEDDING_MAX_TOKENS
    for path in paths:
        book_id = path.name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        old = state.get(ids=[book_id], include=["metadatas"])
        if old["metadatas"] and old["metadatas"][0].get("sha256") == digest:
            print(f"Skipping unchanged book: {path.name}")
            continue

        print(f"Processing: {path.name}")
        title, segments, skipped_pages = _read_book(path)
        summary = ", ".join(map(str, skipped_pages)) or "none"
        print(f"Skipped {len(skipped_pages)} pages with no text or under 20 words: {summary}")
        chunks = _make_chunks(segments, model.tokenizer)
        if not chunks:
            raise ValueError(f"{path.name}: no text remained after cleaning")

        texts = [text for text, _, _ in chunks]
        # Normalize vectors because Chroma ranks them with cosine distance.
        embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()
        collection.delete(where={"book_id": book_id})
        collection.add(
            ids=[f"{book_id}:{digest[:12]}:{i}" for i in range(len(chunks))],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "book_id": book_id,
                    "book_title": title,
                    "chapter": chapter,
                    "page": page,
                    "is_exercise": False,
                }
                for _, chapter, page in chunks
            ],
        )
        # This record is never searched; an explicit vector avoids Chroma's default embedder.
        state.upsert(
            ids=[book_id],
            documents=[title],
            embeddings=[[0.0]],
            metadatas=[{"sha256": digest, "book_title": title}],
        )
        print(f"Stored {len(chunks)} chunks from {path.name}")
    print(f"Total chunks stored: {collection.count()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index PDFs in books/.")
    parser.add_argument("--rebuild", action="store_true", help="Wipe the local index first.")
    ingest(rebuild=parser.parse_args().rebuild)
