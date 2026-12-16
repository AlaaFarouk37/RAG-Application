"""Tag chapter-end exercises and the Answer Key in the existing Chroma index."""

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chromadb
import pymupdf

import config
from eval.textutil import normalize


def page_ranges(pdf):
    outline = pdf.get_toc()
    top = [(i, title, page) for i, (level, title, page) in enumerate(outline)
           if level == 1]
    ranges, boundaries = {}, []
    for pos, (entry, title, start) in enumerate(top):
        stop = top[pos + 1][2] - 1 if pos + 1 < len(top) else len(pdf)
        if title == "Answer Key":
            ranges["Answer Key"] = (start, stop)
            continue
        chapter = re.match(r"Chapter\s+(\d+)", title)
        if not chapter:
            continue
        next_entry = top[pos + 1][0] if pos + 1 < len(top) else len(outline)
        headings = [name for level, name, _ in outline[entry + 1:next_entry]
                    if level == 2]
        review = next((name for name in headings if name == "Review Questions"), None)
        application = next((name for name in headings
                            if name == "Application Questions"), None)
        if not review or not application:
            raise RuntimeError(f"Missing exercise headings in {title}")
        review_page = next(page for level, name, page in outline[entry + 1:next_entry]
                           if level == 2 and name == review)
        app_page = next(page for level, name, page in outline[entry + 1:next_entry]
                        if level == 2 and name == application)
        if "review questions" not in normalize(pdf[review_page - 1].get_text()):
            raise RuntimeError(f"Review heading absent from PDF page {review_page}")
        if not any("application questions" in normalize(pdf[p].get_text())
                   for p in range(app_page - 1, stop)):
            raise RuntimeError(f"Application heading absent in {title}")
        name = f"Chapter {chapter.group(1)}"
        ranges[name] = (review_page, stop)
        boundaries.append((review_page, normalize("Review Questions")))
    return ranges, boundaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true",
                        help="write metadata; without this flag only preview")
    args = parser.parse_args()
    pdfs = list(config.BOOKS_DIR.glob("*.pdf"))
    if len(pdfs) != 1:
        raise RuntimeError(f"Expected one indexed PDF, found {len(pdfs)}")
    with pymupdf.open(pdfs[0]) as pdf:
        ranges, boundary_specs = page_ranges(pdf)
        pages = [normalize(page.get_text()) for page in pdf]
    source, page_offsets, offset = "", [], 0
    for page in pages:
        page_offsets.append(offset)
        source += page + " "
        offset += len(page) + 1
    boundaries = [page_offsets[p - 1] + pages[p - 1].find(marker)
                  for p, marker in boundary_specs]

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = client.get_collection(config.COLLECTION_NAME)
    records = collection.get(include=["documents", "metadatas"])
    updates, mixed, unmatched = [], [], []
    for chunk_id, text, metadata in zip(records["ids"], records["documents"],
                                        records["metadatas"]):
        chapter, page = metadata.get("chapter"), metadata.get("page")
        chapter_number = re.match(r"Chapter\s+\d+", chapter or "")
        range_key = chapter_number.group(0) if chapter_number else chapter
        span = ranges.get(range_key)
        exercise = bool(span and isinstance(page, int) and span[0] <= page <= span[1])
        updated = dict(metadata)
        updated["is_exercise"] = exercise
        updates.append((chunk_id, updated, exercise))
        if not exercise:
            continue
        canonical = normalize(text)
        start = source.find(canonical[:100])
        if start < 0:
            unmatched.append(chunk_id)
        elif any(start < boundary < start + len(canonical) for boundary in boundaries):
            mixed.append(chunk_id)
    if unmatched:
        raise RuntimeError(f"Could not compare chunks to PDF text: {unmatched}")
    exercise_count = sum(item[2] for item in updates)
    print(f"Chunks: {len(updates)}; is_exercise=True: {exercise_count}; "
          f"is_exercise=False: {len(updates) - exercise_count}")
    print("Mixed body/exercise chunks: " + (", ".join(mixed) if mixed else "none"))
    if args.apply:
        collection.update(ids=[item[0] for item in updates],
                          metadatas=[item[1] for item in updates])
        print("Metadata updated; no documents or embeddings were supplied.")
    else:
        print("Preview only; rerun with --apply to update Chroma.")


if __name__ == "__main__":
    main()
