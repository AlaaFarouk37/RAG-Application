"""Sample clean, chapter-balanced passages from non-exercise Chroma chunks."""

import random
import re
import string

from eval.textutil import normalize

_SKIP = re.compile(r"\b(index|references|bibliography|table of contents)\b", re.I)
_CODE_LINE = re.compile(
    r"^\s*(?:#|//|(?:import|from)\s+\S|(?:def|class)\s+\w|return\b|"
    r"print\s*\(|(?:select|insert|create|update|delete)\b|"
    r"(?:if|elif|else|for|while|try|except)\b.*:|"
    r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*=\s*[^=])",
    re.I,
)
_LIST_LINE = re.compile(r"^\s*(?:[-*•▪]\s+|\d{1,3}\s*[.)]\s+)")


def sample_passages(collection, count, seed=42):
    records = collection.get(
        where={"is_exercise": False},
        include=["documents", "metadatas"],
    )
    chunks = [
        {"id": chunk_id, "text": text, "metadata": metadata}
        for chunk_id, text, metadata in zip(
            records["ids"], records["documents"], records["metadatas"]
        )
    ]
    return random.Random(seed).sample(chunks, min(count, len(chunks)))


def is_low_quality_chunk(text):
    if not text or not text.strip():
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    compact = [char for char in text if not char.isspace()]
    symbol_share = sum(
        char in string.punctuation or not char.isalnum() for char in compact
    ) / max(1, len(compact))
    if symbol_share > 0.18:
        return True
    if len(lines) >= 4 and sum(len(line) <= 45 for line in lines) / len(lines) > 0.65:
        return True
    if lines and sum(bool(_CODE_LINE.match(line)) for line in lines) / len(lines) >= 0.5:
        return True
    if len(lines) >= 3 and sum(bool(_LIST_LINE.match(line)) for line in lines) / len(lines) >= 0.6:
        return True
    if text.count("|") >= 3 or text.count("\t") >= 3:
        return True
    code_tokens = re.findall(
        r"\b(?:def|class|import|return|print|select|insert|create|update|delete)\b",
        text,
        re.I,
    )
    return len(code_tokens) >= 4 and symbol_share >= 0.08


def _chunk_order(chunk, fallback):
    match = re.search(r":(\d+)$", chunk["id"])
    return int(match.group(1)) if match else fallback


def _trim_overlap(previous, following, max_words=100):
    left = normalize(previous).split()
    right = normalize(following).split()
    for size in range(min(max_words, len(left), len(right)), 4, -1):
        expected = right[:size]
        if left[-size:] != expected:
            continue
        for match in re.finditer(r"\S+", following):
            if normalize(following[:match.end()]).split() == expected:
                return following[match.end():].lstrip()
    return following


def _join_chunks(chunks, tokenizer):
    text = chunks[0]["text"]
    for chunk in chunks[1:]:
        text += " " + _trim_overlap(text, chunk["text"])
    token_count = len(tokenizer.encode(text))
    return text, token_count


def build_passages(collection, tokenizer, count=40, target_tokens=1500, seed=42):
    records = collection.get(
        where={"is_exercise": False},
        include=["documents", "metadatas"],
    )
    groups = {}
    for position, (chunk_id, text, metadata) in enumerate(
        zip(records["ids"], records["documents"], records["metadatas"])
    ):
        chapter = metadata.get("chapter", "")
        key = (metadata.get("book_id", ""), chapter)
        groups.setdefault(key, []).append(
            {
                "id": chunk_id,
                "text": text or "",
                "metadata": metadata,
                "position": position,
                "order": _chunk_order({"id": chunk_id}, position),
            }
        )

    rng = random.Random(seed)
    windows_by_chapter = {}
    for key, chunks in groups.items():
        chunks.sort(key=lambda item: (item["order"], item["position"]))
        runs, run, previous_order = [], [], None
        for chunk in chunks:
            metadata = chunk["metadata"]
            text = chunk["text"]
            eligible = (
                chapter_is_valid(metadata.get("chapter", ""))
                and len(tokenizer.encode(text)) >= 150
                and not _SKIP.search(text[:180])
                and not is_low_quality_chunk(text)
            )
            if not eligible or (
                run and chunk["order"] != previous_order + 1
            ):
                if run:
                    runs.append(run)
                run = []
            if eligible:
                run.append(chunk)
                previous_order = chunk["order"]
            else:
                previous_order = None
        if run:
            runs.append(run)

        windows = []
        for run in runs:
            start = 0
            while start + 1 < len(run):
                selected = run[start:start + 2]
                text, tokens = _join_chunks(selected, tokenizer)
                if start + 2 < len(run):
                    extended = run[start:start + 3]
                    extended_text, extended_tokens = _join_chunks(extended, tokenizer)
                    if abs(extended_tokens - target_tokens) < abs(tokens - target_tokens):
                        selected, text, tokens = extended, extended_text, extended_tokens
                pages = sorted({
                    item["metadata"]["page"]
                    for item in selected
                    if isinstance(item["metadata"].get("page"), int)
                })
                windows.append({
                    "text": text,
                    "tokens": tokens,
                    "metadata": {
                        "book_id": key[0],
                        "chapter": key[1],
                        "pages": pages,
                        "chunk_ids": [item["id"] for item in selected],
                        "page_start": pages[0] if pages else None,
                        "page_end": pages[-1] if pages else None,
                    },
                })
                start += len(selected)
        rng.shuffle(windows)
        windows_by_chapter[key] = windows

    selected, keys = [], sorted(windows_by_chapter)
    while len(selected) < count:
        progress = False
        for key in keys:
            if windows_by_chapter[key]:
                selected.append(windows_by_chapter[key].pop())
                progress = True
                if len(selected) == count:
                    break
        if not progress:
            break
    return selected


def chapter_is_valid(chapter):
    return bool(re.match(r"^Chapter\s+\d+\b", chapter or "", re.I))
