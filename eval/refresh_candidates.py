"""Refresh evaluation candidates without changing reviewed decisions."""

import json
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import fitz
import tiktoken
from pydantic import BaseModel
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chromadb
import config
from eval.gen_plain import (
    PlainResult,
    evidence_found,
    metadata,
    precheck,
    question_evidence_overlap,
    redact,
    remove_unsupported_in_topics,
)
from eval.gen_plain_prompts import single_prompt
from eval.llm import CallCapReached, ProviderStopped, build_models
from eval.sampler import build_passages
from eval.support import key_terms, support_score, support_scores
from eval.textutil import normalize

DATA = ROOT / "eval" / "data"
KG_PATH = DATA / "kg.json"
PLAIN_PATH = DATA / "plain_raw.jsonl"
RAGAS_PATH = DATA / "ragas_raw.jsonl"
UNANSWERABLE_PATH = DATA / "unanswerable_raw.jsonl"
REVIEW_PATH = DATA / "review_state.json"
SINGLE_ATTEMPTS = DATA / "refresh_attempts.jsonl"
UNANSWERABLE_ATTEMPTS = DATA / "unanswerable_attempts.jsonl"
REPORT_PATH = DATA / "filter_report.md"
MAX_NEW_ANSWERABLE = 25
MAX_UNANSWERABLE_TOTAL = 10
TARGET_EXPLAIN = 10
STRICT_RE = re.compile(
    r"according to the text|according to the reference|according to the passage|"
    r"in the text|the author|this chapter|reference source|openstax|linkedin|"
    r"https?://\S+|www\.|\b[\w-]+\.(?:com|org|net|edu|gov|io|co|uk)\b",
    re.I,
)
WHERE_ACCESS_RE = re.compile(
    r"\bwhere\b.{0,100}\b(?:access|find|obtain|download|available)\b", re.I
)
DEFINITION_TERM_RE = re.compile(
    r"\bwhat\s+is\s+the\s+term\s+for\b|\bwhich\s+term\s+(?:means|describes|refers\s+to)\b",
    re.I,
)
VAGUE_CONTEXT_RE = re.compile(
    r"^(?:what|which)\s+are\s+(?:the\s+)?"
    r"(?:(?:main|key|three|two|distinct|different|several)\s+)*"
    r"(?:stages?|eras?|activities|steps?|methods?|types?|parts?)"
    r"(?:\s+(?:involved|included|used))?\s*\??$",
    re.I,
)
SLANG_RE = re.compile(r"\b(?:u|dat)\b|what\s+u\s+say", re.I)
ODD_RE = re.compile(r"\b(?:durink|teh|recieve|wierd|definately|seperately)\b", re.I)
REFERENCE_RE = re.compile(
    r"\b(?:figure\s+\d+|table\s+\d+|listing|the code above|this code snippet)\b",
    re.I,
)
FUTURE_SCIFI_RE = re.compile(
    r"\b(?:next\s+(?:tuesday|week|month|year|century)|interstellar|sentient|non-human|"
    r"consciousness.to.code|quantum entanglement|20[3-9]\d)\b",
    re.I,
)


class UnanswerableItem(BaseModel):
    question: str
    topic: str


class UnanswerableBatch(BaseModel):
    candidates: list[UnanswerableItem]


def read_jsonl(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def upsert_jsonl(path, rows, key):
    current = read_jsonl(path)
    positions = {row.get(key): index for index, row in enumerate(current)}
    for row in rows:
        value = row.get(key)
        if value in positions:
            current[positions[value]] = row
        else:
            positions[value] = len(current)
            current.append(row)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in current),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_once(path, row, key):
    if any(item.get(key) == row.get(key) for item in read_jsonl(path)):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def remove_jsonl_by_key(path, key, value):
    if not path.exists():
        return False
    kept = []
    removed = False
    for line in path.read_bytes().splitlines(keepends=True):
        if line.strip():
            row = json.loads(line.decode("utf-8"))
            if row.get(key) == value:
                removed = True
                continue
        kept.append(line)
    if removed:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(b"".join(kept))
        os.replace(temporary, path)
    return removed


def read_review():
    if not REVIEW_PATH.exists():
        return {}
    return json.loads(REVIEW_PATH.read_text(encoding="utf-8")).get("decisions", {})


def read_prior_report():
    prior = {}
    if not REPORT_PATH.exists():
        return prior
    headers = None
    for line in REPORT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("|---"):
            continue
        cells = [cell.strip().replace("\\|", "|") for cell in line.strip("|").split("|")]
        if cells[0] == "ID":
            headers = {name: index for index, name in enumerate(cells)}
            continue
        if headers and len(cells) > max(headers.values()):
            prior[cells[headers["ID"]]] = {
                "decision": cells[headers["Decision"]],
                "reason": cells[headers["Reason"]],
                "evidence": cells[headers["Evidence support"]],
                "source": cells[headers["Full-source support"]],
            }
        elif len(cells) >= 8:
            prior[cells[0]] = {
                "decision": cells[3],
                "reason": cells[4],
                "evidence": cells[6],
                "source": cells[7],
            }
    return prior


def load_graph_and_collection():
    with KG_PATH.open("r", encoding="utf-8") as source:
        graph = json.load(source)
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = client.get_collection(config.COLLECTION_NAME)
    records = collection.get(
        where={"is_exercise": False},
        include=["documents", "metadatas"],
    )
    chunks = list(zip(records["documents"], records["metadatas"]))
    return graph, collection, chunks


def load_pdf_pages():
    pages = []
    for pdf_path in sorted((ROOT / "books").rglob("*.pdf")):
        with fitz.open(pdf_path) as document:
            pages.extend(page.get_text() or "" for page in document)
    return pages


def map_row_to_passages(row, node_map):
    passage_id = row.get("passage_id")
    if passage_id in node_map:
        return [passage_id]
    ids = [item for item in row.get("passage_ids", []) if item in node_map]
    if ids:
        return list(dict.fromkeys(ids))
    evidence = [normalize(item) for item in row.get("evidence", []) if normalize(item)]
    matched = [
        node_id for node_id, node in node_map.items()
        if any(sentence in normalize(node["properties"].get("page_content", ""))
               for sentence in evidence)
    ]
    if matched:
        return matched
    pages = set(row.get("source_pages", []))
    chapter = row.get("chapter", "")
    return [
        node_id for node_id, node in node_map.items()
        if chapter
        and metadata(node).get("chapter") in chapter.split(" | ")
        and pages.intersection(metadata(node).get("pages", []))
    ]


def all_existing_rows():
    rows = read_jsonl(RAGAS_PATH) + read_jsonl(PLAIN_PATH) + read_jsonl(UNANSWERABLE_PATH)
    decisions = read_review()
    rows.extend(value["row"] for value in decisions.values())
    return rows


def unique_existing(rows):
    unique = {}
    for row in rows:
        if row.get("id"):
            unique[row["id"]] = row
    return list(unique.values())


def realistic_unanswerable(row):
    question = row.get("question", "")
    return not FUTURE_SCIFI_RE.search(question)


def strict_reasons(question):
    reasons = []
    if STRICT_RE.search(question):
        reasons.append("banned wording or URL")
    if WHERE_ACCESS_RE.search(question):
        reasons.append("asks where something can be accessed")
    if DEFINITION_TERM_RE.search(question):
        reasons.append("describes a definition and asks for its term")
    if VAGUE_CONTEXT_RE.search(question.strip()):
        reasons.append("question does not name a standalone concept")
    if SLANG_RE.search(question):
        reasons.append("casual slang")
    return reasons


def support_format(value):
    return "N/A" if value is None else f"{value:.0%}"


def question_topic_overlap(left, right):
    a, b = key_terms(left), key_terms(right)
    return len(a & b) / max(1, min(len(a), len(b)))


def load_base_candidate_sources():
    return read_jsonl(RAGAS_PATH) + read_jsonl(PLAIN_PATH) + read_jsonl(UNANSWERABLE_PATH)


def build_existing_maps(rows, node_map):
    usage = Counter()
    by_passage = defaultdict(list)
    for row in unique_existing(rows):
        for passage_id in map_row_to_passages(row, node_map):
            usage[passage_id] += 1
            by_passage[passage_id].append(row)
    return usage, by_passage


def build_all_passage_rows(rows, node_map):
    by_passage = defaultdict(list)
    for row in rows:
        for passage_id in map_row_to_passages(row, node_map):
            by_passage[passage_id].append(row)
    return by_passage


def status_report(rows, node_map, decisions):
    kept = [value["row"] for value in decisions.values() if value.get("decision") == "keep"]
    dropped = [value["row"] for value in decisions.values() if value.get("decision") == "drop"]
    chapter_counts = Counter(
        row.get("chapter", "") for row in kept if row.get("origin") != "unanswerable"
    )
    kept_unanswerable = [
        row for row in kept
        if row.get("origin") == "unanswerable" or row.get("type") == "unanswerable"
    ]
    realistic_count = sum(realistic_unanswerable(row) for row in kept_unanswerable)
    print(
        f"STATUS (read-only): {len(kept)} kept, {len(dropped)} dropped; "
        f"{len(kept_unanswerable)} kept unanswerable, {realistic_count} realistic."
    )
    print(f"Kept answerable items by chapter: {dict(chapter_counts)}")
    usage, by_passage = build_existing_maps(rows, node_map)
    kept_ids = {row.get("id") for row in kept}
    violations = []
    for row in kept:
        reasons = strict_reasons(row.get("question", ""))
        if row.get("origin") != "unanswerable" and row.get("type") != "unanswerable":
            actual_type = (
                "explain"
                if re.match(r"^(why|how)\b", row.get("question", "").strip(), re.I)
                else "lookup"
            )
            if row.get("type") != actual_type:
                reasons.append(f"type is {row.get('type')}, question implies {actual_type}")
        old_flags = row.get("flags", [])
        if "odd spelling" in old_flags and len(old_flags) > 1:
            reasons.append("odd spelling plus another flag")
        if reasons:
            violations.append((row.get("id"), row.get("question"), reasons))
    for passage_id, passage_rows in by_passage.items():
        if usage[passage_id] > 2:
            for row in passage_rows:
                if row.get("id") in kept_ids:
                    violations.append((
                        row.get("id"), row.get("question"),
                        [f"passage {passage_id} has {usage[passage_id]} candidates"],
                    ))
        kept_here = [row for row in passage_rows if row.get("id") in kept_ids]
        for index, left in enumerate(kept_here):
            for right in kept_here[index + 1:]:
                if question_topic_overlap(left.get("question", ""), right.get("question", "")) >= 0.7:
                    violations.append((
                        left.get("id"), left.get("question"),
                        [f"same-passage topic overlaps {right.get('id')}"],
                    ))
    print("Kept items that conflict with new rules (listed only; unchanged):")
    if not violations:
        print("  none")
    else:
        seen = set()
        for candidate_id, question, reasons in violations:
            key = (candidate_id, tuple(reasons))
            if key in seen:
                continue
            seen.add(key)
            print(f"  {candidate_id}: {'; '.join(reasons)} | {question}")
    return kept, kept_unanswerable, realistic_count, chapter_counts, usage, by_passage


def topic_is_in_book(topic, source_documents):
    topic_terms = key_terms(topic)
    if not topic_terms:
        return True
    return any(topic_terms & key_terms(text) for text in source_documents)


def unanswerable_prompt(chapters):
    return (
        "Create exactly 15 realistic but likely-unanswerable student questions for an "
        "Information Systems textbook. Each question must depend on one specific named "
        "product, standard, law, tool, technique, or numeric detail that is plausibly "
        "related to the listed chapters but that this book may not cover. No future "
        "predictions, science fiction, jokes, or vague general topics. Write normal, "
        "well-spelled student questions that stand alone. The topic field must contain "
        "the concise key term the question depends on. Do not answer the questions. "
        f"Chapter titles: {chapters}"
    )


def ensure_unanswerable_batch(llm, chapters):
    attempts = read_jsonl(UNANSWERABLE_ATTEMPTS)
    pending = [row for row in attempts if row.get("status") == "pending"]
    if UNANSWERABLE_ATTEMPTS.exists():
        return attempts, pending
    result = llm.with_structured_output(UnanswerableBatch).invoke(
        unanswerable_prompt(chapters)
    )
    attempts = [
        {
            "id": f"unanswerable-attempt-{index:03d}",
            "generation_key": f"unanswerable-batch-v1:{index:03d}",
            "question": item.question.strip(),
            "topic": item.topic.strip(),
            "status": "pending",
        }
        for index, item in enumerate(result.candidates[:15], 1)
    ]
    upsert_jsonl(UNANSWERABLE_ATTEMPTS, attempts, "generation_key")
    return attempts, attempts


def next_unanswerable_id(rows):
    indices = [
        int(match.group(1))
        for row in rows
        if (match := re.match(r"unanswerable-(\d+)$", row.get("id", "")))
    ]
    return max(indices, default=0) + 1


def append_unanswerable_candidates(llm, stats, rows, kept_unanswerable,
                                   realistic_count, chapters, chunks, pdf_pages):
    existing_unanswerable = [
        row for row in rows
        if row.get("origin") == "unanswerable" or row.get("type") == "unanswerable"
    ]
    non_kept_ids = {
        candidate_id for candidate_id, value in read_review().items()
        if value.get("decision") != "keep"
    }
    raw_unanswerables = read_jsonl(RAGAS_PATH) + read_jsonl(UNANSWERABLE_PATH)
    to_remove = [
        row for row in raw_unanswerables
        if (row.get("origin") == "unanswerable" or row.get("type") == "unanswerable")
        and row.get("id") in non_kept_ids
    ]
    if to_remove:
        for path in (RAGAS_PATH, UNANSWERABLE_PATH):
            current = read_jsonl(path)
            kept_rows = [row for row in current if row not in to_remove]
            if len(kept_rows) != len(current):
                temporary = path.with_suffix(path.suffix + ".tmp")
                temporary.write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept_rows),
                    encoding="utf-8",
                )
                os.replace(temporary, path)

    max_additional = max(0, MAX_UNANSWERABLE_TOTAL - len(kept_unanswerable))
    if realistic_count >= 8 or max_additional == 0:
        return 0

    attempts, pending = ensure_unanswerable_batch(llm, chapters)
    already_generated = len([
        row for row in existing_unanswerable if row.get("origin") == "unanswerable"
        and row.get("id") not in {item.get("id") for item in kept_unanswerable}
    ])
    remaining = max(0, max_additional - already_generated)
    source_docs = [text for text, _ in chunks] + pdf_pages
    existing_questions = [row.get("question", "") for row in rows]
    existing_evidence = {
        normalize(sentence)
        for row in rows for sentence in row.get("evidence", [])
    }
    saved = 0
    next_id = next_unanswerable_id(rows)
    import rag

    for attempt in pending:
        question, topic = attempt["question"], attempt["topic"]
        reasons = strict_reasons(question)
        if not topic or not (key_terms(topic) & key_terms(question)):
            reasons.append("topic missing from question")
        if FUTURE_SCIFI_RE.search(question):
            reasons.append("future, science-fiction, or joke question")
        if topic_is_in_book(topic, source_docs):
            reasons.append("topic key terms occur in the book")
        if any(fuzz.ratio(normalize(question), normalize(old)) >= 92 for old in existing_questions):
            reasons.append("near-duplicate question")
        if ODD_RE.search(question):
            reasons.append("odd spelling")
        if REFERENCE_RE.search(question):
            reasons.append("references code, figure, or table")
        flags = []
        if ODD_RE.search(question):
            flags.append("odd spelling")
        if REFERENCE_RE.search(question):
            flags.append("references code, figure, or table")
        if flags and "odd spelling" in flags and len(flags) > 1:
            reasons.append("odd spelling plus another flag")
        if reasons or saved >= remaining:
            attempt["status"] = "dropped"
            attempt["reason"] = "; ".join(dict.fromkeys(reasons or ["limit of 10 total reached"]))
            upsert_jsonl(UNANSWERABLE_ATTEMPTS, [attempt], "generation_key")
            continue

        closest = rag.retrieve(question, k=5)
        row = {
            "id": f"unanswerable-{next_id:03d}",
            "generation_key": "unanswerable:" + "|".join(sorted(key_terms(topic))),
            "question": question,
            "topic": topic,
            "reference_answer": "I don't know based on the provided documents.",
            "type": "unanswerable",
            "book_id": "",
            "chapter": "",
            "source_pages": [],
            "evidence": [],
            "origin": "unanswerable",
            "split": "dev",
            "generator_model": os.getenv("EVAL_LLM_MODEL", ""),
            "synthesizer": "plain_langchain",
            "has_reference": False,
            "closest_chunks": [
                {
                    "text": item["text"],
                    "chapter": item["metadata"].get("chapter", ""),
                    "page": item["metadata"].get("page"),
                    "score": item["score"],
                }
                for item in closest
            ],
            "flags": flags,
        }
        if append_once(UNANSWERABLE_PATH, row, "generation_key"):
            rows.append(row)
            existing_questions.append(question)
            saved += 1
            next_id += 1
        attempt["status"] = "accepted" if row else "dropped"
        attempt["result_id"] = row["id"]
        upsert_jsonl(UNANSWERABLE_ATTEMPTS, [attempt], "generation_key")
    print(
        f"Unanswerable candidates: generated {len(attempts)} in one call; "
        f"saved {saved}; kept existing {len(kept_unanswerable)}; "
        f"book-text pages/chunks searched {len(source_docs)}."
    )
    return saved


def passage_question_evidence(rows, node_map):
    questions, evidence = defaultdict(list), defaultdict(list)
    for row in rows:
        for passage_id in map_row_to_passages(row, node_map):
            if row.get("question"):
                questions[passage_id].append(row["question"])
            evidence[passage_id].extend(row.get("evidence", []))
    return questions, evidence


def validation_flags(question, evidence, scores, same_passage_rows):
    flags = []
    if scores["evidence"] is not None and scores["evidence"] < 0.5:
        flags.append("evidence sentences cover less than 50% of answer key terms")
    if question_evidence_overlap(question, evidence) > 0.5:
        flags.append("question shares over 50% of its words with evidence")
    if REFERENCE_RE.search(question):
        flags.append("references code, figure, or table")
    if ODD_RE.search(question):
        flags.append("odd spelling")
    if any(
        question_topic_overlap(question, item.get("question", "")) >= 0.7
        for item in same_passage_rows
    ):
        flags.append("same-passage question topic overlap")
    return flags


def validate_answerable(result, requested_type, passage, same_questions,
                        same_evidence, same_passage_rows, all_rows):
    question = remove_unsupported_in_topics(result.question.strip(), [passage])
    reasons = strict_reasons(question)
    if any(fuzz.ratio(normalize(question), normalize(row.get("question", ""))) >= 92
           for row in all_rows):
        reasons.append("near-duplicate question")
    normalized_evidence = {normalize(item) for item in result.evidence}
    if normalized_evidence & same_evidence:
        reasons.append("evidence sentence reused")
    if any(
        normalized_evidence & {normalize(sentence) for sentence in row.get("evidence", [])}
        for row in all_rows
    ):
        reasons.append("evidence sentence reused across candidates")
    if not question or not question[0].isupper():
        reasons.append("question capitalization")
    if not result.evidence or len(result.evidence) > 3:
        reasons.append("invalid evidence count")
    if any(len(item.split()) >= 30 for item in result.evidence):
        reasons.append("evidence sentence is 30 words or longer")
    if not evidence_found(result.evidence, passage):
        reasons.append("evidence not found exactly in source passage")
    if SLANG_RE.search(question):
        reasons.append("casual slang")
    if result.evidence and not all(
        support_score(sentence, result.evidence) is not None
        and support_score(sentence, result.evidence) >= 0.5
        for sentence in re.split(r"(?<=[.!?])\s+", result.reference_answer)
        if sentence.strip()
    ):
        reasons.append("an answer sentence is not backed by its evidence")

    scores = support_scores(result.reference_answer, result.evidence, [passage])
    if scores["source"] is not None and scores["source"] < 0.5:
        reasons.append("less than 50% of answer key terms found in full source")
    flags = validation_flags(question, result.evidence, scores, same_passage_rows)
    if "odd spelling" in flags and len(flags) > 1:
        reasons.append("odd spelling plus another flag")
    return question, scores, flags, list(dict.fromkeys(reasons))


def attempt_id(generation_key):
    digest = hashlib.sha1(generation_key.encode("utf-8")).hexdigest()[:12]
    return "attempt-" + digest


def make_candidate(result, question, scores, flags, node, request_type, candidate_id):
    meta = metadata(node)
    return {
        "id": candidate_id,
        "generation_key": (
            "refresh-single:" + node["id"] + ":" + request_type
        ),
        "requested_type": request_type,
        "question": question,
        "reference_answer": result.reference_answer.strip(),
        "type": "explain" if re.match(r"^(why|how)\b", question, re.I) else "lookup",
        "book_id": meta.get("book_id", ""),
        "chapter": meta.get("chapter", ""),
        "source_pages": meta.get("pages", []),
        "passage_ids": [node["id"]],
        "evidence": result.evidence,
        "support_scores": scores,
        "flags": flags,
        "origin": "synthetic",
        "split": "dev",
        "generator_model": os.getenv("EVAL_LLM_MODEL", ""),
        "synthesizer": "plain_langchain",
        "why_both_needed": "",
        "shared_concept": "",
    }


def revalidate_saved_attempts(attempts, attempts_path, node_map, all_questions,
                              by_passage, usage, new_rows, accepted_ids, next_number):
    recovered_explain = 0
    for attempt in attempts:
        key = attempt.get("generation_key", "")
        passage_id = attempt.get("passage_id", "")
        if (
            attempt.get("status") not in {"dropped", "not_added"}
            or not attempt.get("question")
            or not attempt.get("reference_answer")
            or not attempt.get("evidence")
            or passage_id not in node_map
        ):
            continue
        if key in accepted_ids:
            continue

        other_rows = [
            row for row in all_questions
            if row.get("generation_key") != key
        ]
        same_passage_rows = [
            row for row in by_passage.get(passage_id, [])
            if row.get("generation_key") != key
        ]
        same_evidence = {
            normalize(sentence)
            for row in same_passage_rows
            for sentence in row.get("evidence", [])
        }
        result = PlainResult(
            skip=False,
            skip_reason="",
            question=attempt["question"],
            reference_answer=attempt["reference_answer"],
            evidence=attempt["evidence"],
            why_both_needed="",
            shared_concept="",
        )
        node = node_map[passage_id]
        question, scores, flags, reasons = validate_answerable(
            result,
            attempt.get("requested_type", "lookup"),
            node["properties"]["page_content"],
            [],
            same_evidence,
            same_passage_rows,
            other_rows,
        )
        if reasons:
            attempt.update({
                "reason": "; ".join(reasons),
                "support_scores": scores,
                "flags": flags,
            })
            upsert_jsonl(attempts_path, [attempt], "generation_key")
            continue

        if len(new_rows) >= MAX_NEW_ANSWERABLE:
            attempt.update({
                "status": "not_added",
                "reason": "passed automatic validation; target of 25 reached",
                "type": (
                    "explain"
                    if re.match(r"^(why|how)\b", question, re.I)
                    else "lookup"
                ),
                "support_scores": scores,
                "flags": flags,
            })
            upsert_jsonl(attempts_path, [attempt], "generation_key")
            continue

        candidate = make_candidate(
            result, question, scores, flags, node,
            attempt.get("requested_type", "lookup"), f"plain-{next_number:05d}",
        )
        attempt.update({
            "status": "accepted",
            "reason": "",
            "type": candidate["type"],
            "support_scores": scores,
            "flags": flags,
            "candidate": candidate,
        })
        upsert_jsonl(attempts_path, [attempt], "generation_key")
        if append_once(PLAIN_PATH, candidate, "generation_key"):
            new_rows.append(candidate)
            accepted_ids.add(key)
            usage[passage_id] += 1
            next_number += 1
            if candidate["type"] == "explain":
                recovered_explain += 1

        all_questions[:] = [
            row for row in all_questions if row.get("generation_key") != key
        ]
        all_questions.append(candidate)
        by_passage[passage_id] = [
            row for row in by_passage.get(passage_id, [])
            if row.get("generation_key") != key
        ]
        by_passage[passage_id].append(candidate)
    return next_number, recovered_explain


def chapter_balanced_nodes(nodes, usage, kept_chapter_counts, seed=42):
    import random
    grouped = defaultdict(list)
    for node in nodes:
        if usage[node["id"]] < 2 and precheck(node["properties"]["page_content"])[0]:
            grouped[metadata(node).get("chapter", "")].append(node)
    rng = random.Random(seed)
    for values in grouped.values():
        rng.shuffle(values)
    chapters = sorted(grouped, key=lambda chapter: (kept_chapter_counts.get(chapter, 0), chapter))
    ordered = []
    while any(grouped[chapter] for chapter in chapters):
        for chapter in chapters:
            if grouped[chapter]:
                ordered.append(grouped[chapter].pop())
    return ordered


def fallback_passages(collection, node_map, existing_rows):
    existing_chunks = set()
    for node in node_map.values():
        existing_chunks.update(metadata(node).get("chunk_ids", []))
    for row in existing_rows:
        for passage_id in map_row_to_passages(row, node_map):
            existing_chunks.update(metadata(node_map[passage_id]).get("chunk_ids", []))
    windows = build_passages(
        collection,
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        count=150,
        target_tokens=1500,
        seed=1729,
    )
    result = []
    for item in windows:
        if set(item["metadata"]["chunk_ids"]) & existing_chunks:
            continue
        node_id = "chroma:" + "|".join(item["metadata"]["chunk_ids"])
        result.append({
            "id": node_id,
            "properties": {
                "page_content": item["text"],
                "document_metadata": item["metadata"],
            },
        })
        existing_chunks.update(item["metadata"]["chunk_ids"])
    return result


def candidate_report_row(row, decision, reason, prior=None, node_map=None):
    scores = row.get("support_scores", {})
    prior = prior or {}
    chapter = row.get("chapter", "")
    pages = row.get("source_pages", [])
    if not chapter and node_map:
        passage_ids = map_row_to_passages(row, node_map)
        if passage_ids:
            source_metadata = metadata(node_map[passage_ids[0]])
            chapter = source_metadata.get("chapter", "")
            pages = pages or source_metadata.get("pages", [])
    evidence_score = support_format(scores.get("evidence"))
    source_score = support_format(scores.get("source"))
    if evidence_score == "N/A":
        evidence_score = prior.get("evidence", evidence_score)
    if source_score == "N/A":
        source_score = prior.get("source", source_score)
    return {
        "id": row.get("id", ""),
        "origin": row.get("origin", ""),
        "type": row.get("type", ""),
        "chapter": chapter,
        "source_pages": ", ".join(str(page) for page in pages),
        "decision": decision,
        "reason": reason,
        "question": row.get("question", ""),
        "evidence": evidence_score,
        "source": source_score,
        "flags": ", ".join(row.get("flags", [])),
    }


def enrich_attempt_metadata(path, node_map, collection):
    attempts = read_jsonl(path)
    fallback_chunk_ids = {
        chunk_id
        for row in attempts
        if not row.get("chapter")
        and str(row.get("passage_id", "")).startswith("chroma:")
        for chunk_id in row["passage_id"][len("chroma:"):].split("|")
        if chunk_id
    }
    chunk_metadata = {}
    if fallback_chunk_ids:
        records = collection.get(
            ids=sorted(fallback_chunk_ids), include=["metadatas"]
        )
        chunk_metadata = dict(zip(records["ids"], records["metadatas"]))

    changed = False
    for row in attempts:
        if row.get("chapter"):
            continue
        passage_id = row.get("passage_id", "")
        if passage_id in node_map:
            source_metadata = metadata(node_map[passage_id])
            chapters = [source_metadata.get("chapter", "")]
            pages = source_metadata.get("pages", [])
        elif str(passage_id).startswith("chroma:"):
            sources = [
                chunk_metadata[chunk_id]
                for chunk_id in passage_id[len("chroma:"):].split("|")
                if chunk_id in chunk_metadata
            ]
            chapters = sorted({item.get("chapter", "") for item in sources if item.get("chapter")})
            pages = sorted({item.get("page") for item in sources if item.get("page") is not None})
        else:
            continue
        chapter = " | ".join(item for item in chapters if item)
        if chapter:
            row["chapter"] = chapter
            row["source_pages"] = pages
            changed = True
    if changed:
        upsert_jsonl(path, attempts, "generation_key")


def write_report(rows, decisions, prior_report, new_ids, node_map):
    report_rows = []
    raw_by_id = {row.get("id"): row for row in rows if row.get("id")}
    for candidate_id, row in raw_by_id.items():
        if candidate_id in decisions:
            state = decisions[candidate_id]
            decision = "kept" if state.get("decision") == "keep" else "dropped"
            row = state.get("row", row)
            conflicts = strict_reasons(row.get("question", ""))
            if row.get("origin") != "unanswerable" and row.get("type") != "unanswerable":
                actual_type = (
                    "explain"
                    if re.match(r"^(why|how)\b", row.get("question", "").strip(), re.I)
                    else "lookup"
                )
                if row.get("type") != actual_type:
                    conflicts.append(f"type implies {actual_type}, stored type is {row.get('type')}")
            reason = (
                "reviewed by user; preserved unchanged"
                + ("; conflicts: " + "; ".join(conflicts) if conflicts else "")
            )
        elif candidate_id in new_ids:
            is_flagged = bool(row.get("flags"))
            decision = "new / flagged" if is_flagged else "new"
            reason = (
                "passes automatic drops; awaiting review"
                + ("; " + "; ".join(row["flags"]) if is_flagged else "")
            )
        else:
            prior = prior_report.get(candidate_id, {})
            decision = prior.get("decision", "kept")
            reason = prior.get("reason", "existing candidate")
        report_rows.append(candidate_report_row(
            row, decision, reason, prior_report.get(candidate_id), node_map
        ))

    accepted_ids = set(raw_by_id)
    for attempt in read_jsonl(SINGLE_ATTEMPTS) + read_jsonl(UNANSWERABLE_ATTEMPTS):
        if attempt.get("status") not in {"dropped", "not_added"} or attempt.get("result_id") in accepted_ids:
            continue
        decision = "not added" if attempt.get("status") == "not_added" else "dropped"
        report_rows.append(candidate_report_row(
            attempt, decision, attempt.get("reason", "automatic validation"),
            prior_report.get(attempt.get("id")),
            node_map,
        ))

    lines = [
        "# Candidate filter report",
        "",
        "Reviewed decisions are copied from review_state.json and were not changed. "
        "New candidates are subject to the stricter automatic rules; flagged overlap is not an auto-drop. "
        "Dropped attempts are included.",
        "",
        "| ID | Origin | Type | Chapter | Source pages | Decision | Reason | Question | Evidence support | Full-source support | Flags |",
        "|---|---|---|---|---|---|---|---|---:|---:|---|",
    ]
    for item in report_rows:
        values = (
            item["id"], item["origin"], item["type"], item["chapter"],
            item["source_pages"], item["decision"], item["reason"],
            item["question"], item["evidence"], item["source"], item["flags"],
        )
        lines.append(
            "| " + " | ".join(
                str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
                for value in values
            ) + " |"
        )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Updated report rows: {len(report_rows)}")


def run_answerable_generation(llm, stats, graph, collection, existing_rows,
                              decisions, chapter_counts, revalidate_only=False):
    nodes = graph["nodes"]
    node_map = {node["id"]: node for node in nodes}
    new_rows = [
        row for row in read_jsonl(PLAIN_PATH)
        if row.get("generation_key", "").startswith("refresh-single:")
    ]
    accepted_ids = {row["generation_key"] for row in new_rows}
    attempts = read_jsonl(SINGLE_ATTEMPTS)
    attempts_by_key = {row.get("generation_key"): row for row in attempts}
    for row in list(new_rows):
        strict_conflicts = strict_reasons(row.get("question", ""))
        user_kept = decisions.get(row.get("id"), {}).get("decision") == "keep"
        if not strict_conflicts or user_kept:
            continue
        key = row["generation_key"]
        remove_jsonl_by_key(PLAIN_PATH, "generation_key", key)
        new_rows.remove(row)
        accepted_ids.discard(key)
        attempt = attempts_by_key.get(key)
        if attempt is None:
            attempt = {
                "id": attempt_id(key),
                "generation_key": key,
                "passage_id": (row.get("passage_ids") or [""])[0],
                "requested_type": row.get("requested_type", row.get("type", "lookup")),
                "origin": "synthetic",
            }
            attempts.append(attempt)
            attempts_by_key[key] = attempt
        attempt.update({
            "status": "dropped",
            "reason": "; ".join(strict_conflicts),
            "question": row.get("question", ""),
            "reference_answer": row.get("reference_answer", ""),
            "evidence": row.get("evidence", []),
            "support_scores": row.get("support_scores", {}),
            "flags": row.get("flags", []),
            "candidate": {},
        })
        upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
    accepted_explain = sum(row.get("type") == "explain" for row in new_rows)
    attempt_count = Counter()
    attempted_types = defaultdict(set)
    for row in attempts:
        passage_id = row.get("passage_id")
        if passage_id:
            attempt_count[passage_id] += 1
            attempted_types[passage_id].add(row.get("requested_type"))
    for row in attempts:
        if row.get("status") == "accepted" and row.get("candidate"):
            key = row["generation_key"]
            if key not in accepted_ids:
                append_once(PLAIN_PATH, row["candidate"], "generation_key")
                new_rows.append(row["candidate"])
                accepted_ids.add(key)

    base_rows = [
        row for row in existing_rows
        if not row.get("generation_key", "").startswith("refresh-single:")
    ]
    base_usage, _ = build_existing_maps(base_rows, node_map)
    all_current_rows = unique_existing(existing_rows + new_rows)
    usage, _ = build_existing_maps(all_current_rows, node_map)
    pending_attempts = [
        row for row in attempts if row.get("generation_key") not in accepted_ids
    ]
    by_passage = build_all_passage_rows(
        existing_rows + new_rows + pending_attempts, node_map
    )
    all_questions = list(existing_rows) + list(new_rows) + pending_attempts
    next_number = max(
        [int(match.group(1)) for row in read_jsonl(PLAIN_PATH)
         if (match := re.match(r"plain-(\d+)$", row.get("id", "")))]
        or [0]
    ) + 1
    next_number, recovered_explain = revalidate_saved_attempts(
        attempts, SINGLE_ATTEMPTS, node_map, all_questions, by_passage,
        usage, new_rows, accepted_ids, next_number,
    )
    accepted_explain += recovered_explain
    if revalidate_only:
        print(
            f"Offline revalidation saved {len(new_rows)} answerable candidates; "
            "no provider calls made."
        )
        return new_rows
    structured = llm.with_structured_output(PlainResult)
    total_attempts = 0
    explain_attempts = sum(row.get("requested_type") == "explain" for row in attempts)
    stop_generation = False

    ordered_nodes = chapter_balanced_nodes(nodes, usage, chapter_counts)
    waves = [ordered_nodes]
    extra_nodes = [
        node for node in ordered_nodes
        if base_usage[node["id"]] == 0
    ]
    if extra_nodes:
        waves.append(extra_nodes)

    for wave in waves:
        for node in wave:
            if len(new_rows) >= MAX_NEW_ANSWERABLE:
                break
            passage_id = node["id"]
            if usage[passage_id] >= 2:
                continue
            attempt_limit = max(0, 2 - base_usage[passage_id])
            if attempt_count[passage_id] >= attempt_limit:
                continue
            question_context = list(by_passage.get(passage_id, []))
            evidence_context = [
                sentence for row in question_context for sentence in row.get("evidence", [])
            ]
            desired_type = (
                "explain"
                if accepted_explain < TARGET_EXPLAIN and explain_attempts < 15
                else "lookup"
            )
            if desired_type in attempted_types[passage_id]:
                alternate = "lookup" if desired_type == "explain" else "explain"
                if alternate in attempted_types[passage_id]:
                    continue
                if (
                    alternate == "explain"
                    and (accepted_explain >= TARGET_EXPLAIN or explain_attempts >= 15)
                ):
                    continue
                desired_type = alternate
            generation_key = f"refresh-single:{passage_id}:{desired_type}"
            if generation_key in attempts_by_key:
                continue

            prompt = single_prompt(
                node["properties"]["page_content"],
                desired_type,
                [row.get("question", "") for row in question_context],
                evidence_context,
            )
            try:
                result = structured.invoke(prompt)
            except CallCapReached:
                print("Call cap reached; stopping answerable generation.")
                stop_generation = True
                break
            except ProviderStopped as error:
                print(f"Provider stopped safely: {redact(str(error))}")
                stop_generation = True
                break
            except Exception as error:
                attempt = {
                    "id": attempt_id(generation_key),
                    "generation_key": generation_key,
                    "passage_id": passage_id,
                    "requested_type": desired_type,
                    "status": "dropped",
                    "reason": f"model call error: {type(error).__name__}",
                    "question": "",
                    "origin": "synthetic",
                }
                attempts.append(attempt)
                attempts_by_key[generation_key] = attempt
                upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
                attempt_count[passage_id] += 1
                attempted_types[passage_id].add(desired_type)
                if desired_type == "explain":
                    explain_attempts += 1
                total_attempts += 1
                continue

            total_attempts += 1
            attempt_count[passage_id] += 1
            attempted_types[passage_id].add(desired_type)
            if desired_type == "explain":
                explain_attempts += 1
            if result.skip:
                attempt = {
                    "id": attempt_id(generation_key),
                    "generation_key": generation_key,
                    "passage_id": passage_id,
                    "requested_type": desired_type,
                    "status": "dropped",
                    "reason": "model skipped: " + result.skip_reason,
                    "question": result.question,
                    "origin": "synthetic",
                    "type": desired_type,
                }
                attempts.append(attempt)
                attempts_by_key[generation_key] = attempt
                upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
                continue

            passage = node["properties"]["page_content"]
            context_questions = [row.get("question", "") for row in question_context]
            context_evidence = {normalize(item) for item in evidence_context}
            question, scores, flags, reasons = validate_answerable(
                result, desired_type, passage, context_questions, context_evidence,
                question_context, all_questions,
            )
            candidate_id = f"plain-{next_number:05d}"
            candidate = make_candidate(
                result, question, scores, flags, node, desired_type, candidate_id
            )
            attempt = {
                "id": attempt_id(generation_key),
                "generation_key": generation_key,
                "passage_id": passage_id,
                "requested_type": desired_type,
                "status": "dropped" if reasons else "accepted",
                "reason": "; ".join(reasons) if reasons else "",
                "question": question,
                "reference_answer": result.reference_answer,
                "evidence": result.evidence,
                "type": candidate["type"],
                "origin": "synthetic",
                "support_scores": scores,
                "flags": flags,
                "candidate": candidate if not reasons else {},
            }
            if reasons:
                attempts.append(attempt)
                attempts_by_key[generation_key] = attempt
                upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
                all_questions.append(attempt)
                by_passage[passage_id].append(attempt)
                continue

            if append_once(PLAIN_PATH, candidate, "generation_key"):
                new_rows.append(candidate)
                accepted_ids.add(generation_key)
                next_number += 1
                usage[passage_id] += 1
                if candidate["type"] == "explain":
                    accepted_explain += 1
                all_questions.append(candidate)
                by_passage[passage_id].append(candidate)
            attempts.append(attempt)
            attempts_by_key[generation_key] = attempt
            upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
        if stop_generation or len(new_rows) >= MAX_NEW_ANSWERABLE:
            break

    extra_passages_built = 0
    if len(new_rows) < MAX_NEW_ANSWERABLE and not stop_generation:
        fallback = fallback_passages(collection, node_map, existing_rows + new_rows)
        extra_passages_built = len(fallback)
        if fallback:
            print(f"Built {len(fallback)} extra Chroma passages for fallback.")
        for node in fallback:
            if len(new_rows) >= MAX_NEW_ANSWERABLE or stop_generation:
                break
            request_type = (
                "explain"
                if accepted_explain < TARGET_EXPLAIN and explain_attempts < 15
                else "lookup"
            )
            generation_key = f"refresh-single:{node['id']}:{request_type}"
            if generation_key in attempts_by_key:
                continue
            if request_type == "explain" and explain_attempts >= 15:
                continue
            try:
                prompt = single_prompt(node["properties"]["page_content"], request_type)
                result = structured.invoke(prompt)
            except CallCapReached:
                print("Call cap reached during Chroma fallback; stopping.")
                stop_generation = True
                break
            except ProviderStopped:
                print("Provider stopped safely during Chroma fallback.")
                stop_generation = True
                break
            except Exception as error:
                attempt = {
                    "id": attempt_id(generation_key),
                    "generation_key": generation_key,
                    "passage_id": node["id"],
                    "requested_type": request_type,
                    "status": "dropped",
                    "reason": f"model call error: {type(error).__name__}",
                    "question": "",
                    "origin": "synthetic",
                }
                upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
                attempts_by_key[generation_key] = attempt
                continue
            total_attempts += 1
            if request_type == "explain":
                explain_attempts += 1
            if result.skip:
                reason = "model skipped: " + result.skip_reason
                question, scores, flags = result.question, {"evidence": None, "source": None}, []
            else:
                question, scores, flags, reasons = validate_answerable(
                    result, request_type, node["properties"]["page_content"], [], set(), [], all_questions
                )
                reason = "; ".join(reasons)
            candidate_id = f"plain-{next_number:05d}"
            candidate = make_candidate(result, question, scores, flags, node, request_type, candidate_id)
            attempt = {
                "id": attempt_id(generation_key),
                "generation_key": generation_key,
                "passage_id": node["id"],
                "requested_type": request_type,
                "status": "dropped" if reason else "accepted",
                "reason": reason,
                "question": question,
                "reference_answer": result.reference_answer,
                "evidence": result.evidence,
                "type": candidate["type"],
                "origin": "synthetic",
                "support_scores": scores,
                "flags": flags,
                "candidate": candidate if not reason else {},
            }
            upsert_jsonl(SINGLE_ATTEMPTS, [attempt], "generation_key")
            attempts_by_key[generation_key] = attempt
            if not reason and append_once(PLAIN_PATH, candidate, "generation_key"):
                new_rows.append(candidate)
                next_number += 1
                if candidate["type"] == "explain":
                    accepted_explain += 1
            all_questions.append(candidate if not reason else attempt)
    print(
        f"Answerable generation: saved {len(new_rows)} of {MAX_NEW_ANSWERABLE}; "
        f"new explain {sum(row.get('type') == 'explain' for row in new_rows)}; "
        f"calls attempted {total_attempts}; extra passages built {extra_passages_built}."
    )
    return new_rows


def main(revalidate_only=False):
    graph, collection, chunks = load_graph_and_collection()
    nodes = graph["nodes"]
    node_map = {node["id"]: node for node in nodes}
    decisions = read_review()
    existing_rows = all_existing_rows()
    kept, kept_unanswerable, realistic_count, chapter_counts, usage, _ = status_report(
        existing_rows, node_map, decisions
    )
    prior_report = read_prior_report()
    pdf_pages = load_pdf_pages()
    chapter_titles = sorted({
        metadata(node).get("chapter", "")
        for node in nodes
        if metadata(node).get("chapter")
    })

    llm, _, stats = build_models(cache_only=revalidate_only)
    added_unanswerables, new_answerable = 0, []
    try:
        if not revalidate_only:
            added_unanswerables = append_unanswerable_candidates(
                llm, stats, existing_rows, kept_unanswerable, realistic_count,
                chapter_titles, chunks, pdf_pages,
            )
        existing_rows = all_existing_rows()
        new_answerable = run_answerable_generation(
            llm, stats, graph, collection, existing_rows, decisions, chapter_counts,
            revalidate_only=revalidate_only,
        )
    except CallCapReached:
        added_unanswerables, new_answerable = 0, []
        print("Call cap reached; saved work is retained for a later run.")
    except ProviderStopped as error:
        print(f"Provider stopped safely: {redact(str(error))}")
    except Exception as error:
        print(f"Stopped after {type(error).__name__}; error details redacted.")
        existing_rows = all_existing_rows()

    stats.report()
    print(f"Calls remaining under per-run cap: {max(0, stats.max_calls - stats.calls)}")
    print("Provider daily remaining quota cannot be inferred from local settings.")
    print(f"New unanswerable candidates saved this run: {added_unanswerables}")
    new_ids = {
        row["id"] for row in read_jsonl(PLAIN_PATH)
        if row.get("generation_key", "").startswith("refresh-single:")
    }
    new_ids.update(
        row["id"] for row in read_jsonl(UNANSWERABLE_PATH)
        if row.get("origin") == "unanswerable"
    )
    report_rows = load_base_candidate_sources()
    enrich_attempt_metadata(SINGLE_ATTEMPTS, node_map, collection)
    write_report(
        report_rows,
        decisions,
        prior_report,
        new_ids,
        node_map,
    )
    new_answerable_rows = [
        row for row in read_jsonl(PLAIN_PATH)
        if row.get("generation_key", "").startswith("refresh-single:")
    ]
    for row in new_answerable_rows:
        print(json.dumps({
            "question": row["question"],
            "type": row["type"],
            "chapter": row["chapter"],
            "evidence_support": support_format(row["support_scores"]["evidence"]),
            "full_source_support": support_format(row["support_scores"]["source"]),
            "flags": row["flags"],
        }, ensure_ascii=False))
    for row in read_jsonl(UNANSWERABLE_PATH):
        if row.get("id") not in new_ids:
            continue
        print(json.dumps({
            "question": row["question"],
            "type": row["type"],
            "chapter": row.get("chapter", ""),
            "evidence_support": "N/A",
            "full_source_support": "N/A",
            "flags": row.get("flags", []),
        }, ensure_ascii=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--revalidate-only",
        action="store_true",
        help="revalidate persisted model outputs while blocking provider requests",
    )
    main(revalidate_only=parser.parse_args().revalidate_only)
