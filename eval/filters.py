"""Filter evaluation candidates and report lexical support transparently."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import chromadb
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
from eval.gen_plain import question_evidence_overlap
from eval.support import support_scores
from eval.textutil import normalize

DATA = ROOT / "eval" / "data"
RAW_FILES = (
    DATA / "ragas_raw.jsonl",
    DATA / "plain_raw.jsonl",
    DATA / "unanswerable_raw.jsonl",
)
FILTERED = DATA / "ragas_filtered.jsonl"
REPORT = DATA / "filter_report.md"
CODE_RE = re.compile(r"(?:```|;|==|=>|def\s|class\s|import\s|select\s|<\w+>|\.py\b)")
ODD_RE = re.compile(
    r"\b(?:durink|teh|recieve|wierd|definately|seperately)\b", re.I
)
SLANG_RE = re.compile(r"\b(?:u|dat)\b|what\s+u\s+say", re.I)
REFERENCE_RE = re.compile(
    r"\b(?:figure\s+\d+|table\s+\d+|listing|the code above|this code snippet)\b",
    re.I,
)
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


def load_rows():
    rows = []
    for path in RAW_FILES:
        if path.exists():
            rows.extend(
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
    return rows


def load_sources():
    with (DATA / "kg.json").open("r", encoding="utf-8") as source:
        graph = json.load(source)
    nodes = {
        node["id"]: node["properties"]["page_content"]
        for node in graph["nodes"]
    }
    collection = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(
        config.COLLECTION_NAME
    )
    records = collection.get(where={"is_exercise": False}, include=["documents", "metadatas"])
    chunks = list(zip(records["documents"], records["metadatas"]))
    return nodes, chunks


def source_texts(row, nodes, chunks):
    if row.get("origin") == "unanswerable":
        return []
    passage_ids = row.get("passage_ids", [])
    identified = [nodes[item] for item in passage_ids if item in nodes]
    if identified:
        return identified

    pages = set(row.get("source_pages", []))
    chapter = row.get("chapter", "")
    book_id = row.get("book_id", "")

    def in_scope(metadata):
        if pages and metadata.get("page") not in pages:
            return False
        if chapter and metadata.get("chapter") not in chapter.split(" | "):
            return False
        if book_id and metadata.get("book_id") and metadata["book_id"] != book_id:
            return False
        return True

    evidence = [normalize(item) for item in row.get("evidence", []) if normalize(item)]
    matched = [
        text for text, metadata in chunks
        if in_scope(metadata)
        and any(sentence in normalize(text) for sentence in evidence)
    ]

    fallback = []
    for text, metadata in chunks:
        if not in_scope(metadata):
            continue
        if pages or chapter:
            fallback.append(text)
    return list(dict.fromkeys(matched + fallback))


def is_code_like(text):
    symbols = sum(not char.isalnum() and not char.isspace() for char in text)
    return bool(CODE_RE.search(text) or symbols / max(1, len(text)) > 0.12)


def score_text(score):
    return "N/A" if score is None else f"{score:.0%}"


def report_cell(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def main():
    rows = load_rows()
    nodes, chunks = load_sources()
    kept = []
    seen_questions = set()
    seen_evidence = set()
    report_rows = []

    for row in rows:
        reasons = []
        flags = []
        question = normalize(row.get("question", ""))
        answer = row.get("reference_answer", "")
        evidence = row.get("evidence", [])
        contexts = source_texts(row, nodes, chunks)
        scores = support_scores(answer, evidence, contexts)

        if len(normalize(answer).split()) < 4:
            reasons.append("empty or very short answer")
        if len(question.split()) < 5:
            reasons.append("very short question")
        if STRICT_RE.search(row.get("question", "")):
            reasons.append("banned wording or URL")
        if WHERE_ACCESS_RE.search(row.get("question", "")):
            reasons.append("asks where something can be accessed")
        if DEFINITION_TERM_RE.search(row.get("question", "")):
            reasons.append("describes a definition and asks for its term")
        if VAGUE_CONTEXT_RE.search(row.get("question", "").strip()):
            reasons.append("question does not name a standalone concept")
        if SLANG_RE.search(row.get("question", "")):
            reasons.append("casual slang")
        if any(fuzz.ratio(question, normalize(item["question"])) >= 92 for item in kept):
            reasons.append("near duplicate question")
        if question in seen_questions:
            reasons.append("normalized duplicate question")

        if scores["source"] is not None and scores["source"] < 0.5:
            reasons.append("less than 50% of answer key terms found in full source")
        else:
            if scores["evidence"] is not None and scores["evidence"] < 0.5:
                flags.append("evidence sentences cover less than 50% of answer key terms")
            if evidence and scores["source"] is None:
                flags.append("full source context unavailable; support not scored")

        if evidence and contexts:
            missing = [
                sentence for sentence in evidence
                if not any(normalize(sentence) in normalize(text) for text in contexts)
            ]
            if missing:
                reasons.append("evidence not found in its full source passage")

        if evidence and question_evidence_overlap(row.get("question", ""), evidence) > 0.5:
            flags.append("question shares over 50% of its words with evidence")
        repeated_evidence = {
            normalize(sentence) for sentence in evidence
        } & seen_evidence
        if repeated_evidence:
            reasons.append("evidence sentence reused")

        combined = row.get("question", "") + " " + answer
        if is_code_like(combined):
            flags.append("code-like")
        if ODD_RE.search(row.get("question", "")):
            flags.append("odd spelling")
        if REFERENCE_RE.search(row.get("question", "")):
            flags.append("references code, figure, or table")
        if ODD_RE.search(row.get("question", "")) and len(flags) > 1:
            reasons.append("odd spelling plus another flag")

        if reasons:
            decision = "dropped"
            reason = "; ".join(dict.fromkeys(reasons + flags))
        elif flags:
            decision = "flagged"
            reason = "; ".join(dict.fromkeys(flags))
        else:
            decision = "kept"
            reason = "none"

        row["support_scores"] = scores
        row["flags"] = list(dict.fromkeys(flags))
        if decision != "dropped":
            kept.append(row)
            seen_questions.add(question)
            seen_evidence.update(normalize(sentence) for sentence in evidence)

        report_rows.append({
            "id": row.get("id", ""),
            "origin": row.get("origin", ""),
            "type": row.get("type", ""),
            "decision": decision,
            "reason": reason,
            "question": row.get("question", ""),
            "evidence_score": score_text(scores["evidence"]),
            "source_score": score_text(scores["source"]),
        })

    FILTERED.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept),
        encoding="utf-8",
    )
    lines = [
        "# Candidate filter report",
        "",
        "Support scores are stemmed key-term coverage after normalization and stop-word removal. "
        "Candidates are dropped for low full-source support (<50%); low evidence-sentence support "
        "alone is flagged. Unanswerable items have no source/evidence score.",
        "",
        "The raw Ragas rows do not contain `reference_contexts`. For those rows, full non-exercise "
        "Chroma chunks were reconstructed by matching exact normalized evidence sentences, with "
        "chapter/page metadata as fallback.",
        "",
        "| ID | Origin | Type | Decision | Reason | Question | Evidence support | Full-source support |",
        "|---|---|---|---|---|---|---:|---:|",
    ]
    for item in report_rows:
        lines.append(
            "| " + " | ".join(report_cell(item[key]) for key in (
                "id", "origin", "type", "decision", "reason", "question",
                "evidence_score", "source_score",
            )) + " |"
        )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    counts = Counter(item["decision"] for item in report_rows)
    print(f"Candidates: {len(report_rows)}; decisions: {dict(counts)}")
    print(f"Kept by type: {dict(Counter(row.get('type', '') for row in kept))}")
    print(f"Kept by origin: {dict(Counter(row.get('origin', '') for row in kept))}")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
