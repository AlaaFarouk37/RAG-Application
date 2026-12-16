"""Generate synthetic questions sequentially with plain LangChain."""

import argparse
import json
import os
import random
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

import httpx
from pydantic import BaseModel
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.gen_plain_prompts import pair_prompt, single_prompt
from eval.llm import build_models, CallCapReached, ProviderStopped, CacheMiss
from eval.support import support_scores
from eval.textutil import normalize

DATA = ROOT / "eval" / "data"
KG = DATA / "kg.json"
OUT = DATA / "plain_raw.jsonl"
HEADER_RE = re.compile(
    r"(?:access\s+for\s+free\s+at\s+openstax\.org|"
    r"\d+\s*[•]\s*check\s+your\s+understanding\s+questions\s+\d+)",
    re.I,
)


class PlainResult(BaseModel):
    skip: bool
    skip_reason: str
    question: str
    reference_answer: str
    evidence: list[str]
    why_both_needed: str
    shared_concept: str


def precheck(text):
    compact = "".join(char for char in text if not char.isspace())
    symbol_share = sum(char in string.punctuation for char in compact) / max(1, len(compact))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    list_share = sum(bool(re.match(r"^\s*(?:[-*•▪]|\d+[.)])", line)) for line in lines) / max(1, len(lines))
    headers = list(HEADER_RE.finditer(text))
    header_share = sum(match.end() - match.start() for match in headers) / max(1, len(text))
    if symbol_share > 0.18:
        return False, "mostly symbols"
    if list_share > 0.60:
        return False, "mostly a list"
    if text.casefold().count("|") >= 3 or text.casefold().count("\t") >= 3:
        return False, "mostly a table"
    if re.search(r"\b(index|references|bibliography|table of contents)\b", text[:180], re.I):
        return False, "references or table of contents"
    if header_share > 0.25:
        return False, "more than 25 percent running headers or footers"
    return True, ""


def metadata(node):
    return node["properties"]["document_metadata"]


def evidence_found(evidence, passage):
    passage_norm = normalize(passage)
    return all(normalize(sentence) in passage_norm
               for sentence in evidence)


def words(text):
    return re.findall(r"\b[\w'-]+\b", normalize(text))


def question_evidence_overlap(question, evidence):
    stop = {"a", "an", "the", "of", "to", "and", "or", "for", "in", "on", "what",
            "which", "how", "why", "does", "do", "is", "are", "with", "that"}
    question_words = [word for word in words(question) if word not in stop]
    evidence_words = set(words(" ".join(evidence)))
    if not question_words:
        return 0.0
    return sum(word in evidence_words for word in question_words) / len(question_words)


def support_check(answer, passages):
    score = support_scores(answer, passages, passages)["source"]
    missing_fraction = None if score is None else 1.0 - score
    return score is not None and score >= 0.5, missing_fraction


def remove_unsupported_in_topics(question, passages):
    source = normalize(" ".join(passages))
    pattern = re.compile(r"\s+in\s+([a-z][a-z -]{1,35}?)(?=[?.,;:]|$)", re.I)
    while True:
        match = pattern.search(question)
        if not match:
            return question
        phrase = normalize(match.group(0).strip())
        if phrase in source:
            return question
        question = question[:match.start()] + question[match.end():]


def smoke_support_report(existing_rows):
    smoke_ids = {f"plain-{index:05d}" for index in (5, 6, 9, 10)}
    for row in existing_rows:
        if row.get("id") not in smoke_ids:
            continue
        supported, missing = support_check(
            row.get("reference_answer", ""), row.get("evidence", [])
        )
        print(
            f"Smoke support check {row['id']}: "
            f"{'supported' if supported else 'DROP'}; "
            f"{missing:.0%} answer keywords missing from evidence"
        )


def load_existing():
    rows = []
    for path in (OUT, DATA / "ragas_raw.jsonl"):
        if path.exists():
            with path.open("r", encoding="utf-8") as source:
                rows.extend(json.loads(line) for line in source if line.strip())
    return rows


def append(row):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")


def candidate(result, kind, nodes, index):
    meta = [metadata(node) for node in nodes]
    all_pages = sorted({page for item in meta for page in item.get("pages", [])})
    all_chapters = sorted({item.get("chapter", "") for item in meta if item.get("chapter")})
    question = result.question.strip()
    final_type = "synthesis" if kind == "pair" else (
        "explain" if re.match(r"^(why|how)\b", question, re.I) else "lookup"
    )
    scores = support_scores(
        result.reference_answer,
        result.evidence,
        [node["properties"]["page_content"] for node in nodes],
    )
    return {
        "id": f"plain-{index:05d}",
        "question": result.question,
        "reference_answer": result.reference_answer,
        "type": final_type,
        "passage_ids": [node["id"] for node in nodes],
        "why_both_needed": result.why_both_needed if kind == "pair" else "",
        "shared_concept": result.shared_concept if kind == "pair" else "",
        "generation_key": "|".join(sorted(node["id"] for node in nodes)) + f":{kind}",
        "support_scores": scores,
        "flags": (
            ["evidence sentences cover less than 50% of answer key terms"]
            if scores["evidence"] is not None and scores["evidence"] < 0.5
            else []
        ),
        "book_id": meta[0].get("book_id", ""),
        "chapter": " | ".join(all_chapters),
        "source_pages": all_pages,
        "evidence": result.evidence,
        "origin": "synthetic",
        "split": "heldout" if index % 10 in (7, 8, 9, 0) else "dev",
        "generator_model": os.getenv("EVAL_LLM_MODEL", ""),
        "synthesizer": "plain_langchain",
    }


def redact(message):
    key = os.getenv("EVAL_LLM_API_KEY")
    return message.replace(key, "<redacted>") if key else message


def select_single_nodes(nodes, existing_rows, target=30):
    by_chapter = defaultdict(list)
    for node in nodes:
        if precheck(node["properties"]["page_content"])[0]:
            by_chapter[metadata(node).get("chapter", "")].append(node)
    used_passage_ids = set()
    used_chunk_ids = set()
    for row in existing_rows:
        used_passage_ids.update(row.get("passage_ids", []))
        for evidence in row.get("evidence", []):
            evidence_norm = normalize(evidence)
            for node in nodes:
                if evidence_norm and evidence_norm in normalize(node["properties"]["page_content"]):
                    used_passage_ids.add(node["id"])
                    used_chunk_ids.update(metadata(node).get("chunk_ids", []))

    rng = random.Random(42)
    chapters = sorted(by_chapter)
    singles = []
    while len(singles) < target:
        progress = False
        for chapter in chapters:
            pool = by_chapter[chapter]
            pool = [node for node in pool if node not in singles]
            pool = [
                node for node in pool
                if node["id"] not in used_passage_ids
                and not (used_chunk_ids & set(metadata(node).get("chunk_ids", [])))
            ]
            if pool:
                singles.append(rng.choice(pool))
                progress = True
            if len(singles) == target:
                break
        if not progress:
            break
    return singles


def revalidate_cached_singles(nodes, all_rows):
    # Exclude this batch's saved rows to recreate the original passage selection.
    saved_rows = [row for row in all_rows if row.get("generation_key")]
    existing_rows = [row for row in all_rows if not row.get("generation_key")]
    saved_keys = {row["generation_key"] for row in saved_rows}
    singles = select_single_nodes(nodes, existing_rows)
    print(f"Cached single passages selected: {len(singles)}")

    llm, _, stats = build_models(cache_only=True)
    structured = llm.with_structured_output(PlainResult)
    existing_evidence = {
        normalize(sentence)
        for row in existing_rows
        for sentence in row.get("evidence", [])
    }
    accepted_new, accepted_saved, skipped = 0, 0, 0
    rejected = Counter()
    cache_misses = 0
    for index, node in enumerate(singles):
        kind = "explain" if index % 2 else "lookup"
        generation_key = f"{node['id']}:{kind}"
        passage = node["properties"]["page_content"]
        try:
            result = structured.invoke(single_prompt(passage, kind))
        except CacheMiss:
            cache_misses += 1
            print("Cache miss: blocked before HTTP; stopping cached revalidation.")
            break
        except Exception as error:
            rejected[f"cached output error: {type(error).__name__}"] += 1
            continue
        if result.skip:
            skipped += 1
            continue
        question = remove_unsupported_in_topics(result.question.strip(), [passage])
        reason = None
        if kind == "explain" and not re.match(r"^(why|how)\b", question, re.I):
            reason = "explain question does not start with why/how"
        elif question_evidence_overlap(result.question, result.evidence) > 0.50:
            reason = "question copies over 50% of evidence words"
        elif any(
            fuzz.ratio(normalize(result.question), normalize(row["question"])) >= 92
            for row in existing_rows
        ):
            reason = "near-duplicate question"
        elif {normalize(item) for item in result.evidence} & existing_evidence:
            reason = "evidence sentence reused"
        elif any(
            normalize(sentence) in normalize(other)
            for sentence in result.evidence
            for other in result.evidence
            if normalize(sentence) != normalize(other)
        ):
            reason = "evidence sentences are duplicates"
        elif len(result.evidence) not in (1, 2, 3):
            reason = "invalid evidence count"
        elif any(
            normalize(sentence) not in normalize(passage)
            for sentence in result.evidence
        ):
            reason = "evidence not found in passage"

        scores = support_scores(result.reference_answer, result.evidence, [passage])
        if reason is None and scores["source"] is not None and scores["source"] < 0.5:
            reason = "less than 50% of answer key terms found in full passage"
        if reason:
            rejected[reason] += 1
            continue

        if generation_key in saved_keys:
            accepted_saved += 1
        else:
            accepted_new += 1
        existing_rows.append({"question": question, "evidence": result.evidence})
        existing_evidence.update(normalize(item) for item in result.evidence)

    print(
        f"Revalidation: attempted {len(singles)}; newly accepted from prior rejects "
        f"{accepted_new}; previously saved still pass {accepted_saved}; skipped {skipped}; "
        f"rejected {sum(rejected.values())}; reasons {dict(rejected)}"
    )
    print(
        f"Cache-only totals: cache hits {stats.cache_hits}; provider HTTP requests "
        f"{stats.calls}; blocked cache misses {cache_misses}"
    )
    stats.report()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("singles", "pairs", "all"), default="all")
    parser.add_argument("--revalidate-cached-singles", action="store_true")
    args = parser.parse_args()
    with KG.open("r", encoding="utf-8") as source:
        graph = json.load(source)
    nodes = graph["nodes"]
    if args.revalidate_cached_singles:
        revalidate_cached_singles(nodes, load_existing())
        return
    eligible, skip_counts = [], Counter()
    by_chapter = defaultdict(list)
    for node in nodes:
        ok, reason = precheck(node["properties"]["page_content"])
        if ok:
            meta = metadata(node)
            by_chapter[meta.get("chapter", "")].append(node)
            eligible.append(node)
        else:
            skip_counts[reason] += 1
    print(f"Pre-check skipped {sum(skip_counts.values())}: {dict(skip_counts)}")

    existing_rows = load_existing()
    smoke_support_report(existing_rows)
    single_target = 30 if args.phase in {"singles", "all"} else 0
    singles = select_single_nodes(nodes, existing_rows, single_target)

    relationships = sorted(
        (rel for rel in graph["relationships"]
         if rel.get("type") == "entities_overlap"
         and rel.get("source") and rel.get("target")),
        key=lambda rel: max(
            (value for value in rel.get("properties", {}).values()
             if isinstance(value, (int, float))),
            default=0,
        ),
        reverse=True,
    )
    node_map = {node["id"]: node for node in nodes}
    pairs, used = [], set()
    pair_target = 6 if args.phase in {"pairs", "all"} else 0
    new_single_ids = {node["id"] for node in singles}
    unavailable_for_pairs = used_passage_ids | new_single_ids
    eligible_pair_keys = set()
    for rel in relationships:
        a, b = node_map.get(rel["source"]), node_map.get(rel["target"])
        if not a or not b or metadata(a).get("chapter") == metadata(b).get("chapter"):
            continue
        if not precheck(a["properties"]["page_content"])[0] or not precheck(b["properties"]["page_content"])[0]:
            continue
        if set(metadata(a).get("chunk_ids", [])) & set(metadata(b).get("chunk_ids", [])):
            continue
        eligible_pair_keys.add(tuple(sorted((a["id"], b["id"]))))
    print(
        "Eligible different-chapter entities_overlap relationships: "
        f"{len(eligible_pair_keys)}"
    )
    for rel in relationships:
        a, b = node_map.get(rel["source"]), node_map.get(rel["target"])
        if not a or not b or a["id"] in used or b["id"] in used:
            continue
        if a["id"] in unavailable_for_pairs or b["id"] in unavailable_for_pairs:
            continue
        if metadata(a).get("chapter") == metadata(b).get("chapter"):
            continue
        if not precheck(a["properties"]["page_content"])[0] or not precheck(b["properties"]["page_content"])[0]:
            continue
        ids_a = set(metadata(a).get("chunk_ids", []))
        ids_b = set(metadata(b).get("chunk_ids", []))
        if ids_a & ids_b:
            continue
        pairs.append((a, b))
        used.update((a["id"], b["id"]))
        if len(pairs) == pair_target:
            break
    if len(pairs) < pair_target:
        print(f"Selected {len(pairs)} eligible different-chapter entity-overlap pairs.")

    llm, _, stats = build_models()
    structured = llm.with_structured_output(PlainResult)
    calls, skipped, dropped = 0, 0, 0
    existing_after = []
    if OUT.exists():
        with OUT.open("r", encoding="utf-8") as source:
            existing_after = [json.loads(line) for line in source if line.strip()]
    index = len(existing_after)
    existing_keys = {
        row.get(
            "generation_key",
            "|".join(sorted(row.get("passage_ids", []))) + f":{row.get('requested_type', row.get('type', ''))}",
        )
        for row in existing_after
    }
    existing_evidence = {
        normalize(sentence)
        for row in existing_rows
        for sentence in row.get("evidence", [])
    }
    jobs = [(node, "explain" if i % 2 else "lookup") for i, node in enumerate(singles)]
    jobs += [(list(pair), "pair") for pair in pairs]
    for job_index, job in enumerate(jobs):
        is_pair = job[1] == "pair"
        nodes = job[0] if is_pair else [job[0]]
        kind = job[1]
        passage_ids = tuple(sorted(node["id"] for node in nodes))
        key_type = "pair" if is_pair else kind
        generation_key = "|".join(passage_ids) + f":{key_type}"
        if generation_key in existing_keys:
            continue
        passages = [node["properties"]["page_content"] for node in nodes]
        prompt = pair_prompt(passages[0], passages[1], metadata(nodes[0]), metadata(nodes[1])) if is_pair else single_prompt(passages[0], kind)
        try:
            calls += 1
            result = structured.invoke(prompt)
        except (CallCapReached, ProviderStopped) as error:
            print(f"Stopped safely: {error}")
            break
        except httpx.TimeoutException:
            print("Hung call timed out; continuing would risk quota.")
            dropped += 1
            break
        except Exception as error:
            print(f"Call failed: {type(error).__name__}: {redact(str(error))[:300]}")
            dropped += 1
            continue
        if result.skip:
            skipped += 1
            print(f"Skipped by model: {result.skip_reason}")
            continue
        final_question = result.question.strip()
        if not is_pair:
            final_question = remove_unsupported_in_topics(final_question, passages)
        question_type = "synthesis" if is_pair else (
            "explain" if re.match(r"^(why|how)\b", final_question, re.I) else "lookup"
        )
        if not is_pair and kind == "explain" and question_type != "explain":
            dropped += 1
            print("Dropped: requested explain question did not start with why/how")
            continue
        if question_evidence_overlap(result.question, result.evidence) > 0.50:
            dropped += 1
            print("Dropped: question copies more than 50 percent of evidence words")
            continue
        if any(fuzz.ratio(normalize(result.question),
                          normalize(row["question"])) >= 92
               for row in existing_rows):
            dropped += 1
            print("Dropped: near-duplicate question")
            continue
        normalized_evidence = {normalize(sentence) for sentence in result.evidence}
        if normalized_evidence & existing_evidence:
            dropped += 1
            print("Dropped: evidence sentence reused")
            continue
        if any(normalize(sentence) in normalize(other)
               for sentence in result.evidence
               for other in result.evidence if normalize(sentence) != normalize(other)):
            dropped += 1
            print("Dropped: evidence sentences are duplicates")
            continue
        valid_count = len(result.evidence) != 2 if is_pair else len(result.evidence) not in (1, 2, 3)
        if valid_count:
            dropped += 1
            print("Dropped: evidence count is invalid")
            continue
        evidence_ok = (evidence_found(result.evidence, passages[0]) if is_pair else evidence_found(result.evidence, passages[0]))
        if is_pair:
            evidence_ok = evidence_found([result.evidence[0]], passages[0]) and evidence_found([result.evidence[1]], passages[1])
            if metadata(nodes[0]).get("chapter") == metadata(nodes[1]).get("chapter"):
                evidence_ok = False
            if evidence_found([result.evidence[0]], passages[1]) or evidence_found([result.evidence[1]], passages[0]):
                evidence_ok = False
            if not result.why_both_needed.strip():
                evidence_ok = False
            shared = normalize(result.shared_concept.strip())
            if not shared or shared not in normalize(passages[0]) or shared not in normalize(passages[1]) or shared not in normalize(final_question):
                evidence_ok = False
        if not evidence_ok:
            dropped += 1
            print("Dropped: evidence not found in its passage")
            continue
        scores = support_scores(
            result.reference_answer, result.evidence, passages
        )
        if scores["source"] is not None and scores["source"] < 0.5:
            dropped += 1
            print(
                f"Dropped: only {scores['source']:.0%} of answer key terms found "
                "in the full source passage(s)"
            )
            continue
        index += 1
        result = result.model_copy(update={"question": final_question})
        row = candidate(result, kind, nodes, index)
        row["requested_type"] = key_type
        if scores["evidence"] is not None and scores["evidence"] < 0.5:
            row["flags"] = [
                "evidence sentences cover less than 50% of answer key terms"
            ]
        append(row)
        existing_keys.add(generation_key)
        existing_rows.append(row)
        existing_evidence.update(normalize(sentence) for sentence in result.evidence)
        print(json.dumps({
            "question": row["question"], "reference_answer": row["reference_answer"],
            "evidence": row["evidence"], "chapter": row["chapter"], "source_pages": row["source_pages"],
            "passage_ids": row["passage_ids"], "type": row["type"],
            "why_both_needed": row["why_both_needed"],
        }, ensure_ascii=False))
    print(f"Calls used: {calls}; skipped: {skipped}; dropped: {dropped}")
    stats.report()


if __name__ == "__main__":
    main()
