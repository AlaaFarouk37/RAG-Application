import json
from pathlib import Path

from eval.gen_plain import (
    evidence_found,
    question_evidence_overlap,
    remove_unsupported_in_topics,
    support_check,
)
from eval.support import support_scores


def test_evidence_requires_exact_normalized_substring():
    passage = "An information system typically consists of people, data, procedures, hardware, and software."
    assert evidence_found(
        ["an information system typically consists of people , data , procedures , hardware , and software ."],
        passage,
    )
    assert not evidence_found(["This claim is not in the passage."], passage)


def test_support_check_uses_fifty_percent_key_term_threshold():
    answer = (
        "Encryption protects data in transit. Training improves adoption. "
        "Backups preserve service availability."
    )
    assert not support_check(answer, ["Encryption protects data in transit."])[0]
    assert support_check(
        answer,
        [
            "Encryption protects data in transit.",
            "Training improves adoption.",
            "Backups preserve service availability.",
        ],
    )[0]


def test_unsupported_in_topic_is_removed():
    assert remove_unsupported_in_topics(
        "How does AI help in health care?",
        ["AI detects unusual patterns in financial transactions."],
    ) == "How does AI help?"
    question = "How does AI help in health care?"
    assert remove_unsupported_in_topics(question, [question]) == question


def test_question_evidence_overlap_measures_content_words():
    assert question_evidence_overlap(
        "What encryption data transit details matter?",
        ["Encryption protects data in transit."],
    ) > 0.5


def test_plain_00009_mobile_computing_support_uses_full_passage():
    data = Path(__file__).parent / "data"
    rows = [
        json.loads(line)
        for line in (data / "plain_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    row = next(item for item in rows if item["id"] == "plain-00009")
    graph = json.loads((data / "kg.json").read_text(encoding="utf-8"))
    nodes = {
        node["id"]: node["properties"]["page_content"]
        for node in graph["nodes"]
    }
    source = [nodes[item] for item in row["passage_ids"]]
    scores = support_scores(row["reference_answer"], row["evidence"], source)
    assert scores["source"] is not None
    assert 1 - scores["source"] < 0.4


def test_support_tokenization_handles_colons_and_parentheses():
    answer = (
        "The system has three components: software (applications), "
        "hardware (devices), and infrastructure (networks)."
    )
    evidence = [
        "The system includes three components, software (applications), "
        "hardware (devices), and infrastructure (networks)."
    ]
    scores = support_scores(answer, evidence, evidence)
    assert scores == {"evidence": 1.0, "source": 1.0}


def test_missing_source_context_is_not_zero_support():
    assert support_scores("I do not know from these documents.", [], []) == {
        "evidence": None,
        "source": None,
    }
