from eval import refresh_candidates as refresh
from collections import Counter, defaultdict


def test_strict_rules_catch_banned_sources_urls_and_slang():
    assert refresh.strict_reasons(
        "According to the passage, what did LinkedIn show?"
    )
    assert refresh.strict_reasons("Where can students access the tool?")
    assert refresh.strict_reasons("What u say about the tool?")
    assert refresh.strict_reasons("What is the term for this standard?")
    assert refresh.strict_reasons("What are the stages involved?")
    assert refresh.strict_reasons("What are the three distinct eras?")


def test_reference_flag_requires_a_specific_reference_pattern():
    assert not refresh.REFERENCE_RE.search("How does the code work?")
    assert refresh.REFERENCE_RE.search("What does Figure 3 show?")
    assert refresh.REFERENCE_RE.search("How does the code above work?")


def test_topic_search_uses_stemmed_terms_across_source_texts():
    assert refresh.topic_is_in_book(
        "NIST cybersecurity standards",
        ["NIST publishes security guidance.", "A separate chunk discusses business."],
    )
    assert not refresh.topic_is_in_book(
        "NIST cybersecurity standards",
        ["The textbook covers general information systems."],
    )


def test_empty_saved_unanswerable_batch_is_not_called_again(tmp_path, monkeypatch):
    batch_path = tmp_path / "attempts.jsonl"
    batch_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(refresh, "UNANSWERABLE_ATTEMPTS", batch_path)

    class NoCall:
        def with_structured_output(self, _):
            raise AssertionError("saved empty batch must not call the provider")

    assert refresh.ensure_unanswerable_batch(NoCall(), []) == ([], [])


def test_attempt_rows_map_back_to_their_passage():
    node_map = {"passage-1": {"id": "passage-1", "properties": {}}}
    assert refresh.map_row_to_passages(
        {"passage_id": "passage-1"}, node_map
    ) == ["passage-1"]


def test_saved_explain_attempt_is_typed_from_its_question_without_provider_call(
    tmp_path, monkeypatch
):
    passage = (
        "A database constraint requires every customer record to contain a valid "
        "account identifier before the record is saved."
    )
    node = {
        "id": "passage-1",
        "properties": {
            "page_content": passage,
            "document_metadata": {
                "book_id": "book",
                "chapter": "Chapter 1",
                "pages": [1],
            },
        },
    }
    attempt = {
        "id": "attempt-1",
        "generation_key": "refresh-single:passage-1:explain",
        "passage_id": "passage-1",
        "requested_type": "explain",
        "status": "dropped",
        "question": "Which rule rejects incomplete customer records?",
        "reference_answer": passage,
        "evidence": [passage],
    }
    attempts_path = tmp_path / "attempts.jsonl"
    monkeypatch.setattr(refresh, "PLAIN_PATH", tmp_path / "plain.jsonl")
    all_questions = [attempt]
    by_passage = defaultdict(list, {"passage-1": [attempt]})
    new_rows = []

    next_id, recovered_explain = refresh.revalidate_saved_attempts(
        [attempt],
        attempts_path,
        {"passage-1": node},
        all_questions,
        by_passage,
        Counter(),
        new_rows,
        set(),
        1,
    )

    assert next_id == 2
    assert recovered_explain == 0
    assert new_rows[0]["type"] == "lookup"
    assert new_rows[0]["question"] == attempt["question"]
    assert refresh.read_jsonl(refresh.PLAIN_PATH) == new_rows


def test_question_evidence_overlap_is_flagged_instead_of_dropped():
    passage = (
        "A database constraint requires every customer record to contain a valid "
        "account identifier before the record is saved."
    )
    result = refresh.PlainResult(
        skip=False,
        skip_reason="",
        question="How does a database constraint require a valid account identifier?",
        reference_answer=passage,
        evidence=[passage],
        why_both_needed="",
        shared_concept="",
    )

    _, scores, flags, reasons = refresh.validate_answerable(
        result, "explain", passage, [], set(), [], []
    )

    assert scores["source"] == 1
    assert "question shares over 50% of its words with evidence" in flags
    assert not reasons
