from eval.sampler import (
    _trim_overlap,
    build_passages,
    is_low_quality_chunk,
    sample_passages,
)


class FakeCollection:
    def __init__(self):
        self.where = None

    def get(self, *, where, include):
        self.where = where
        return {
            "ids": ["normal"],
            "documents": ["body text"],
            "metadatas": [{"is_exercise": False}],
        }


def test_sampler_filters_exercise_chunks():
    collection = FakeCollection()
    result = sample_passages(collection, 3)
    assert collection.where == {"is_exercise": False}
    assert [item["id"] for item in result] == ["normal"]


def test_nonprose_filter_skips_code_tables_and_lists():
    code = "import pandas as pd\nfrom math import sqrt\ndef calc(x):\n return x + 1"
    table = "| Year | Count |\n| 2020 | 10 |\n| 2021 | 12 |"
    items = "- First item\n- Second item\n- Third item"
    prose = "Information systems help organizations collect and analyze useful data."

    assert is_low_quality_chunk(code)
    assert is_low_quality_chunk(table)
    assert is_low_quality_chunk(items)
    assert not is_low_quality_chunk(prose)


def test_overlap_trim_uses_shared_normalization():
    left = "start one two three four five six"
    right = "two three four five six end"

    assert _trim_overlap(left, right) == "end"


class WhitespaceTokenizer:
    def encode(self, text):
        return text.split()


class PassageCollection:
    def __init__(self):
        self.records = []
        for chapter_num in (1, 2):
            for index in range(3):
                position = (chapter_num - 1) * 3 + index
                self.records.append({
                    "id": f"book:{position}",
                    "text": f"ordinary informational prose chunk{position} " * 50,
                    "metadata": {
                        "book_id": "book",
                        "chapter": f"Chapter {chapter_num}",
                        "page": position + 1,
                        "is_exercise": False,
                    },
                })

    def get(self, *, where, include):
        assert where == {"is_exercise": False}
        return {
            "ids": [item["id"] for item in self.records],
            "documents": [item["text"] for item in self.records],
            "metadatas": [item["metadata"] for item in self.records],
        }


def test_passages_are_deterministic_balanced_and_join_adjacent_chunks():
    passages = build_passages(
        PassageCollection(), WhitespaceTokenizer(), count=2, target_tokens=600
    )

    assert [item["metadata"]["chapter"] for item in passages] == [
        "Chapter 1",
        "Chapter 2",
    ]
    assert all(len(item["metadata"]["chunk_ids"]) == 3 for item in passages)
    assert all(item["tokens"] == 600 for item in passages)
