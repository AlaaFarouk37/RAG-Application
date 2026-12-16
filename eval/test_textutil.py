import pytest

from eval.textutil import normalize


@pytest.mark.parametrize(
    ("book_text", "chunk_text"),
    [
        (
            "The student's case-study uses (online/web) data.",
            "the student ' s case - study uses ( online / web ) data .",
        ),
        (
            "“Check Your Understanding” includes your own opinion.",
            '" check your understanding " includes your own opinion .',
        ),
        (
            "Why does a business use data-driven decision-making?",
            "why does a business use data - driven decision - making ?",
        ),
    ],
)
def test_original_book_text_matches_lowercased_chunk(book_text, chunk_text):
    assert normalize(book_text) == normalize(chunk_text)


def test_normalize_collapses_whitespace_and_maps_curly_quotes():
    assert normalize("  User’s  “data”  ") == 'user\'s"data"'
