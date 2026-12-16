"""Print evaluation dataset counts using pandas."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "eval" / "golden_set.jsonl"


def main():
    rows = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]
    frame = pd.DataFrame(rows)
    if frame.empty:
        print("No golden-set rows.")
        return
    for column in ("type", "origin", "book_id", "chapter", "split", "has_reference"):
        print(f"\nCounts by {column}:")
        print(frame[column].fillna("(missing)").value_counts().sort_index().to_string())
    answers = frame["reference_answer"].fillna("").astype(str)
    print(f"\nAverage reference answer length: {answers.str.split().str.len().mean():.1f} words")


if __name__ == "__main__":
    main()
