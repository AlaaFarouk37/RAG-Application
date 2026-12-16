"""Merge reviewed and hand-written items into the fixed golden set."""

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
STATE = DATA / "review_state.json"
GOLDEN = ROOT / "eval" / "golden_set.jsonl"

SCHEMA = ("id", "question", "reference_answer", "type", "book_id", "chapter",
          "source_pages", "evidence", "origin", "split", "has_reference")


def load_handwritten():
    with (ROOT / "eval" / "hand_written.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        row["source_pages"] = json.loads(row["source_pages"]) if row["source_pages"].startswith("[") else []
        row["evidence"] = json.loads(row["evidence"]) if row["evidence"].startswith("[") else []
        row["has_reference"] = str(row["has_reference"]).casefold() == "true"
    return rows


def main():
    kept = []
    if STATE.exists():
        decisions = json.loads(STATE.read_text(encoding="utf-8")).get("decisions", {})
        kept = [value["row"] for value in decisions.values() if value["decision"] == "keep"]
    kept.extend(load_handwritten())
    by_type = {}
    for row in kept:
        by_type.setdefault(row["type"], []).append(row)
    rng = random.Random(42)
    for rows in by_type.values():
        rng.shuffle(rows)
        for index, row in enumerate(rows):
            row["split"] = "heldout" if index % 10 in (7, 8, 9, 0) else "dev"
    final = []
    for row in kept:
        final.append({field: row.get(field) for field in SCHEMA})
    GOLDEN.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in final),
        encoding="utf-8",
    )
    print(f"Wrote {len(final)} items to eval/golden_set.jsonl")


if __name__ == "__main__":
    main()
