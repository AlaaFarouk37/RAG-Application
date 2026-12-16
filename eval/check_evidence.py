"""Check golden-set evidence against existing non-exercise Chroma chunks."""

import csv
import json
import sys
from pathlib import Path

import chromadb
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
from eval.textutil import normalize


def chunk_order(record):
    chunk_id, metadata = record
    suffix = chunk_id.rsplit(":", 1)[-1]
    try:
        position = int(suffix)
    except ValueError:
        position = metadata.get("page", 0)
    return (str(metadata.get("book_id", "")), position, metadata.get("page", 0))


if not config.CHROMA_DIR.is_dir():
    raise SystemExit(f"Chroma folder missing: {config.CHROMA_DIR}")

client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
names = {item.name for item in client.list_collections()}
if config.COLLECTION_NAME not in names:
    raise SystemExit(f"Chroma collection missing: {config.COLLECTION_NAME}")

collection = client.get_collection(config.COLLECTION_NAME)
result = collection.get(
    where={"is_exercise": False},
    include=["documents", "metadatas"],
)
records = sorted(
    zip(result["ids"], result["documents"], result["metadatas"]),
    key=lambda record: chunk_order((record[0], record[2]))
)
chunks = [
    (chunk_id, normalize(document), metadata)
    for chunk_id, document, metadata in records
]

pair_chunks = []
for index in range(len(chunks) - 1):
    first_id, first_text, first_meta = chunks[index]
    second_id, second_text, second_meta = chunks[index + 1]
    if first_meta.get("book_id") == second_meta.get("book_id"):
        pair_chunks.append(normalize(first_text + " " + second_text))

golden_path = ROOT / "eval" / "golden_set.jsonl"
if not golden_path.is_file():
    raise SystemExit(f"Golden set missing: {golden_path}")

rows = []
checked = 0
not_found = 0
found_across = 0
buckets = {"90+": 0, "70-89": 0, "under70": 0}

with golden_path.open("r", encoding="utf-8") as golden:
    for line in golden:
        if not line.strip():
            continue
        item = json.loads(line)
        item_id = item.get("id", "")
        for evidence in item.get("evidence") or []:
            sentence = normalize(evidence)
            if not sentence:
                continue
            checked += 1
            found_exact = any(sentence in chunk_text for _, chunk_text, _ in chunks)
            across = found_exact or any(sentence in pair_text for pair_text in pair_chunks)
            score = 100
            closest_chunk = ""
            if not found_exact:
                not_found += 1
                score = max(
                    (fuzz.partial_ratio(sentence, chunk_text) for _, chunk_text, _ in chunks),
                    default=0,
                )
                if score >= 90:
                    buckets["90+"] += 1
                elif score >= 70:
                    buckets["70-89"] += 1
                else:
                    buckets["under70"] += 1
            if across and not found_exact:
                found_across += 1
            rows.append({
                "id": item_id,
                "sentence": evidence,
                "found_exact": found_exact,
                "found_across_two_chunks": across and not found_exact,
                "score": round(score),
                "closest_chunk": closest_chunk,
            })

csv_path = ROOT / "eval" / "data" / "evidence_check.csv"
csv_path.parent.mkdir(parents=True, exist_ok=True)
with csv_path.open("w", encoding="utf-8", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=[
        "id", "sentence", "found_exact", "found_across_two_chunks", "score", "closest_chunk"
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"chunks counted: {len(chunks)}")
print(f"evidence sentences checked: {checked}")
print(f"number not found exactly: {not_found}")
print(f"score 90 or more: {buckets['90+']}")
print(f"score 70 to 89: {buckets['70-89']}")
print(f"score under 70: {buckets['under70']}")
print(f"found across two consecutive chunks: {found_across}")

missing = [row for row in rows if not row["found_exact"]]
for row in sorted(missing, key=lambda item: item["score"])[:10]:
    print(f"{row['id']} | {row['score']} | {row['sentence'][:90]}")
