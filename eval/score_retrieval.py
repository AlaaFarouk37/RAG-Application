"""Offline retrieval scoring against the existing golden set."""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GOLDEN = ROOT / "eval" / "golden_set.jsonl"

import rag
from eval.textutil import normalize


def metrics(rows):
    n = len(rows)
    if not n:
        return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "hit@5": 0.0, "mrr": 0.0}
    hit1 = sum(row["rank"] == 1 for row in rows)
    hit3 = sum(row["rank"] is not None and row["rank"] <= 3 for row in rows)
    hit5 = sum(row["rank"] is not None and row["rank"] <= 5 for row in rows)
    mrr = sum(1.0 / row["rank"] for row in rows if row["rank"] is not None)
    return {
        "n": n,
        "hit@1": hit1 / n,
        "hit@3": hit3 / n,
        "hit@5": hit5 / n,
        "mrr": mrr / n,
    }


def print_table(title, groups):
    print(title)
    print("n | hit@1 | hit@3 | hit@5 | MRR")
    for name, rows in sorted(groups.items()):
        values = metrics(rows)
        print(
            f"{name} | n={values['n']} | {values['hit@1']:.3f} | "
            f"{values['hit@3']:.3f} | {values['hit@5']:.3f} | {values['mrr']:.3f}"
        )


parser = argparse.ArgumentParser()
parser.add_argument("--label", required=True)
parser.add_argument("--split", choices=("dev", "heldout"))
args = parser.parse_args()

items = []
with GOLDEN.open("r", encoding="utf-8") as source:
    for line in source:
        if line.strip():
            item = json.loads(line)
            if args.split is None or item.get("split") == args.split:
                items.append(item)

answerable = []
unanswerable_top1 = []
misses = []
csv_rows = []

for item in items:
    evidence = [
        normalize(sentence)
        for sentence in item.get("evidence", [])
        if normalize(sentence)
    ]
    retrieved = rag.retrieve(item["question"], k=5)
    top1 = retrieved[0]["score"] if retrieved else 0.0

    rank = None
    if evidence:
        for position, chunk in enumerate(retrieved, start=1):
            chunk_text = normalize(chunk["text"])
            if any(sentence in chunk_text for sentence in evidence):
                rank = position
                break

    if item.get("origin") == "unanswerable" or not evidence:
        unanswerable_top1.append(top1)
        rank = None
    else:
        row = {"rank": rank, "item": item}
        answerable.append(row)
        if rank is None:
            misses.append(item)

    csv_rows.append({
        "id": item["id"],
        "type": item.get("type", ""),
        "split": item.get("split", ""),
        "origin": item.get("origin", ""),
        "question": item["question"],
        "rank": rank if rank is not None else "",
        "top1_chapter": retrieved[0]["metadata"].get("chapter", "") if retrieved else "",
        "top1_page": retrieved[0]["metadata"].get("page", "") if retrieved else "",
        "top1_score": retrieved[0]["score"] if retrieved else "",
        "top2_chapter": retrieved[1]["metadata"].get("chapter", "") if len(retrieved) > 1 else "",
        "top2_page": retrieved[1]["metadata"].get("page", "") if len(retrieved) > 1 else "",
        "top2_score": retrieved[1]["score"] if len(retrieved) > 1 else "",
        "top3_chapter": retrieved[2]["metadata"].get("chapter", "") if len(retrieved) > 2 else "",
        "top3_page": retrieved[2]["metadata"].get("page", "") if len(retrieved) > 2 else "",
        "top3_score": retrieved[2]["score"] if len(retrieved) > 2 else "",
    })

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = ROOT / "eval" / "results"
results_dir.mkdir(parents=True, exist_ok=True)
csv_path = results_dir / f"retrieval_{args.label}_{timestamp}.csv"
fieldnames = list(csv_rows[0]) if csv_rows else [
    "id", "type", "split", "origin", "question", "rank",
    "top1_chapter", "top1_page", "top1_score",
    "top2_chapter", "top2_page", "top2_score",
    "top3_chapter", "top3_page", "top3_score",
]
with csv_path.open("w", encoding="utf-8", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(csv_rows)

overall = metrics(answerable)
print(
    f"Overall | n={overall['n']} | hit@1={overall['hit@1']:.3f} | "
    f"hit@3={overall['hit@3']:.3f} | hit@5={overall['hit@5']:.3f} | "
    f"MRR={overall['mrr']:.3f}"
)
if unanswerable_top1:
    print(
        f"Unanswerable top-1 similarity | n={len(unanswerable_top1)} | "
        f"mean={sum(unanswerable_top1) / len(unanswerable_top1):.3f}"
    )

by_type = defaultdict(list)
by_split = defaultdict(list)
by_origin = defaultdict(list)
for row in answerable:
    item = row["item"]
    by_type[item.get("type", "")].append(row)
    by_split[item.get("split", "")].append(row)
    by_origin[item.get("origin", "")].append(row)

print_table("By type", by_type)
print_table("By split", by_split)
print_table("By origin", by_origin)

print("Misses")
for item in misses:
    print(f"{item['id']}, {item.get('type', '')}, {item['question']}")
