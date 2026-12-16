"""Create unanswerable and optional reworded candidates."""

import argparse
import json
import random
import sys
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.llm import build_models
DATA = ROOT / "eval" / "data"
FILTERED = DATA / "ragas_filtered.jsonl"
RAW = DATA / "ragas_raw.jsonl"


class Extras(BaseModel):
    questions: list[str]


def append_rows(path, rows):
    with path.open("a", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reword", action="store_true")
    args = parser.parse_args()
    llm, _, stats = build_models()
    structured = llm.with_structured_output(Extras)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "List questions about the general subject that the book probably does not cover."),
        ("human", "Generate exactly 8 short unanswerable questions for information systems students."),
    ])
    result = structured.invoke(prompt.format_messages())
    rows = []
    for index, question in enumerate(result.questions[:8], 1):
        rows.append({
            "id": f"unanswerable-{index:03d}", "question": question,
            "reference_answer": "I don't know based on the provided documents.",
            "type": "unanswerable", "book_id": "", "chapter": "",
            "source_pages": [], "evidence": [], "origin": "unanswerable",
            "split": "dev" if index <= 5 else "heldout",
            "generator_model": "", "synthesizer": "unanswerable",
            "has_reference": False,
        })
    append_rows(RAW, rows)
    if args.reword:
        source = [
            json.loads(line) for line in FILTERED.read_text(encoding="utf-8").splitlines()
            if line
        ]
        lookup = [row for row in source if row["type"] == "lookup"]
        rng = random.Random(42)
        reword_prompt = ChatPromptTemplate.from_messages([
            ("system", "Rewrite student questions simply. Do not use key phrases from the source question."),
            ("human", "Rewrite in everyday student wording: {question}"),
        ])
        reworded = []
        for index, row in enumerate(rng.sample(lookup, min(20, len(lookup))), 1):
            answer = llm.invoke(reword_prompt.format_messages(question=row["question"]))
            new_row = dict(row)
            new_row.update(id=f"reworded-{index:03d}",
                           question=str(answer.content).strip(),
                           type="reworded", origin="ragas_reworded")
            reworded.append(new_row)
        append_rows(RAW, reworded)
    stats.report()


if __name__ == "__main__":
    main()
