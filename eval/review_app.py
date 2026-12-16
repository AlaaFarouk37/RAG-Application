"""Review candidate questions and persist progress after every action."""

import json
import sys
from pathlib import Path

import streamlit as st
import chromadb
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
DATA = ROOT / "eval" / "data"
RAW = DATA / "ragas_filtered.jsonl"
PLAIN_RAW = DATA / "plain_raw.jsonl"
UNANSWERABLE_RAW = DATA / "unanswerable_raw.jsonl"
STATE = DATA / "review_state.json"


def read_jsonl(path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_rows():
    new_rows = [
        row for row in read_jsonl(PLAIN_RAW)
        if row.get("generation_key", "").startswith("refresh-single:")
    ]
    new_rows.extend(
        row for row in read_jsonl(UNANSWERABLE_RAW)
        if row.get("origin") == "unanswerable"
    )
    existing_rows = read_jsonl(RAW)
    rows_by_id = {}
    for row in new_rows + existing_rows:
        rows_by_id.setdefault(row["id"], row)
    return list(rows_by_id.values())


def load_state():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(state):
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


st.set_page_config(page_title="Evaluation Review")
rows = load_rows()
state = load_state()
decisions = state.get("decisions", {})
remaining = [row for row in rows if row["id"] not in decisions]
st.progress(len(decisions) / max(1, len(rows)))
st.caption(f"{len(decisions)} / {len(rows)} reviewed")
if not remaining:
    st.success("Review complete.")
    st.stop()
row = remaining[0]

st.caption(
    f"{row['id']} | {row.get('origin', '')} | {row.get('type', '')} | "
    f"{row.get('chapter', '')}"
)
question = st.text_area("Question", row["question"], key=f"q-{row['id']}")
answer = st.text_area("Reference answer", row["reference_answer"], key=f"a-{row['id']}")
evidence = st.text_area("Evidence", "\n".join(row.get("evidence", [])), key=f"e-{row['id']}")
source_pages = st.text_input("Source pages (comma-separated)", ", ".join(map(str, row.get("source_pages", []))))
st.write("Flags:", ", ".join(row.get("flags", ["none"])))
support = row.get("support_scores", {})
st.write(
    "Answer support (evidence / full source):",
    " / ".join(
        "N/A" if support.get(key) is None else f"{support[key]:.0%}"
        for key in ("evidence", "source")
    ),
)
st.write("Source passage:", row.get("evidence", ["No source passage text stored."]))
if row.get("why_both_needed"):
    st.write("Why both passages are needed:", row["why_both_needed"])
if row.get("shared_concept"):
    st.write("Shared concept:", row["shared_concept"])
if row.get("origin") == "unanswerable":
    collection = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(
        config.COLLECTION_NAME
    )
    records = collection.query(
        query_texts=[row["question"]],
        n_results=min(3, collection.count()),
        where={"is_exercise": False},
        include=["documents", "metadatas"],
    )
    st.subheader("Closest non-exercise chunks")
    for text, metadata in zip(records["documents"][0], records["metadatas"][0]):
        st.caption(f"{metadata.get('chapter', '')} | page {metadata.get('page', '')}")
        st.write(text)

if st.button("Keep"):
    row.update(question=question, reference_answer=answer,
               evidence=[line for line in evidence.splitlines() if line.strip()])
    row["source_pages"] = [int(page.strip()) for page in source_pages.split(",") if page.strip().isdigit()]
    row["has_reference"] = bool(row["evidence"] or row["source_pages"])
    decisions[row["id"]] = {"decision": "keep", "row": row}
    state["decisions"] = decisions
    save_state(state)
    st.rerun()
if st.button("Drop"):
    decisions[row["id"]] = {"decision": "drop", "row": row}
    state["decisions"] = decisions
    save_state(state)
    st.rerun()
