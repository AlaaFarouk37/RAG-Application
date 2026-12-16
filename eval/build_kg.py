"""Build and cache the Stage 1 Ragas knowledge graph without query generation."""

import logging
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chromadb
import config
import tiktoken
from langchain_core.documents import Document
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.transforms import apply_transforms

from eval.llm import build_models
from eval.sampler import build_passages
from eval.textutil import normalize
from eval.smoke_test import (
    TransformErrorCounter,
    _custom_transforms,
    _format_transform_failures,
    _instrument_transform,
    _make_graph,
    _run_config,
    _safe_error,
)

DATA_DIR = ROOT / "eval" / "data"
KG_PATH = DATA_DIR / "kg.json"
REQUIRED_PROPERTIES = {"summary", "themes", "entities", "summary_embedding"}


def _documents(passages):
    return [
        Document(page_content=item["text"], metadata=item["metadata"])
        for item in passages
    ]


def _load_complete_graph(passages):
    if not KG_PATH.exists():
        return None
    graph = KnowledgeGraph.load(KG_PATH)
    expected = {
        tuple(item["metadata"]["chunk_ids"]): normalize(item["text"])
        for item in passages
    }
    valid_nodes = all(
        node.type.value == "chunk"
        and REQUIRED_PROPERTIES.issubset(node.properties)
        and tuple(
            node.properties.get("document_metadata", {}).get("chunk_ids", [])
        ) in expected
        and normalize(node.properties.get("page_content", ""))
        == expected[
            tuple(node.properties.get("document_metadata", {}).get("chunk_ids", []))
        ]
        for node in graph.nodes
    )
    if len(graph.nodes) != len(passages) or not valid_nodes:
        raise RuntimeError(
            "Existing kg.json does not match the current passage sample; "
            "preserving it rather than overwriting."
        )
    return graph


class SecretRedactingFilter(logging.Filter):
    def filter(self, record):
        record.msg = _safe_error(record.getMessage())
        record.args = ()
        return True


def _print_report(passages, graph, calls, cache_hits):
    chapter_counts = Counter(
        (item["metadata"]["book_id"], item["metadata"]["chapter"])
        for item in passages
    )
    print(f"Passages used: {len(passages)}")
    for (book_id, chapter), count in sorted(chapter_counts.items()):
        print(f"  {book_id} | {chapter}: {count}")
    print(f"Graph nodes: {len(graph.nodes)}")
    print(
        "Node properties: "
        + ", ".join(sorted(set().union(*(node.properties for node in graph.nodes))))
    )
    relationship_counts = Counter(rel.type for rel in graph.relationships)
    print(f"Relationships: {len(graph.relationships)}; types: {dict(relationship_counts)}")
    print(f"LLM calls made: {calls}; cache hits: {cache_hits}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    collection = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(
        config.COLLECTION_NAME
    )
    passages = build_passages(
        collection,
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        count=40,
        target_tokens=1500,
        seed=42,
    )
    if not passages:
        raise RuntimeError("No eligible non-exercise passages were found.")

    graph = _load_complete_graph(passages)
    if graph is not None:
        print("Loaded the completed graph; no LLM work was repeated.")
        _print_report(passages, graph, calls=0, cache_hits=0)
        return 0

    llm, embeddings, stats = build_models()
    run_config = _run_config()
    transforms = _custom_transforms(
        LangchainLLMWrapper(llm, run_config=run_config),
        LangchainEmbeddingsWrapper(embeddings),
    )
    graph = _make_graph(_documents(passages))
    failures = []
    for transform in transforms:
        _instrument_transform(transform, failures)
    engine_logger = logging.getLogger("ragas.testset.transforms.engine")
    error_counter = TransformErrorCounter(stats)
    redacting_filter = SecretRedactingFilter()
    engine_logger.addHandler(error_counter)
    engine_logger.addFilter(redacting_filter)
    try:
        apply_transforms(graph, transforms, run_config=run_config)
    except Exception as error:
        print(f"Transform runner failed: {type(error).__name__}: {_safe_error(error)}")
        return 1
    finally:
        engine_logger.removeHandler(error_counter)
        engine_logger.removeFilter(redacting_filter)

    if failures or stats.transform_failures or stats.fatal_error:
        print("Transform failure; graph was not saved.")
        print(_format_transform_failures(failures))
        if stats.fatal_error:
            print(f"Provider status: {_safe_error(stats.fatal_error)}")
        return 1

    temporary_path = KG_PATH.with_suffix(".json.tmp")
    graph.save(temporary_path)
    os.replace(temporary_path, KG_PATH)
    _print_report(passages, graph, stats.calls, stats.cache_hits)
    print(f"Saved completed graph to {KG_PATH.relative_to(ROOT)}")
    stats.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
