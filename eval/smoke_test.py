"""Run the Ragas smoke test and isolated model/embedding diagnostics."""

import argparse
import os
import random
import logging
import re
import sys
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chromadb
import config
import httpx
import tiktoken
from langchain_core.documents import Document
from pydantic import BaseModel
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.persona import Persona
from ragas.testset.synthesizers import default_query_distribution
from ragas.testset.transforms import apply_transforms
from ragas.testset.transforms.extractors.embeddings import EmbeddingExtractor
from ragas.testset.transforms.extractors.llm_based import (
    NERExtractor,
    SummaryExtractor,
    ThemesExtractor,
)
from ragas.testset.transforms.relationship_builders.cosine import (
    CosineSimilarityBuilder,
)
from ragas.testset.transforms.relationship_builders.traditional import (
    OverlapScoreBuilder,
)

from eval.llm import (
    CallCapReached,
    ProviderStopped,
    build_models,
    is_daily_quota_error,
)
from eval.textutil import normalize


class TransformErrorCounter(logging.Handler):
    def __init__(self, stats):
        super().__init__(level=logging.ERROR)
        self.stats = stats

    def emit(self, record):
        if "unable to apply transformation" in record.getMessage():
            with self.stats._lock:
                self.stats.transform_failures += 1


class PassageProbe(BaseModel):
    summary: str
    keywords: list[str]


async def _capture_transform(name, coroutine, failures):
    try:
        return await coroutine
    except Exception as error:
        failures.append(
            (name, type(error).__name__, _redact(str(error)), traceback.format_exc())
        )
        raise


def _instrument_transform(transform, failures):
    original = transform.generate_execution_plan
    name = transform.name or type(transform).__name__

    def generate(kg):
        return [_capture_transform(name, task, failures) for task in original(kg)]

    transform.generate_execution_plan = generate


def _sample_documents(count=6):
    collection = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(
        config.COLLECTION_NAME
    )
    records = collection.get(
        where={"is_exercise": False},
        include=["documents", "metadatas"],
    )
    enc = tiktoken.get_encoding("cl100k_base")
    candidates = []
    for chunk_id, text, metadata in zip(
        records["ids"], records["documents"], records["metadatas"]
    ):
        chapter = metadata.get("chapter", "")
        if not chapter.startswith("Chapter ") or re.search(
            r"\b(index|references|bibliography|table of contents)\b",
            text[:180],
            re.I,
        ):
            continue
        if len(enc.encode(text)) < 150:
            continue
        candidates.append(
            Document(
                page_content=text,
                metadata={**metadata, "chunk_id": chunk_id},
            )
        )
    by_chapter = {}
    for document in candidates:
        by_chapter.setdefault(document.metadata.get("chapter"), []).append(document)
    chapters = sorted(by_chapter)
    if len(chapters) < count:
        raise RuntimeError(f"Need eligible passages from at least {count} chapters.")
    rng = random.Random(42)
    chosen_chapters = rng.sample(chapters, count)
    return [rng.choice(by_chapter[chapter]) for chapter in chosen_chapters]


def _run_config():
    return RunConfig(
        timeout=240,
        max_retries=2,
        max_wait=30,
        max_workers=int(os.getenv("EVAL_MAX_WORKERS", "1")),
        exception_types=(httpx.TimeoutException,),
        log_tenacity=True,
    )


def _make_graph(documents):
    return KnowledgeGraph(
        nodes=[
            Node(
                type=NodeType.CHUNK,
                properties={
                    "page_content": document.page_content,
                    "document_metadata": document.metadata,
                },
            )
            for document in documents
        ]
    )


def _custom_transforms(ragas_llm, ragas_embeddings):
    is_chunk = lambda node: node.type == NodeType.CHUNK
    return [
        SummaryExtractor(llm=ragas_llm, filter_nodes=is_chunk),
        ThemesExtractor(llm=ragas_llm, filter_nodes=is_chunk),
        NERExtractor(llm=ragas_llm, filter_nodes=is_chunk),
        EmbeddingExtractor(
            embedding_model=ragas_embeddings,
            property_name="summary_embedding",
            embed_property_name="summary",
            filter_nodes=is_chunk,
        ),
        CosineSimilarityBuilder(
            property_name="summary_embedding",
            new_property_name="summary_similarity",
            threshold=0.5,
            filter_nodes=is_chunk,
        ),
        OverlapScoreBuilder(
            property_name="entities",
            new_property_name="overlap_score",
            threshold=0.01,
            filter_nodes=is_chunk,
        ),
    ]


def _smoke_personas():
    # Ragas' automatic persona selector only accepts DOCUMENT nodes.
    return [
        Persona(
            name="Information Systems Student",
            role_description="An undergraduate learning information systems concepts.",
        ),
        Persona(
            name="Business Analyst",
            role_description="A business analyst evaluating data and information systems.",
        ),
        Persona(
            name="IT Manager",
            role_description="An IT manager responsible for technology decisions.",
        ),
    ]


def _format_transform_failures(failures):
    if not failures:
        return "Ragas debug logging enabled. No transform exceptions were captured."
    sections = ["Ragas debug logging enabled; transform exceptions captured:"]
    for name, error_type, message, trace in failures:
        if error_type == "ProviderStopped":
            continue
        sections.extend([
            f"\nTransform: {name}",
            f"Exception: {error_type}",
            f"Message: {_redact(message)}",
            "Traceback:",
            _redact(trace),
        ])
    if len(sections) == 1:
        sections.append("Later transforms were blocked after the first provider error.")
    return "\n".join(sections)


def model_check():
    documents = _sample_documents()
    paragraph = " ".join(documents[0].page_content.split()[:100])
    llm, _, stats = build_models()
    structured = llm.with_structured_output(PassageProbe, include_raw=True)
    valid, raw_reply = 0, None
    for trial in range(1, 6):
        prompt = (
            f"Probe {trial}. Summarize this passage and list 2 to 4 keywords.\n"
            f"Passage: {paragraph}"
        )
        try:
            result = structured.invoke(prompt)
            raw = result.get("raw")
            if raw_reply is None and raw is not None:
                raw_reply = _redact(str(raw.content))
            if result.get("parsed") is not None and result.get("parsing_error") is None:
                valid += 1
        except Exception as error:
            print(f"Probe {trial} failed: {type(error).__name__}: {_safe_error(error)}")
            if stats.fatal_error or isinstance(error, (CallCapReached, ProviderStopped)):
                break
    print(f"Valid structured outputs: {valid}/5")
    print("Raw reply: " + (raw_reply or "(no raw model reply was returned)"))
    if valid < 5:
        print(
            "Structured output was not reliable; try another configured model, "
            "such as Groq or local Ollama."
        )
    stats.report()


def embeddings_check():
    _, embeddings, stats = build_models()
    vectors = embeddings.embed_documents(
        [
            "A short sentence about information systems.",
            "A separate sentence about data management.",
        ]
    )
    print(f"Embedded sentences: {len(vectors)}; vector length: {len(vectors[0])}")
    stats.report()


def _print_generated_samples(frame, documents):
    for index, row in frame.head(2).iterrows():
        print(f"\nQuestion {index + 1}: {row.get('user_input', '')}")
        print(f"Reference answer: {row.get('reference', '')}")
        contexts = row.get("reference_contexts")
        if contexts is None:
            contexts = []
        if isinstance(contexts, str):
            contexts = [contexts]
        else:
            try:
                contexts = list(contexts)
            except TypeError:
                contexts = []
        for context in contexts:
            if not isinstance(context, str):
                continue
            normalized_context = normalize(context)
            source = next(
                (
                    document
                    for document in documents
                    if normalize(document.page_content) == normalized_context
                ),
                None,
            )
            if source is None:
                source = next(
                    (
                        document
                        for document in documents
                        if normalized_context in normalize(document.page_content)
                    ),
                    None,
                )
            if source:
                metadata = source.metadata
                print(
                    "Source: "
                    f"{metadata.get('chunk_id')} | {metadata.get('book_id', metadata.get('book', ''))} | "
                    f"{metadata.get('chapter', '')} | page {metadata.get('page', '')}"
                )
            else:
                print("Source chunk could not be matched; Ragas context follows.")
            print(f"Passage: {context}")


def _run_custom_smoke():
    stats = None
    documents = []
    failures = []
    transform_calls = generation_calls = 0
    try:
        documents = _sample_documents(6)
        llm, embeddings, stats = build_models()
        run_config = _run_config()
        ragas_llm = LangchainLLMWrapper(llm, run_config=run_config)
        ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
        graph = _make_graph(documents)
        transforms = _custom_transforms(ragas_llm, ragas_embeddings)
        for transform in transforms:
            _instrument_transform(transform, failures)
        engine_logger = logging.getLogger("ragas.testset.transforms.engine")
        error_counter = TransformErrorCounter(stats)
        engine_logger.addHandler(error_counter)
        try:
            apply_transforms(graph, transforms, run_config=run_config)
        finally:
            engine_logger.removeHandler(error_counter)
        transform_calls = stats.calls
        print(f"Graph nodes: {len(graph.nodes)}")
        for node in graph.nodes:
            metadata = node.properties.get("document_metadata", {})
            print(
                f"Node {node.id} | CHUNK | {metadata.get('chapter', '')} | "
                f"properties: {', '.join(sorted(node.properties))}"
            )
        relationship_types = {}
        for relationship in graph.relationships:
            relationship_types[relationship.type] = (
                relationship_types.get(relationship.type, 0) + 1
            )
        print(f"Relationships: {len(graph.relationships)} ({relationship_types})")

        if failures or stats.transform_failures or stats.fatal_error:
            print("Transform failure; stopping before question generation.")
            print(
                f"Transform calls per passage: {transform_calls}/{len(documents)} = "
                f"{transform_calls / len(documents):.2f}"
            )
            print(_format_transform_failures(failures))
            if stats.fatal_error:
                print(f"Provider status: {_safe_error(stats.fatal_error)}")
            elif not failures:
                print(f"Ragas logged {stats.transform_failures} transform failure(s).")
            return

        generator = TestsetGenerator(
            llm=ragas_llm,
            embedding_model=ragas_embeddings,
            knowledge_graph=graph,
            persona_list=_smoke_personas(),
        )
        query_distribution = default_query_distribution(ragas_llm, graph)
        if not query_distribution:
            raise RuntimeError("No default query synthesizers have eligible nodes.")
        print(
            "Available synthesizers: "
            + ", ".join(synth.name for synth, _ in query_distribution)
        )
        generation_start = stats.calls
        dataset = generator.generate(
            testset_size=2,
            query_distribution=query_distribution,
            run_config=run_config,
        )
        generation_calls = stats.calls - generation_start
        frame = dataset.to_pandas()
        generated = len(frame)
        print(f"Questions generated: {generated}")
        print(
            f"Transform calls per passage: {transform_calls}/{len(documents)} = "
            f"{transform_calls / len(documents):.2f}"
        )
        per_question = generation_calls / generated if generated else 0
        print(
            f"Generation calls per question: {generation_calls}/{generated} = "
            f"{per_question:.2f}"
        )
        total_per_question = stats.calls / generated if generated else 0
        print(f"End-to-end calls per question: {total_per_question:.2f}")
        print(
            f"Total provider calls: {stats.calls}; "
            f"overall calls per passage: {stats.calls / len(documents):.2f}"
        )
        _print_generated_samples(frame, documents)
    except Exception as error:
        if isinstance(error, CallCapReached) or is_daily_quota_error(error):
            print("cap reached, run again later")
        elif isinstance(error, ProviderStopped):
            print(f"Provider stopped safely: {error}")
        else:
            print(f"Smoke test error: {type(error).__name__}: {_safe_error(error)}")
            if failures:
                print(_format_transform_failures(failures))
    finally:
        if stats is not None:
            stats.report()


def _safe_error(error):
    return _redact(str(error))[:600]


def _redact(message):
    key = os.getenv("EVAL_LLM_API_KEY")
    if key:
        message = message.replace(key, "<redacted>")
    return message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("smoke", "model", "embeddings"),
        default="smoke",
    )
    mode = parser.parse_args().mode
    if mode == "model":
        model_check()
    elif mode == "embeddings":
        embeddings_check()
    else:
        _run_custom_smoke()


if __name__ == "__main__":
    main()
