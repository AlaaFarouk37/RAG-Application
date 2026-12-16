"""Retrieve relevant book passages and generate grounded answers."""

import chromadb
from sentence_transformers import SentenceTransformer

import config

_client = None
_collection = None
_embedding_model = None
_NO_ANSWER = "I don't know based on the provided documents."


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            config.COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _embedder():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        _embedding_model.max_seq_length = config.EMBEDDING_MAX_TOKENS
    return _embedding_model


def list_books():
    """Return indexed books as {book_id: display title}."""
    collection = _get_collection()
    records = collection.get(include=["metadatas"])
    books = {}
    for metadata in records["metadatas"]:
        books[metadata["book_id"]] = metadata["book_title"]
    return books


def retrieve(question, k=config.TOP_K, books=None):
    """Embed the question and find nearest passages, optionally filtering by book ID."""
    if books is not None and not books:
        return []
    collection = _get_collection()
    if collection.count() == 0:
        return []

    options = {
        "query_embeddings": _embedder().encode(
            [question], normalize_embeddings=True
        ).tolist(),
        "n_results": min(k, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    options["where"] = (
        {"is_exercise": False}
        if books is None
        else {"$and": [
            {"is_exercise": False},
            {"book_id": {"$in": books}},
        ]}
    )
    result = collection.query(**options)
    return [
        {
            "text": text,
            "metadata": metadata,
            "score": 1.0 - distance,
        }
        for text, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def _generate(prompt):
    """Keep provider-specific API details in one small, replaceable function."""
    if not config.LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is missing. Set it in your environment or .env file.")
    if config.LLM_PROVIDER == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=config.LLM_API_KEY)
        response = client.models.generate_content(
            model=config.LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=_SYSTEM_PROMPT),
        )
        return response.text
    if config.LLM_PROVIDER == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=config.LLM_API_KEY)
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content
    raise ValueError(f"Unsupported LLM_PROVIDER: {config.LLM_PROVIDER}")


# Ground generation in retrieved text and make each claim traceable to a source.
_SYSTEM_PROMPT = (
    "Answer only from the provided context. Cite supporting sources using [1], [2], etc. "
    "Include the book, chapter when available, and page number in your answer. "
    f"If the context does not contain the answer, reply exactly: {_NO_ANSWER}"
)


def answer(question, books=None):
    """Return generated answer text and the retrieved passages used."""
    chunks = retrieve(question, books=books)
    if not chunks or max(chunk["score"] for chunk in chunks) < config.MIN_SIMILARITY:
        return _NO_ANSWER, []

    context = "\n\n".join(
        f"[{i}] Book: {chunk['metadata']['book_title']}; "
        f"Chapter: {chunk['metadata']['chapter'] or 'unknown'}; "
        f"Page: {chunk['metadata']['page']}\n{chunk['text']}"
        for i, chunk in enumerate(chunks, start=1)
    )
    prompt = f"Question: {question}\n\nProvided context:\n{context}"
    return _generate(prompt), chunks
