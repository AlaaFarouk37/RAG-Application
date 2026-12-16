"""Shared settings and paths for the local RAG application."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
BOOKS_DIR = BASE_DIR / "books"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "book_chunks"
STATE_COLLECTION_NAME = "ingested_books"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
START_PAGE = 1
EMPTY_PAGE_LIMIT = 0.30
MIN_SIMILARITY = 0.25

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MAX_TOKENS = 512
LLM_PROVIDER = "gemini"
LLM_MODEL = "gemini-2.5-flash"

load_dotenv(BASE_DIR / ".env")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", LLM_PROVIDER).lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", LLM_MODEL)
