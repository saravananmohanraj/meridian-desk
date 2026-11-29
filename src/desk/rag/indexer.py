from __future__ import annotations
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from chromadb.utils import embedding_functions  # noqa: E402

from desk.rag.chunking import load_and_chunk_policies  # noqa: E402

NAIVE_COLLECTION_NAME = "meridian_policies_naive"
_EMBED_FN_CACHE: Any = None

def get_embedding_function() -> Any:
    """Return a cached local CPU embedding function (no cloud embedding API keys required)."""
    global _EMBED_FN_CACHE
    if _EMBED_FN_CACHE is not None:
        return _EMBED_FN_CACHE

    try:
        _EMBED_FN_CACHE = embedding_functions.DefaultEmbeddingFunction()
    except Exception:
        _EMBED_FN_CACHE = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    return _EMBED_FN_CACHE

def get_chroma_collection(
    data_dir: Path,
    collection_name: str = NAIVE_COLLECTION_NAME,
) -> chromadb.Collection:
    chroma_dir = data_dir / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine"},
    )

@dataclass(frozen=True)
class IngestStats:
    files_processed: int
    chunks_built: int
    count_before: int
    upserted_count: int
    stale_deleted: int
    count_after: int
    chroma_path: str
    collection_name: str

def ingest_policies_naive(
    data_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    collection_name: str = NAIVE_COLLECTION_NAME,
) -> IngestStats:
    """Chunk policies/ and idempotently sync into ChromaDB without creating duplicates."""
    policies_dir = data_dir / "policies"
    chunks = load_and_chunk_policies(
        policies_dir=policies_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    unique_files = {c.source_file for c in chunks}

    collection = get_chroma_collection(data_dir=data_dir, collection_name=collection_name)
    count_before = collection.count()

    existing = collection.get(include=[])
    existing_ids = set(existing.get("ids", []))
    target_ids = [c.chunk_id for c in chunks]
    target_id_set = set(target_ids)

    stale_ids = sorted(existing_ids - target_id_set)
    if stale_ids:
        collection.delete(ids=stale_ids)

    collection.upsert(
        ids=target_ids,
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "source_file": c.source_file,
                "chunk_index": c.chunk_index,
                "token_count": c.token_count,
                "start_token": c.start_token,
                "end_token": c.end_token,
            }
            for c in chunks
        ],
    )

    count_after = collection.count()
    return IngestStats(
        files_processed=len(unique_files),
        chunks_built=len(chunks),
        count_before=count_before,
        upserted_count=len(chunks),
        stale_deleted=len(stale_ids),
        count_after=count_after,
        chroma_path=str(data_dir / "chroma"),
        collection_name=collection_name,
    )