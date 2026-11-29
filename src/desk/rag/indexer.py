from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from chromadb.utils import embedding_functions  # noqa: E402

from desk.rag.chunking import load_and_chunk_advanced, load_and_chunk_policies  # noqa: E402

NAIVE_COLLECTION_NAME = "meridian_policies_naive"
ADVANCED_COLLECTION_NAME = "meridian_knowledge_adv"
_EMBED_FN_CACHE: Any = None


def get_embedding_function() -> Any:
    """Return a cached local CPU embedding function."""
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
    """Challenge 4 baseline: fixed-window policy ingestion."""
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
    stale_ids = sorted(existing_ids - set(target_ids))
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

    return IngestStats(
        files_processed=len(unique_files),
        chunks_built=len(chunks),
        count_before=count_before,
        upserted_count=len(chunks),
        stale_deleted=len(stale_ids),
        count_after=collection.count(),
        chroma_path=str(data_dir / "chroma"),
        collection_name=collection_name,
    )


def ingest_advanced_knowledge(
    data_dir: Path,
    include_catalog: bool = True,
    collection_name: str = ADVANCED_COLLECTION_NAME,
    batch_size: int = 100,
) -> IngestStats:
    """Challenge 5 structure-aware policy + catalog ingestion with metadata headers."""
    chunks = load_and_chunk_advanced(data_dir=data_dir, include_catalog=include_catalog)
    unique_files = {c.source_file for c in chunks}

    collection = get_chroma_collection(data_dir=data_dir, collection_name=collection_name)
    count_before = collection.count()

    existing = collection.get(include=[])
    existing_ids = set(existing.get("ids", []))
    target_ids = [c.chunk_id for c in chunks]
    stale_ids = sorted(existing_ids - set(target_ids))
    if stale_ids:
        collection.delete(ids=stale_ids)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "source_file": c.source_file,
                    "source_type": c.source_type,
                    "chunk_index": c.chunk_index,
                    "title": c.title,
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "policy_topic": c.policy_topic,
                    "effective_date": c.effective_date,
                    "effective_date_int": c.effective_date_int,
                    "token_count": c.token_count,
                }
                for c in batch
            ],
        )

    return IngestStats(
        files_processed=len(unique_files),
        chunks_built=len(chunks),
        count_before=count_before,
        upserted_count=len(chunks),
        stale_deleted=len(stale_ids),
        count_after=collection.count(),
        chroma_path=str(data_dir / "chroma"),
        collection_name=collection_name,
    )