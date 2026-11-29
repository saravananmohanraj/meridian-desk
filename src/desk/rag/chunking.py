from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import tiktoken

@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    token_count: int
    start_token: int
    end_token: int

def chunk_markdown_fixed(
    source_file: str,
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[PolicyChunk]:
    """Split text into fixed-size token windows with overlap using cl100k_base."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(cleaned)
    stride = chunk_size - chunk_overlap

    chunks: list[PolicyChunk] = []
    chunk_idx = 1

    for start in range(0, len(tokens), stride):
        end = min(start + chunk_size, len(tokens))
        window_tokens = tokens[start:end]
        window_text = enc.decode(window_tokens).strip()
        if window_text:
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{source_file}#{chunk_idx}",
                    source_file=source_file,
                    chunk_index=chunk_idx,
                    text=window_text,
                    token_count=len(window_tokens),
                    start_token=start,
                    end_token=end,
                )
            )
            chunk_idx += 1

        if end >= len(tokens):
            break

    return chunks

def load_and_chunk_policies(
    policies_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[PolicyChunk]:
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    md_files = sorted(policies_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown (.md) policy documents found in {policies_dir}")

    all_chunks: list[PolicyChunk] = []
    for md_path in md_files:
        raw_text = md_path.read_text(encoding="utf-8")
        file_chunks = chunk_markdown_fixed(
            source_file=md_path.name,
            text=raw_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(file_chunks)

    return all_chunks