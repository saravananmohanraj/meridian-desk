from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken

EFFECTIVE_DATE_RE = re.compile(r"^Effective Date:\s*(\d{4}-\d{2}-\d{2})", re.IGNORECASE)
DOC_ID_RE = re.compile(r"^Document ID:\s*([A-Za-z0-9_-]+)", re.IGNORECASE)
YEAR_SUFFIX_RE = re.compile(r"_\d{4}$")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    token_count: int
    start_token: int
    end_token: int


@dataclass(frozen=True)
class StructuredChunk:
    chunk_id: str
    source_file: str
    source_type: str  # "policy" | "catalog"
    chunk_index: int
    title: str
    doc_id: str
    section: str
    policy_topic: str
    effective_date: str
    effective_date_int: int
    text: str
    token_count: int


def chunk_markdown_fixed(
    source_file: str,
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[PolicyChunk]:
    """Challenge 4 baseline: split text into fixed-size token windows with overlap."""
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
        all_chunks.extend(
            chunk_markdown_fixed(
                source_file=md_path.name,
                text=raw_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return all_chunks


def _date_to_int(date_str: str) -> int:
    digits = date_str.replace("-", "").strip()
    return int(digits) if len(digits) == 8 and digits.isdigit() else 0


def _derive_policy_topic(source_file: str) -> str:
    stem = Path(source_file).stem.lower()
    return YEAR_SUFFIX_RE.sub("", stem)


def _split_blocks_preserving_tables(lines: list[str]) -> list[str]:
    """Group section lines into atomic blocks where Markdown pipe tables stay whole."""
    blocks: list[str] = []
    para_buf: list[str] = []
    table_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            joined = "\n".join(para_buf).strip()
            if joined:
                blocks.append(joined)
            para_buf.clear()

    def flush_table() -> None:
        if table_buf:
            joined = "\n".join(table_buf).strip()
            if joined:
                blocks.append(joined)
            table_buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            flush_para()
            table_buf.append(line)
        else:
            if table_buf:
                flush_table()
            if not stripped:
                flush_para()
            else:
                para_buf.append(line)

    flush_table()
    flush_para()
    return blocks


def chunk_markdown_structured(
    source_file: str,
    text: str,
    max_section_tokens: int = 650,
) -> list[StructuredChunk]:
    """Split Markdown on ## / ### headings, keep tables whole, and prepend metadata headers."""
    enc = tiktoken.get_encoding("cl100k_base")
    raw_lines = text.strip().splitlines()
    if not raw_lines:
        return []

    title = Path(source_file).stem.replace("_", " ").title()
    effective_date = "1970-01-01"
    doc_id = Path(source_file).stem.upper()
    body_lines: list[str] = []

    for line in raw_lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            title = stripped[2:].strip()
            continue
        m_date = EFFECTIVE_DATE_RE.match(stripped)
        if m_date:
            effective_date = m_date.group(1)
            continue
        m_doc = DOC_ID_RE.match(stripped)
        if m_doc:
            doc_id = m_doc.group(1)
            continue
        body_lines.append(line)

    sections: list[tuple[str, list[str]]] = []
    current_h2 = ""
    current_h3 = ""
    buf: list[str] = []

    def current_label() -> str:
        if current_h2 and current_h3:
            return f"{current_h2} — {current_h3}"
        return current_h3 or current_h2 or "Overview"

    def flush_section() -> None:
        has_content = any(ln.strip() for ln in buf)
        if has_content:
            sections.append((current_label(), list(buf)))
        buf.clear()

    for line in body_lines:
        stripped = line.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            flush_section()
            current_h2 = stripped[3:].strip()
            current_h3 = ""
        elif stripped.startswith("### "):
            flush_section()
            current_h3 = stripped[4:].strip()
        else:
            buf.append(line)
    flush_section()

    policy_topic = _derive_policy_topic(source_file)
    eff_int = _date_to_int(effective_date)
    chunks: list[StructuredChunk] = []
    chunk_idx = 1

    for sec_label, sec_lines in sections:
        blocks = _split_blocks_preserving_tables(sec_lines)
        if not blocks:
            continue

        header_line = (
            f"[Document: {title} | Doc ID: {doc_id} | "
            f"Section: {sec_label} | Effective Date: {effective_date}]"
        )
        heading_line = f"## {sec_label}"

        packed_blocks: list[str] = []
        packed_tokens = 0

        def emit_chunk(b_list: list[str]) -> None:
            nonlocal chunk_idx
            body_str = "\n\n".join(b_list).strip()
            if not body_str:
                return
            full_text = f"{header_line}\n{heading_line}\n{body_str}"
            tok_count = len(enc.encode(full_text))
            chunks.append(
                StructuredChunk(
                    chunk_id=f"{source_file}#{chunk_idx}",
                    source_file=source_file,
                    source_type="policy",
                    chunk_index=chunk_idx,
                    title=title,
                    doc_id=doc_id,
                    section=sec_label,
                    policy_topic=policy_topic,
                    effective_date=effective_date,
                    effective_date_int=eff_int,
                    text=full_text,
                    token_count=tok_count,
                )
            )
            chunk_idx += 1

        for block in blocks:
            b_tok = len(enc.encode(block))
            if packed_blocks and (packed_tokens + b_tok > max_section_tokens):
                emit_chunk(packed_blocks)
                packed_blocks = [block]
                packed_tokens = b_tok
            else:
                packed_blocks.append(block)
                packed_tokens += b_tok

        if packed_blocks:
            emit_chunk(packed_blocks)

    return chunks


def chunk_catalog_csv(catalog_path: Path) -> list[StructuredChunk]:
    """Build structured SKU chunks from catalog.csv for exact identifier and spec lookup."""
    if not catalog_path.exists():
        return []

    enc = tiktoken.get_encoding("cl100k_base")
    chunks: list[StructuredChunk] = []

    with catalog_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            sku = row["sku"].strip().upper()
            name = row["name"].strip()
            category = row["category"].strip()
            price = float(row["unit_price"])
            specs = row["specs"].strip()

            header = (
                f"[Document: Meridian Supply Co. Product Catalog | Doc ID: CAT-2026 | "
                f"Section: {category} ({sku}) | Effective Date: 2026-01-01]"
            )
            body = (
                f"{header}\n"
                f"SKU: {sku}\n"
                f"Product Name: {name}\n"
                f"Category: {category}\n"
                f"Catalog Unit Price: ₹{price:,.2f} INR\n"
                f"Technical Specifications: {specs}"
            )
            chunks.append(
                StructuredChunk(
                    chunk_id=f"catalog.csv#{sku}",
                    source_file="catalog.csv",
                    source_type="catalog",
                    chunk_index=idx,
                    title="Meridian Supply Co. Product Catalog",
                    doc_id="CAT-2026",
                    section=f"{category} — {sku}",
                    policy_topic=f"catalog_{sku.lower()}",
                    effective_date="2026-01-01",
                    effective_date_int=20260101,
                    text=body,
                    token_count=len(enc.encode(body)),
                )
            )
    return chunks


def load_and_chunk_advanced(
    data_dir: Path,
    include_catalog: bool = True,
) -> list[StructuredChunk]:
    policies_dir = data_dir / "policies"
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    md_files = sorted(policies_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown (.md) policy files found in {policies_dir}")

    all_chunks: list[StructuredChunk] = []
    for md_path in md_files:
        raw_text = md_path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown_structured(source_file=md_path.name, text=raw_text))

    if include_catalog:
        catalog_path = data_dir / "catalog.csv"
        all_chunks.extend(chunk_catalog_csv(catalog_path))

    return all_chunks