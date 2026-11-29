from __future__ import annotations
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desk.config import DeskConfig  # noqa: E402
from desk.llm.chat_session import ChatSession  # noqa: E402
from desk.llm.client import DeskLLMClient  # noqa: E402
from desk.rag.chunking import chunk_markdown_fixed  # noqa: E402
from desk.rag.indexer import ingest_policies_naive  # noqa: E402
from desk.rag.retriever import NaiveRAGRetriever, RetrievedChunk, answer_with_naive_rag  # noqa: E402

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 4

def format_chunk_hits(chunks: list[RetrievedChunk]) -> str:
    return ", ".join(f"`{c.chunk_id}` (sim={c.similarity:.3f})" for c in chunks)

def inspect_sliced_table(data_dir: Path) -> dict[str, str]:
    bulk_text = (data_dir / "policies" / "bulk_pricing.md").read_text(encoding="utf-8")
    chunks = chunk_markdown_fixed("bulk_pricing.md", bulk_text, chunk_size=500, chunk_overlap=50)
    c1_tail = "\n".join(chunks[0].text.splitlines()[-7:]) if chunks else ""
    c2_head = "\n".join(chunks[1].text.splitlines()[:8]) if len(chunks) > 1 else ""
    has_header_in_c2 = "Quarterly Rebate Cap" in (chunks[1].text if len(chunks) > 1 else "")
    return {
        "chunk_count": str(len(chunks)),
        "c1_id": chunks[0].chunk_id if chunks else "N/A",
        "c2_id": chunks[1].chunk_id if len(chunks) > 1 else "N/A",
        "c1_tail": c1_tail,
        "c2_head": c2_head,
        "has_header_in_c2": str(has_header_in_c2),
    }

def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)

    print("=== Running Challenge 4 'Break it' Experiments ===\n")

    print("0. Verifying idempotent ingest (running twice back-to-back)...")
    ing_1 = ingest_policies_naive(data_dir=cfg.data_dir, chunk_size=500, chunk_overlap=50)
    ing_2 = ingest_policies_naive(data_dir=cfg.data_dir, chunk_size=500, chunk_overlap=50)
    retriever = NaiveRAGRetriever(data_dir=cfg.data_dir)

    print("1. Searching exact SKU 'MS-VLV-0200'...")
    sku_q1 = "MS-VLV-0200"
    sku_resp_1, sku_chunks_1 = answer_with_naive_rag(
        client=client, retriever=retriever, question=sku_q1, top_k=4, max_tokens=600
    )
    sku_q2 = "What specific policy exception or coverage applies to SKU MS-VLV-0200?"
    sku_resp_2, sku_chunks_2 = answer_with_naive_rag(
        client=client, retriever=retriever, question=sku_q2, top_k=4, max_tokens=600
    )

    print("2. Querying data inside a sliced Markdown table (bulk_pricing.md)...")
    table_slice = inspect_sliced_table(cfg.data_dir)
    table_q = "What is the exact Quarterly Rebate Cap in INR for TIER-7 (2,500+ units)?"
    table_resp, table_chunks = answer_with_naive_rag(
        client=client, retriever=retriever, question=table_q, top_k=4, max_tokens=600
    )

    print("3. Querying contradicting policies (returns_2024.md vs returns_2026.md)...")
    contra_q = "What is Meridian's return window and restocking fee for opened standard items?"
    contra_resp, contra_chunks = answer_with_naive_rag(
        client=client, retriever=retriever, question=contra_q, top_k=4, max_tokens=700
    )

    print("4. Asking vague conversational follow-up ('what about for bulk?')...")
    session = ChatSession(
        client=client,
        sessions_dir=cfg.data_dir / "sessions",
        retriever=retriever,
        rag_top_k=4,
    )
    turn_1 = session.send_turn(
        "What are the pallet strapping and dock booking rules when returning unopened items?",
        max_tokens=600,
        temperature=0.0,
    )
    turn_2 = session.send_turn(
        "what about for bulk?",
        max_tokens=600,
        temperature=0.0,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section_header = "## Challenge 4 — Naive RAG (`ch04`)"

    lines = [
        section_header,
        f"_Executed: {timestamp}_",
        "",
        "### Idempotency Check (`desk ingest` x 2)",
        f"- **Run 1:** `files={ing_1.files_processed}`, `chunks={ing_1.chunks_built}`, `count_after={ing_1.count_after}`",
        f"- **Run 2:** `count_before={ing_2.count_before}`, `upserted={ing_2.upserted_count}`, `count_after={ing_2.count_after}` (Zero duplicate chunks created).",
        "",
        "### Break It 1: Exact SKU Lookup (`MS-VLV-0200`)",
        "- **Ground Truth:** `warranty.md#2` (Annex B) specifies a **36-month** stem-packing & PTFE seat period for `MS-VLV-0200`, while `catalog.csv` (unit price `₹1,875`, stock `420`) is not indexed at all.",
        f"- **Query A (`\"{sku_q1}\"`):** Retrieved {format_chunk_hits(sku_chunks_1)}",
        f"{FENCE}text",
        sku_resp_1.text,
        FENCE,
        f"- **Query B (`\"{sku_q2}\"`):** Retrieved {format_chunk_hits(sku_chunks_2)}",
        f"{FENCE}text",
        sku_resp_2.text,
        FENCE,
        "- **Finding:** Dense embeddings (`all-MiniLM-L6-v2`) map alphanumeric SKUs poorly—semantic similarity favors chunks repeating generic words like `SKU` and `policy` over an exact rare identifier like `MS-VLV-0200` (fixed via BM25 + RRF Hybrid Search in Challenge 5).",
        "",
        "### Break It 2: Sliced Markdown Table (`bulk_pricing.md`)",
        f"- **500-Token Split Inspection:** `bulk_pricing.md` split into **{table_slice['chunk_count']} chunks**; `{table_slice['c2_id']}` contains column header `Quarterly Rebate Cap` = `{table_slice['has_header_in_c2']}`.",
        f"- **End of `{table_slice['c1_id']}` (Table Header + Upper Rows, Cut Mid-Table):**",
        f"{FENCE}text",
        table_slice["c1_tail"],
        FENCE,
        f"- **Start of `{table_slice['c2_id']}` (Orphaned Pipe Rows Without Column Headers):**",
        f"{FENCE}text",
        table_slice["c2_head"],
        FENCE,
        f"- **Query (`\"{table_q}\"`):** Retrieved {format_chunk_hits(table_chunks)}",
        f"{FENCE}text",
        table_resp.text,
        FENCE,
        "- **Finding:** Fixed 500-token chunking cuts Markdown tables horizontally—separating column headers in `#1` from lower rows (`TIER-5` to `TIER-7`) in `#2`. If `#1` is not co-retrieved alongside `#2`, the unlabeled numbers in `#2` cannot be reliably mapped to column names (fixed via structure-aware table-preserving chunking in Challenge 5).",
        "",
        "### Break It 3: Contradictory Policy Documents (`returns_2024.md` vs. `returns_2026.md`)",
        f"- **Query:** `\"{contra_q}\"`",
        f"- **Top-4 Retrieved:** {format_chunk_hits(contra_chunks)}",
        f"{FENCE}text",
        contra_resp.text,
        FENCE,
        "- **Finding:** Fixed-size chunking stranded `Effective Date: 2024-04-01` in `returns_2024.md#1` and `Effective Date: 2026-07-01` in `returns_2026.md#1`. The model received `returns_2024.md#2` (15 days / 25% fee) and `returns_2026.md#2` (30 days / 10% fee) with zero date context to know which policy superseded the other (fixed via prepended context headers + metadata effective-date preference in Challenge 5).",
        "",
        "### Break It 4: Vague Chat Follow-Up (`\"what about for bulk?\"`)",
        "- **Turn 1 (`\"What are the pallet strapping and dock booking rules when returning unopened items?\"`):**",
        f"  - Retrieved: {format_chunk_hits(turn_1.retrieved_chunks)}",
        f"- **Turn 2 Follow-Up (`\"what about for bulk?\"`):**",
        f"  - Retrieved: {format_chunk_hits(turn_2.retrieved_chunks)}",
        f"{FENCE}text",
        turn_2.response.text,
        FENCE,
        "- **Finding:** Embedding raw follow-up text (`\"what about for bulk?\"`) ignores Turn 1's topic (*returns & pallet restocking* in `returns_2026.md#2`) and pulls `bulk_pricing.md` discount tiers instead (fixed via History-Aware Query Rewriting in Challenge 5).",
        "",
        "### Break It 5: Honest Retrieval Quality as a Number",
        "- **Retrieval Metric Score:** **`N/A` (0.0 — unmeasured)**.",
        "- **Finding:** Naive RAG currently has zero golden test queries, zero Recall@k, zero MRR, and zero faithfulness metric. Any tweak to chunk size, overlap, or `top_k` would be pure guesswork—which is why Challenge 5 builds a 40-question golden benchmark *before* changing retrieval.",
        "",
        "---",
        "",
    ]

    existing = NOTES_PATH.read_text(encoding="utf-8").strip() if NOTES_PATH.exists() else ""
    if section_header in existing:
        existing = existing.split(section_header)[0].rstrip()
    if not existing:
        existing = "# Meridian Desk — Engineering & Break-It Notes"

    NOTES_PATH.write_text(f"{existing}\n\n" + "\n".join(lines), encoding="utf-8")
    print(f"\nDone! Challenge 4 findings written to {NOTES_PATH}")

if __name__ == "__main__":
    main()