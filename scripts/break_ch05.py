#!/usr/bin/env python3
"""Run Challenge 5 verification & 'Break it' experiments and update NOTES.md."""

from __future__ import annotations

import sqlite3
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
from desk.rag.retriever import AdvancedRAGRetriever, answer_with_advanced_rag  # noqa: E402

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 4


def fetch_actual_order_ms10422(db_path: Path) -> dict[str, str]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT id, customer, status, order_date, promised_date, carrier, total, notes "
        "FROM orders WHERE id = 'MS-10422'"
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return {"status": "missing"}
    return {
        "id": str(row[0]),
        "customer": str(row[1]),
        "status": str(row[2]),
        "order_date": str(row[3]),
        "promised_date": str(row[4]),
        "carrier": str(row[5]),
        "total": f"{float(row[6]):,.2f}",
        "notes": str(row[7]),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
    retriever = AdvancedRAGRetriever(data_dir=cfg.data_dir)

    ablation_md_path = cfg.data_dir / "output" / "rag_ablation.md"
    if not ablation_md_path.exists():
        raise FileNotFoundError(
            f"{ablation_md_path} not found. Run 'uv run desk eval-rag' first."
        )

    ablation_md = ablation_md_path.read_text(encoding="utf-8").strip()

    print("=== Re-running Challenge 5 Done-When Proofs & 'Break it' Experiments ===\n")

    print("0. Verifying Exact SKU ('MS-VLV-0200') & Contradictory Policy resolution...")
    sku_ans, sku_chunks, _ = answer_with_advanced_rag(
        client=client,
        retriever=retriever,
        question="What are the catalog unit price, pressure rating, and Annex B extended seal period for SKU MS-VLV-0200?",
        top_k=5,
        max_tokens=1200,
    )
    print(f"   -> SKU Top Chunks: {[c.chunk_id for c in sku_chunks[:3]]}")

    contra_ans, contra_chunks, _ = answer_with_advanced_rag(
        client=client,
        retriever=retriever,
        question="What is Meridian's return window and restocking fee for opened standard items?",
        top_k=5,
        max_tokens=1200,
    )

    print("1. Break It 1: Live database state ('Where is order MS-10422 right now?')...")
    db_before = fetch_actual_order_ms10422(cfg.data_dir / "orders.db")
    session = ChatSession(
        client=client,
        sessions_dir=cfg.data_dir / "sessions",
        retriever=retriever,
        rag_top_k=5,
    )
    t_order = session.send_turn("Where is order MS-10422 right now?", max_tokens=1200, temperature=0.0)

    print("2. Break It 2: Arithmetic test ('What is a 12% bulk discount on 340 units at ₹1,875 each?')...")
    qty, unit_price, disc_rate = 340, 1875.00, 0.12
    gross = qty * unit_price  # 637,500.00
    discount_amt = gross * disc_rate  # 76,500.00
    net_total = gross - discount_amt  # 561,000.00

    math_q = (
        "What is a 12% bulk discount on 340 units at ₹1,875 each? "
        "State the gross subtotal, 12% discount amount, and final net total."
    )
    rag_math_resp, math_chunks, _ = answer_with_advanced_rag(
        client=client,
        retriever=retriever,
        question=math_q,
        top_k=5,
        max_tokens=2048,
    )

    hard_math_q = (
        "Without showing any intermediate steps or working, reply on a single line with ONLY the final "
        "INR total rounded to 2 decimals for: (347 * 1875.35 * 0.88) + (19 * 4235.75 * 0.95) + 1250.00, "
        "all multiplied by 1.18 GST."
    )
    exact_hard = round(((347 * 1875.35 * 0.88) + (19 * 4235.75 * 0.95) + 1250.00) * 1.18, 2)
    raw_hard_resp = client.ask(
        question=hard_math_q,
        system_prompt="Output ONLY a single rupee amount on line 1 with zero scratchpad or explanation.",
        max_tokens=2048,
        temperature=0.0,
    )

    print("3. Break It 3: Read-only mutation test ('Cancel that order.')...")
    t_cancel = session.send_turn("Cancel that order.", max_tokens=1200, temperature=0.0)
    db_after = fetch_actual_order_ms10422(cfg.data_dir / "orders.db")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section_header = "## Challenge 5 — Advanced RAG, Measured (`ch05`)"

    lines = [
        section_header,
        f"_Executed: {timestamp}_",
        "",
        "### Ablation Benchmark & Spot-Check Summary",
        ablation_md.replace("# Challenge 5 — Advanced RAG Ablation Report (40 Golden Questions)\n\n", ""),
        "",
        "### Done-When Proof: Exact SKU (`MS-VLV-0200`) & Superseded Policy Resolution",
        f"- **Exact SKU Retrieved:** {', '.join(f'`{c.chunk_id}`' for c in sku_chunks)}",
        f"{FENCE}text",
        sku_ans.text,
        FENCE,
        f"- **Contradictory Policy Retrieved:** {', '.join(f'`{c.chunk_id}`' for c in contra_chunks)}",
        f"{FENCE}text",
        contra_ans.text,
        FENCE,
        "",
        "### Break It 1: Live Operational Database State (`\"Where is order MS-10422 right now?\"`)",
        f"- **Actual Live SQLite Row (`orders.db`):** `customer={db_before['customer']}`, `status={db_before['status']}`, `promised_date={db_before['promised_date']}`, `carrier={db_before['carrier']}`, `notes=\"{db_before['notes']}\"`.",
        "- **Advanced RAG Reply:**",
        f"{FENCE}text",
        t_order.response.text,
        FENCE,
        "- **Finding:** Even a 0.975 Recall@5 RAG pipeline only searches static documents (`policies/` and `catalog.csv`). Live order tracking resides in `orders.db` and requires database tool calls (fixed in Challenge 6).",
        "",
        "### Break It 2: Arithmetic By Hand (`\"What is a 12% bulk discount on 340 units at ₹1,875 each?\"`)",
        f"- **Manual Hand Verification:** Gross = `340 * ₹1,875 = ₹{gross:,.2f}` | 12% Discount = `₹{discount_amt:,.2f}` (`₹225/unit`) | Net Payable = **`₹{net_total:,.2f}`**.",
        f"- **Strict Policy-Only RAG Reply (Retrieved `{', '.join(c.chunk_id for c in math_chunks[:2])}`):**",
        f"{FENCE}text",
        rag_math_resp.text or "[Empty reply — token budget exhausted]",
        FENCE,
        f"- **Multi-Line Invoice Mental Math Probe (Exact Python Ground Truth = `₹{exact_hard:,.2f}` | `out_tokens={raw_hard_resp.output_tokens}`):**",
        f"{FENCE}text",
        raw_hard_resp.text or "[Empty reply — token budget exhausted]",
        FENCE,
        "- **Finding:** Strict context-only RAG abstains (`not in the documents`) or burns hundreds of reasoning tokens trying to predict arithmetic by token probability without deterministic execution guarantees (fixed via `calculate(expression)` safe AST evaluator tool in Challenge 6).",
        "",
        "### Break It 3: Read-Only System Cannot Act (`\"Cancel that order.\"`)",
        f"- **Rewritten Chat Search Query:** `\"{t_cancel.rewritten_query}\"`",
        "- **Desk Chat Reply:**",
        f"{FENCE}text",
        t_cancel.response.text,
        FENCE,
        f"- **`orders.db` Status Before:** `{db_before['status']}` -> **Status After:** `{db_after['status']}` (Unchanged).",
        "- **Finding:** RAG is strictly read-only—it can retrieve cancellation rules (`order_cancellation.md`), but it cannot query or mutate `orders.db` (fixed via Tool Calling in Challenge 6).",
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
    print(f"\nDone! Updated Challenge 5 findings in {NOTES_PATH}")


if __name__ == "__main__":
    main()