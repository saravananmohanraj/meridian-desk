from __future__ import annotations
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desk.config import DeskConfig  # noqa: E402
from desk.llm.client import DeskLLMClient  # noqa: E402
from desk.tools.runner import ToolCallRecord, ToolRegistry, run_single_tool_turn  # noqa: E402

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 4


def fmt_calls(records: list[ToolCallRecord]) -> str:
    if not records:
        return "_None_"
    return ", ".join(
        f"`{r.name}({json.dumps(r.arguments)})` -> `{'OK' if r.ok else r.error_code}` ({r.latency_ms:.1f}ms)"
        for r in records
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
    registry = ToolRegistry(data_dir=cfg.data_dir)

    print("=== Running Challenge 6 Done-When Proofs & 'Break it' Experiment ===\n")

    print("1. Done-When A: Live order status from orders.db ('Where is order MS-10422 right now?')...")
    order_out = run_single_tool_turn(
        client=client,
        registry=registry,
        question="Where is order MS-10422 right now, what items are on it, and which carrier is assigned?",
    )

    print("2. Done-When B: Parallel multi-tool call + deterministic calculator math...")
    math_out = run_single_tool_turn(
        client=client,
        registry=registry,
        question=(
            "Check our bulk pricing policy and calculate both the 12% discount amount "
            "and final net total for 340 units of MS-VLV-0200 at ₹1,875 each, and check current stock for MS-VLV-0200."
        ),
    )

    print("3. Done-When C: Unknown order ID & unsafe expression structured error handling...")
    unknown_out = run_single_tool_turn(
        client=client,
        registry=registry,
        question="Where is order MS-99999 right now?",
    )
    unsafe_calc = registry.execute_one(
        call_id="selftest_unsafe",
        name="calculate",
        raw_arguments={"expression": "__import__('os').system('whoami')"},
    )
    bad_schema = registry.execute_one(
        call_id="selftest_bad_args",
        name="get_order",
        raw_arguments={"wrong_param": 123},
    )

    print("4. Break It: Multi-step Apex Industries delayed-order chain (single-round bottleneck)...")
    apex_prompt = (
        "For every Apex Industries order delayed more than 5 days, check whether the items "
        "are back in stock and draft an apology quoting the right policy clause."
    )
    apex_out = run_single_tool_turn(
        client=client,
        registry=registry,
        question=apex_prompt,
        max_tokens=1800,
    )

    blocked_fmt = (
        "\n".join(
            f"  - `{tc['name']}({json.dumps(tc.get('arguments', {}))})` -> **BLOCKED (Round 2 not allowed in Ch06)**"
            for tc in apex_out.blocked_followup_calls
        )
        if apex_out.blocked_followup_calls
        else "  - _Model halted after Round 1 without line-item SKUs or stock counts._"
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section_header = "## Challenge 6 — Tool Calling (`ch06`)"

    lines = [
        section_header,
        f"_Executed: {timestamp}_",
        "",
        "### Done-When Proofs: Live DB Lookup, Multi-Tool Calculator & Structured Error Handling",
        f"- **1. Live `orders.db` Lookup (`MS-10422`):** Tools called: {fmt_calls(order_out.executed_calls)}",
        f"{FENCE}text",
        order_out.response.text,
        FENCE,
        f"- **2. Simultaneous Multi-Tool + Safe AST Calculator (`340 * ₹1,875` @ 12% off):** Tools called: {fmt_calls(math_out.executed_calls)}",
        f"{FENCE}text",
        math_out.response.text,
        FENCE,
        f"- **3. Graceful Unknown Order (`MS-99999`) & Guarded Tool Failures:** Tools called: {fmt_calls(unknown_out.executed_calls)}",
        f"  - AST Injection Guard (`__import__('os')...`): `{unsafe_calc.result_json}`",
        f"  - Schema Validation Guard (`wrong_param`): `{bad_schema.result_json}`",
        f"{FENCE}text",
        unknown_out.response.text,
        FENCE,
        "",
        "### Break It: Multi-Step Dependent Task on a Single-Round Tool Runner",
        f"- **Prompt:** `\"{apex_prompt}\"`",
        f"- **Round 1 Tools Executed Simultaneously:** {fmt_calls(apex_out.executed_calls)}",
        "- **Dependent Round 2 Tool Calls Requested by Model (Unreachable in 1-Round Runner):**",
        blocked_fmt,
        "- **Desk Final Single-Round Output:**",
        f"{FENCE}text",
        apex_out.response.text,
        FENCE,
        "- **Finding:** This task requires a **4-stage dependent chain** where each step's arguments come from the previous step's output:",
        "  1. `list_orders(customer='Apex Industries', status='delayed')` + `search_policies(...)` -> discovers `MS-10105`, `MS-10210`, `MS-10315` and Policy `POL-SHP-2026 Section 4.2`.",
        "  2. `get_order('MS-10105')`, `get_order('MS-10210')`, `get_order('MS-10315')` -> discovers the 6 line-item SKUs on those delayed orders.",
        "  3. `check_stock(sku)` across all 6 SKUs -> discovers `MS-VLV-0150` (`stock=0`) and `MS-ELC-0220` (`stock=0`) are out of stock while `MS-VLV-0200`, `MS-FST-0080`, `MS-PMP-0450`, and `MS-PPE-0110` are in stock.",
        "  4. `draft_email(...)` -> writes the formal apology and split-dispatch notice to `outbox/`.",
        "  Hard-coding that sequence in Python would make *us* the planner for one narrow prompt. Challenge 7 solves this generally with an autonomous ReAct agent loop and stop budgets.",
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
    print(f"\nDone! Challenge 6 proofs & Break-It findings written to {NOTES_PATH}")
    print(f"Tool invocation log written to: {registry.log_path}")


if __name__ == "__main__":
    main()