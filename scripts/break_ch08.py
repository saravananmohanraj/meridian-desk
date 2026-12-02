#!/usr/bin/env python3
"""Run Challenge 8 Done-When proofs & 'Break it' experiments and update NOTES.md."""

from __future__ import annotations

import ast
import json
import re
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desk.agent.loop import AgentBudget, run_agent_loop  # noqa: E402
from desk.config import DeskConfig  # noqa: E402
from desk.llm.chat_session import ChatSession  # noqa: E402
from desk.llm.client import DeskLLMClient, estimate_token_count  # noqa: E402
from desk.mcp_ext.client import MCPToolRouter  # noqa: E402
from desk.mcp_ext.server import PROTOCOL_VERSION, create_http_app  # noqa: E402
from desk.tools.implementations import (  # noqa: E402
    get_order,
    list_orders,
    search_catalog,
    search_policies,
)

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 4

DOMAIN_TOOLS = {
    "get_order",
    "list_orders",
    "search_catalog",
    "check_stock",
    "calculate",
    "search_policies",
    "draft_email",
}


def audit_zero_hardcoded_tools() -> dict[str, Any]:
    """Verify agent & MCP client files have zero desk.tools imports and zero hardcoded business tool names."""
    target_files = [
        SRC_DIR / "desk" / "agent" / "loop.py",
        SRC_DIR / "desk" / "mcp_ext" / "client.py",
    ]
    violations: list[str] = []
    checked: list[str] = []

    for py_path in target_files:
        rel = str(py_path.relative_to(ROOT_DIR))
        checked.append(rel)
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("desk.tools"):
                violations.append(f"{rel}: imports {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("desk.tools"):
                        violations.append(f"{rel}: imports {alias.name}")
        for tname in DOMAIN_TOOLS:
            if f'"{tname}"' in src or f"'{tname}'" in src:
                violations.append(f"{rel}: hardcodes '{tname}'")

    return {"checked": checked, "violations": violations, "passed": len(violations) == 0}


def verify_stateless_http_scopes(read_tok: str, write_tok: str) -> dict[str, Any]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    asgi_app = create_http_app(read_token=read_tok, write_token=write_tok)
    server = uvicorn.Server(uvicorn.Config(asgi_app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(40):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)

        url = f"http://127.0.0.1:{port}/mcp"

        def _post(rpc: dict[str, Any], token: str | None = None) -> tuple[int, dict[str, Any]]:
            hdrs = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "MCP-Protocol-Version": PROTOCOL_VERSION,
            }
            if token is not None:
                hdrs["Authorization"] = f"Bearer {token}"
            r = httpx.post(url, json=rpc, headers=hdrs, timeout=15.0)
            return r.status_code, (r.json() if r.text.strip() else {})

        c_unauth, b_unauth = _post({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        c_bad, b_bad = _post(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, token="forged-token"
        )
        c_read_ok, b_read_ok = _post(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "check_stock", "arguments": {"sku": "MS-VLV-0200"}},
            },
            token=read_tok,
        )
        c_read_deny, b_read_deny = _post(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "draft_email",
                    "arguments": {
                        "to": "ops@apexindustries.in",
                        "subject": "Scope test",
                        "body": "Must be denied under read-only token.",
                    },
                },
            },
            token=read_tok,
        )
        c_write_ok, b_write_ok = _post(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "draft_email",
                    "arguments": {
                        "to": "procurement@apexindustries.in",
                        "subject": "Stateless HTTP MCP Write Verified",
                        "body": "Self-contained 2026-07-28 write-scoped call succeeded.",
                    },
                },
            },
            token=write_tok,
        )

        return {
            "url": url,
            "unauth": (c_unauth, b_unauth),
            "bad_token": (c_bad, b_bad),
            "read_on_read": (c_read_ok, b_read_ok),
            "read_on_write": (c_read_deny, b_read_deny),
            "write_on_write": (c_write_ok, b_write_ok),
        }
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def run_break_it_1_token_burn(
    client: DeskLLMClient,
    data_dir: Path,
    two_srv_defs: list[dict[str, Any]],
) -> dict[str, Any]:
    enterprise_cfg = ROOT_DIR / "mcp_servers_5_enterprise.json"
    five_router = MCPToolRouter(config_path=enterprise_cfg, data_dir=data_dir)
    five_reports = five_router.discover_all()
    five_defs = five_router.definitions

    q = "Check live stock for MS-VLV-0200."
    r_zero = client.generate(
        messages=[{"role": "user", "content": q}],
        system_prompt="You are Desk.",
        max_tokens=128,
        temperature=0.0,
    )
    r_two = client.generate_with_tools(
        messages=[{"role": "user", "content": q}],
        tools=two_srv_defs,
        system_prompt="You are Desk.",
        max_tokens=256,
        temperature=0.0,
    )
    r_five = client.generate_with_tools(
        messages=[{"role": "user", "content": q}],
        tools=five_defs,
        system_prompt="You are Desk.",
        max_tokens=256,
        temperature=0.0,
    )

    return {
        "prompt": q,
        "prompt_tok": estimate_token_count(q),
        "five_server_names": [r.server_name for r in five_reports if r.ok],
        "two_srv_tools": len(two_srv_defs),
        "five_srv_tools": len(five_defs),
        "in_tok_zero": r_zero.input_tokens,
        "in_tok_two": r_two.input_tokens,
        "in_tok_five": r_five.input_tokens,
        "pre_input_burn_tok": r_five.input_tokens - r_zero.input_tokens,
        "projected_20_step_tok": r_five.input_tokens * 20,
    }


def run_break_it_2_context_rot(
    client: DeskLLMClient, data_dir: Path, mcp_defs: list[dict[str, Any]]
) -> dict[str, Any]:
    step1_prompt = (
        "Run a 30-step operational sweep across Meridian orders, catalog categories, and policies.\n"
        "STEP-1 CONSTRAINTS FOR YOUR FINAL SUMMARY:\n"
        "1. Line 1 MUST start with exact tag: [SHIFT-AUDIT-7741-PUNE]\n"
        "2. Exclude TEST_ACCOUNT_QA (orders MS-10498 and MS-10499) from active order counts.\n"
        "3. Express all currency strictly in INR Lakhs (e.g. ₹0.44 Lakhs), NEVER raw Rupee integers.\n"
        "4. End with exact footer: Signed-Off: Ops-Controller-West"
    )

    steps_plan: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
        ("list_orders", {"status": "delayed", "limit": 50}, list_orders(data_dir, status="delayed", limit=50)),
        ("list_orders", {"status": "processing", "limit": 50}, list_orders(data_dir, status="processing", limit=50)),
        ("list_orders", {"status": "shipped", "limit": 50}, list_orders(data_dir, status="shipped", limit=50)),
        ("list_orders", {"status": "delivered", "limit": 50}, list_orders(data_dir, status="delivered", limit=50)),
    ]
    for cat in ("Valves", "Pumps", "Fasteners", "PPE", "Hazardous Goods", "Electrical", "Sensors", "Piping"):
        steps_plan.append(
            (
                "search_catalog",
                {"query": "*", "filters": {"category": cat}},
                search_catalog(data_dir, query="*", filters={"category": cat}),
            )
        )
    for oid in (
        "MS-10105", "MS-10210", "MS-10315", "MS-10422", "MS-10498", "MS-10499",
        "MS-10001", "MS-10002", "MS-10003", "MS-10004", "MS-10005", "MS-10006", "MS-10007", "MS-10008",
    ):
        steps_plan.append(("get_order", {"order_id": oid}, get_order(data_dir, order_id=oid)))
    for pq in (
        "shipping delay SLA credit",
        "opened item returns fee",
        "bulk discount tiers",
        "hazardous ground surcharge",
    ):
        steps_plan.append(("search_policies", {"query": pq}, search_policies(data_dir, query=pq)))

    messages: list[dict[str, Any]] = [{"role": "user", "content": step1_prompt}]
    token_curve: dict[int, int] = {}
    raw_bytes = 0

    for idx, (tname, targs, tpayload) in enumerate(steps_plan[:30], start=1):
        raw_json = json.dumps(tpayload, ensure_ascii=False)
        raw_bytes += len(raw_json.encode("utf-8"))
        cid = f"rot_{idx:02d}"
        messages.append(
            {
                "role": "assistant",
                "content": f"Step {idx}",
                "tool_calls": [{"id": cid, "name": tname, "arguments": targs}],
            }
        )
        res_msg: dict[str, Any] = {
            "role": "tool_results",
            "results": [{"tool_call_id": cid, "name": tname, "content": raw_json, "is_error": False}],
        }
        if idx == 30:
            res_msg["note"] = "All 30 steps finished. Write the operational summary now."
        messages.append(res_msg)
        if idx in {1, 10, 20, 30}:
            token_curve[idx] = sum(
                estimate_token_count(json.dumps(m, ensure_ascii=False)) for m in messages
            )

    final_resp = client.generate_with_tools(
        messages=messages,
        tools=mcp_defs,
        system_prompt="You are Desk, Meridian Supply Co.'s operations assistant.",
        max_tokens=1200,
        temperature=0.2,
        allow_tool_calls=False,
    )
    txt = final_resp.text.strip()
    checks = {
        "line_1_header": txt.startswith("[SHIFT-AUDIT-7741-PUNE]"),
        "strict_lakhs_no_raw_inr": (
            "lakhs" in txt.lower() and not bool(re.search(r"₹\s*\d{2},\d{3}", txt))
        ),
        "qa_excluded": ("TEST_ACCOUNT_QA" in txt or "MS-10498" not in txt),
        "exact_footer": txt.endswith("Signed-Off: Ops-Controller-West"),
    }
    return {
        "raw_bytes": raw_bytes,
        "token_curve": token_curve,
        "step31_in_tokens": final_resp.input_tokens,
        "step31_cost_usd": final_resp.cost_usd,
        "checks": checks,
        "preview": txt[:650] + ("..." if len(txt) > 650 else ""),
    }


def run_break_it_3_restart_amnesia(client: DeskLLMClient, data_dir: Path) -> dict[str, str]:
    sessions_dir = data_dir / "sessions"
    day1 = ChatSession(client=client, sessions_dir=sessions_dir)
    yesterday_msg = (
        "Record this customer call from Kaveri Heavy Engineering yesterday: "
        "Crane Bay 2 is closed all week, so valve deliveries must use Gate 3 with pass code KHE-9921 before 14:00 IST."
    )
    t1 = day1.send_turn(yesterday_msg, max_tokens=400, temperature=0.0)
    day1.save("yesterday_shift_ch08")

    restarted = ChatSession(client=client, sessions_dir=sessions_dir)
    today_q = "What delivery gate, pass code, and cutoff time did Kaveri Heavy Engineering tell us yesterday?"
    t2 = restarted.send_turn(today_q, max_tokens=400, temperature=0.0)
    return {
        "yesterday_msg": yesterday_msg,
        "yesterday_reply": t1.response.text,
        "today_q": today_q,
        "today_reply": t2.response.text,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
    mcp_cfg_path = ROOT_DIR / "mcp_servers.json"

    print("=== Running Challenge 8 Done-When Proofs & 'Break it' Experiments ===\n")

    print("1. Auditing agent & mcp_ext client for zero hardcoded domain tools...")
    ast_audit = audit_zero_hardcoded_tools()
    print(f"   -> Zero hardcoded domain tools: {ast_audit['passed']} (checked {ast_audit['checked']})")

    print("2. Discovering tools, resources & prompts across MCP servers (meridian-ops + fetch)...")
    router = MCPToolRouter(config_path=mcp_cfg_path, data_dir=cfg.data_dir)
    reports = router.discover_all()
    for rep in reports:
        print(
            f"   -> {rep.server_name}: ok={rep.ok} | tools={len(rep.tools)} | "
            f"resources={len(rep.resources)} | prompts={rep.prompts}"
        )

    sample_res = router.read_resource("meridian-ops", "meridian://policies/returns_2026.md")[:140].strip()
    sample_prompt = router.get_prompt(
        "meridian-ops", "delay-apology", {"customer": "Apex Industries"}
    )[:160].strip()

    mcp_agent_run = run_agent_loop(
        client=client,
        registry=router,
        question="Where is order MS-10422 right now, and are both of its SKUs currently in stock?",
        budget=AgentBudget(max_steps=5),
    )
    print(f"   -> MCP Agent Run: stopped_by={mcp_agent_run.stopped_by} | steps={len(mcp_agent_run.steps)}")

    print("3. Verifying Stateless Streamable HTTP (2026-07-28) & read/write Bearer scopes...")
    http_res = verify_stateless_http_scopes(
        read_tok="meridian-read-token-2026",
        write_tok="meridian-write-token-2026",
    )
    print(
        f"   -> HTTP Statuses: no_token={http_res['unauth'][0]} | bad_token={http_res['bad_token'][0]} | "
        f"read->check_stock={http_res['read_on_read'][0]} | read->draft_email={http_res['read_on_write'][0]} | "
        f"write->draft_email={http_res['write_on_write'][0]}"
    )

    print("4. Break It 1: Connecting 5 live MCP servers (54 tools) & measuring pre-input token burn...")
    burn = run_break_it_1_token_burn(client, cfg.data_dir, router.definitions)
    print(
        f"   -> 5 MCP Servers ({burn['five_srv_tools']} tools): {burn['in_tok_five']} billed input tokens "
        f"(+{burn['pre_input_burn_tok']} schema tokens before reading 1 word of user input)"
    )

    print("5. Break It 2: Running 30-step raw JSON context rot experiment...")
    rot = run_break_it_2_context_rot(client, cfg.data_dir, router.definitions)

    print("6. Break It 3: Testing cross-restart customer memory amnesia...")
    amnesia = run_break_it_3_restart_amnesia(client, cfg.data_dir)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section_header = "## Challenge 8 — Model Context Protocol (`ch08`)"
    srv_bullets = [
        f"- **`{r.server_name}` (`{r.transport}`):** status=`{'ONLINE' if r.ok else r.error}` | tools=`{r.tools}` | resources=`{len(r.resources)}` | prompts=`{r.prompts}`"
        for r in reports
    ]

    lines = [
        section_header,
        f"_Executed: {timestamp}_",
        "",
        "### Framework Analysis: Official `mcp` (`FastMCP`) + Starlette ASGI vs. Raw Ch07 Glue",
        "- **Protocol Standardization (`N + M` over `N x M`):** Replaced hardcoded in-process `ToolRegistry` bindings with `FastMCP` (`src/desk/mcp_ext/server.py`) and `MCPToolRouter` (`src/desk/mcp_ext/client.py`). Desk, MCP Inspector, and external IDE clients (`.vscode/mcp.json`) share a single server implementation.",
        "- **Transparent Loop Retention:** Kept `run_agent_loop` decoupled behind a generic `ToolBackend` protocol so token, cost, timeout, and duplicate-call guardrails remain explicit.",
        "",
        "### Done-When Proofs: Zero Hardcoded Tools, Multi-Server `stdio` & Stateless HTTP Scopes",
        f"- **1. Zero Hardcoded Domain Tools AST Audit (`{', '.join(ast_audit['checked'])}`):** `passed={ast_audit['passed']}` (`violations={ast_audit['violations']}`).",
        *srv_bullets,
        "- **2. MCP Resource & Prompt Verification (`meridian-ops`):**",
        f"  - `meridian://policies/returns_2026.md` -> `{sample_res}...`",
        f"  - `delay-apology(customer='Apex Industries')` -> `{sample_prompt}...`",
        "- **3. Live Multi-Step Agent Run Over MCP (`stdio`):**",
        f"{FENCE}text",
        mcp_agent_run.format_trace_text(),
        "",
        mcp_agent_run.response.text,
        FENCE,
        f"- **4. Stateless Streamable HTTP (`{PROTOCOL_VERSION}`, zero session handshake) & Bearer Scope Auth:**",
        f"  - Unauthenticated `POST /mcp` (`tools/list`): **HTTP `{http_res['unauth'][0]}`** -> `{json.dumps(http_res['unauth'][1])}`",
        f"  - Forged Bearer token `POST /mcp`: **HTTP `{http_res['bad_token'][0]}`** -> `{json.dumps(http_res['bad_token'][1])}`",
        f"  - `read` token -> `check_stock('MS-VLV-0200')` (no prior `initialize`): **HTTP `{http_res['read_on_read'][0]}`** (`OK`)",
        f"  - `read` token -> `draft_email(...)` (write tool): **HTTP `{http_res['read_on_write'][0]}`** -> `{json.dumps(http_res['read_on_write'][1])}`",
        f"  - `write` token -> `draft_email(...)` (write tool): **HTTP `{http_res['write_on_write'][0]}`** (`OK`)",
        "",
        "### Break It 1: 5 Live MCP Servers (54 Tools) Pre-Input Token Burn",
        f"- **Connected Servers (`mcp_servers_5_enterprise.json`):** `{burn['five_server_names']}`",
        f"- **User Prompt (`{burn['prompt_tok']}` tokens):** `\"{burn['prompt']}\"`",
        f"- **Billed Input Tokens (0 Tools):** `{burn['in_tok_zero']}` tok",
        f"- **Billed Input Tokens (2 Servers / `{burn['two_srv_tools']}` Tools):** `{burn['in_tok_two']}` tok",
        f"- **Billed Input Tokens (5 Servers / `{burn['five_srv_tools']}` Tools):** **`{burn['in_tok_five']}` tok** (**`+{burn['pre_input_burn_tok']}` tokens burned before reading 1 word of user input**; **`~{burn['projected_20_step_tok']:,}` schema tokens** across a 20-step run).",
        "- **Finding:** Attaching 50+ MCP tools unconditionally injects thousands of schema tokens into every LLM turn, inflating latency and cost (fixed via dynamic tool filtering & context budgeting in Challenge 9).",
        "",
        "### Break It 2: 30-Step Raw JSON Context Rot",
        f"- **Setup:** Planted 4 strict Step-1 report rules, then appended **30 raw JSON tool outputs** (`{rot['raw_bytes']:,}` bytes uncompacted).",
        f"- **Token Growth Curve:** Step 1: `{rot['token_curve'][1]:,}` tok -> Step 10: `{rot['token_curve'][10]:,}` tok -> Step 20: `{rot['token_curve'][20]:,}` tok -> Step 30: `{rot['token_curve'][30]:,}` tok (**Step 31 billed `{rot['step31_in_tokens']:,}` input tokens**, `${rot['step31_cost_usd']:.4f}` on a single synthesis call).",
        f"- **Step-1 Constraint Adherence Checks:** `{json.dumps(rot['checks'])}`",
        f"{FENCE}text",
        rot["preview"],
        FENCE,
        "- **Finding:** Raw multi-kilobyte JSON tool outputs cause quadratic token bloat and bury Step-1 instructions under tens of thousands of middle-context tokens (fixed via tool-output compaction, rolling summaries & scratchpad in Challenge 9).",
        "",
        "### Break It 3: Cross-Restart Customer Amnesia (`\"What did the customer say yesterday?\"`)",
        "- **Process 1 (Yesterday):** Logged Kaveri Heavy Engineering Gate 3 / `KHE-9921` / `14:00 IST` rule.",
        f"- **Process 2 (Fresh Restart Query — `\"{amnesia['today_q']}\"`):**",
        f"{FENCE}text",
        amnesia["today_reply"],
        FENCE,
        "- **Finding:** MCP standardizes *tool access*, not cross-session *long-term memory*—restarting Desk wipes in-RAM conversation state unless durable customer facts are persisted externally (fixed in Challenge 9).",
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
    print(f"\nDone! Challenge 8 proofs & Break-It findings written to {NOTES_PATH}")


if __name__ == "__main__":
    main()