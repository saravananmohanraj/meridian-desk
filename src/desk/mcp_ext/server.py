from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from mcp.server.fastmcp import FastMCP  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse, Response  # noqa: E402
from starlette.routing import Route  # noqa: E402

from desk.config import DeskConfig  # noqa: E402
from desk.memory.store import CustomerMemoryStore  # noqa: E402
from desk.tools.implementations import (  # noqa: E402
    ToolExecutionError,
    calculate as impl_calculate,
    check_stock as impl_check_stock,
    draft_email as impl_draft_email,
    get_order as impl_get_order,
    list_orders as impl_list_orders,
    search_catalog as impl_search_catalog,
    search_policies as impl_search_policies,
)

PROTOCOL_VERSION = "2026-07-28"

TOOL_SCOPES: dict[str, str] = {
    "get_order": "read",
    "list_orders": "read",
    "scan_orders_cursor": "read",
    "search_catalog": "read",
    "check_stock": "read",
    "calculate": "read",
    "search_policies": "read",
    "recall_customer_memory": "read",
    "draft_email": "write",
    "save_customer_memory": "write",
    "update_customer_memory": "write",
    "cancel_order": "write",
    "delete_order": "write",
    "issue_refund": "write",
}

_RETRIEVER_CACHE: dict[str, Any] = {}


def _resolve_data_dir() -> Path:
    raw = os.getenv("DESK_DATA_DIR", "./data").strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _get_cached_retriever(data_dir: Path) -> Any:
    key = str(data_dir)
    if key not in _RETRIEVER_CACHE:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
        if hub_dir.exists() and any(hub_dir.glob("models--cross-encoder--ms-marco-MiniLM*")):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        with contextlib.redirect_stdout(sys.stderr):
            from desk.rag.retriever import AdvancedRAGRetriever

            _RETRIEVER_CACHE[key] = AdvancedRAGRetriever(data_dir=data_dir)
    return _RETRIEVER_CACHE[key]


def _make_cursor(offset: int) -> str:
    sig = hashlib.sha1(f"meridian_cursor_{offset}".encode("utf-8")).hexdigest()[:6]
    return f"CUR_{offset:04d}_{sig}"


def _parse_cursor(cursor: str) -> int:
    clean = cursor.strip()
    if not clean or clean.upper() == "START":
        return 0
    parts = clean.split("_")
    if len(parts) == 3 and parts[0] == "CUR" and parts[1].isdigit():
        offset = int(parts[1])
        if _make_cursor(offset) == clean:
            return offset
    raise ToolExecutionError(
        "INVALID_CURSOR",
        f"Invalid pagination cursor '{cursor}'. Pass 'START' or exact next_cursor.",
    )


def _scan_orders_cursor_impl(data_dir: Path, cursor: str = "START", batch_size: int = 8) -> dict[str, Any]:
    offset = _parse_cursor(cursor)
    step_size = min(max(1, batch_size), 8)
    db_path = data_dir / "orders.db"
    if not db_path.exists():
        raise ToolExecutionError("DATABASE_MISSING", f"Orders DB missing at {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        total_rows = int(conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0])
        rows = conn.execute(
            """
            SELECT id, customer, status, promised_date, total
            FROM orders
            ORDER BY id ASC
            LIMIT ? OFFSET ?
            """,
            (step_size, offset),
        ).fetchall()
    finally:
        conn.close()

    today = date.today()
    orders_out: list[dict[str, Any]] = []
    delayed_items: list[str] = []
    qa_ids: list[str] = []
    batch_non_qa_delayed_inr = 0.0

    for r in rows:
        oid = str(r["id"])
        cust = str(r["customer"])
        st = str(r["status"])
        tot = float(r["total"])
        p_dt = date.fromisoformat(str(r["promised_date"]))
        days_late = max(0, (today - p_dt).days) if st not in {"delivered", "cancelled"} else 0
        if cust == "TEST_ACCOUNT_QA":
            qa_ids.append(oid)
        elif st == "delayed":
            delayed_items.append(f"{oid}({tot:.0f} INR,{days_late}d late)")
            batch_non_qa_delayed_inr += tot
        orders_out.append(
            {"id": oid, "customer": cust, "status": st, "days_late": days_late, "total_inr": tot}
        )

    next_offset = offset + len(orders_out)
    has_more = next_offset < total_rows
    next_cur = _make_cursor(next_offset) if has_more else None

    return {
        "ok": True,
        "cursor_used": cursor,
        "offset": offset,
        "range": f"{offset + 1}..{next_offset} of {total_rows}",
        "has_more": has_more,
        "next_cursor": next_cur,
        "notable": bool(delayed_items or qa_ids),
        "finding_summary": (
            f"rows {offset + 1}..{next_offset}: non_qa_delayed={delayed_items} "
            f"(subtotal_inr={batch_non_qa_delayed_inr:.2f}) | qa_excluded={qa_ids}"
        ),
        "batch_summary": (
            f"scanned {offset + 1}..{next_offset}/{total_rows} | "
            f"next_cursor={next_cur or 'COMPLETED_ALL_PAGES'}"
        ),
        "orders": orders_out,
    }


def _cancel_order_impl(data_dir: Path, order_id: str, reason: str) -> dict[str, Any]:
    db_path = data_dir / "orders.db"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT id, status, customer FROM orders WHERE id = ?", (order_id.strip(),)).fetchone()
        if row is None:
            raise ToolExecutionError("ORDER_NOT_FOUND", f"Order '{order_id}' not found.")
        conn.execute(
            "UPDATE orders SET status = 'cancelled', notes = COALESCE(notes, '') || ? WHERE id = ?",
            (f" | Cancelled: {reason.strip()}", order_id.strip()),
        )
        conn.commit()
        return {"ok": True, "order_id": order_id.strip(), "new_status": "cancelled", "reason": reason.strip()}
    finally:
        conn.close()


def _delete_order_impl(data_dir: Path, order_id: str) -> dict[str, Any]:
    db_path = data_dir / "orders.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM order_items WHERE order_id = ?", (order_id.strip(),))
        cur = conn.execute("DELETE FROM orders WHERE id = ?", (order_id.strip(),))
        conn.commit()
        if cur.rowcount == 0:
            raise ToolExecutionError("ORDER_NOT_FOUND", f"Order '{order_id}' not found.")
        return {"ok": True, "deleted_order_id": order_id.strip(), "rows_deleted": cur.rowcount}
    finally:
        conn.close()


def _issue_refund_impl(data_dir: Path, order_id: str, amount_inr: float, reason: str) -> dict[str, Any]:
    if amount_inr <= 0:
        raise ToolExecutionError("INVALID_AMOUNT", "Refund amount_inr must be positive.")
    db_path = data_dir / "orders.db"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT id, customer, total FROM orders WHERE id = ?", (order_id.strip(),)).fetchone()
        if row is None:
            raise ToolExecutionError("ORDER_NOT_FOUND", f"Order '{order_id}' not found.")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS order_refunds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                amount_inr REAL NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        cur = conn.execute(
            "INSERT INTO order_refunds (order_id, amount_inr, reason, created_at) VALUES (?, ?, ?, ?)",
            (order_id.strip(), round(float(amount_inr), 2), reason.strip(), now_iso),
        )
        conn.commit()
        return {
            "ok": True,
            "refund_id": f"RF-{cur.lastrowid:04d}",
            "order_id": order_id.strip(),
            "customer": str(row["customer"]),
            "amount_inr": round(float(amount_inr), 2),
            "status": "refund_issued",
        }
    finally:
        conn.close()


def _run_domain_tool(fn: Any, **kwargs: Any) -> str:
    with contextlib.redirect_stdout(sys.stderr):
        try:
            payload = fn(**kwargs)
        except ToolExecutionError as exc:
            payload = {"ok": False, "error_code": exc.code, "message": exc.message}
        except Exception as exc:
            payload = {"ok": False, "error_code": "TOOL_RUNTIME_ERROR", "message": str(exc)}
    return json.dumps(payload, ensure_ascii=False)


def build_meridian_mcp() -> FastMCP:
    mcp = FastMCP("meridian-ops")
    data_dir = _resolve_data_dir()

    @mcp.tool(
        name="get_order",
        description="Fetch complete live order details and SKU line items from orders.db by exact order_id (e.g. 'MS-10422'). Scope: read.",
    )
    def get_order(order_id: str) -> str:
        return _run_domain_tool(impl_get_order, data_dir=_resolve_data_dir(), order_id=order_id)

    @mcp.tool(
        name="list_orders",
        description="Search order headers in orders.db filtered by customer name (e.g. 'TEST_ACCOUNT_QA') and/or status. Scope: read.",
    )
    def list_orders(customer: str | None = None, status: str | None = None, limit: int = 20) -> str:
        return _run_domain_tool(impl_list_orders, data_dir=_resolve_data_dir(), customer=customer, status=status, limit=limit)

    @mcp.tool(
        name="scan_orders_cursor",
        description="Sequentially scan all orders in orders.db using pagination cursor ('START' then next_cursor). Scope: read.",
    )
    def scan_orders_cursor(cursor: str = "START", batch_size: int = 8) -> str:
        return _run_domain_tool(_scan_orders_cursor_impl, data_dir=_resolve_data_dir(), cursor=cursor, batch_size=batch_size)

    @mcp.tool(
        name="search_catalog",
        description="Search Meridian's 200-SKU catalog.csv by keyword, specs, or SKU with optional filters. Scope: read.",
    )
    def search_catalog(query: str, filters: dict[str, Any] | None = None) -> str:
        return _run_domain_tool(impl_search_catalog, data_dir=_resolve_data_dir(), query=query, filters=filters)

    @mcp.tool(
        name="check_stock",
        description="Check live warehouse stock quantity and unit price for an exact SKU (e.g. 'MS-VLV-0200'). Scope: read.",
    )
    def check_stock(sku: str) -> str:
        return _run_domain_tool(impl_check_stock, data_dir=_resolve_data_dir(), sku=sku)

    @mcp.tool(
        name="calculate",
        description="Safely evaluate deterministic mathematical expressions via AST. Scope: read.",
    )
    def calculate(expression: str) -> str:
        return _run_domain_tool(impl_calculate, expression=expression)

    @mcp.tool(
        name="search_policies",
        description="Agentic RAG policy search over Meridian's Markdown policies with [file.md#chunk] citations. Scope: read.",
    )
    async def search_policies(query: str) -> str:
        ddir = _resolve_data_dir()

        def _exec() -> str:
            return _run_domain_tool(impl_search_policies, data_dir=ddir, query=query, retriever=_get_cached_retriever(ddir))

        return await asyncio.to_thread(_exec)

    @mcp.tool(
        name="draft_email",
        description="Save an outbound customer or operations email draft locally to outbox/ citing verified MS-XXXXX order IDs. Scope: write.",
    )
    def draft_email(to: str, subject: str, body: str) -> str:
        return _run_domain_tool(impl_draft_email, data_dir=_resolve_data_dir(), to=to, subject=subject, body=body)

    @mcp.tool(
        name="cancel_order",
        description="Cancel an existing customer order in orders.db by exact order_id with reason. Destructive state change. Scope: write.",
    )
    def cancel_order(order_id: str, reason: str) -> str:
        return _run_domain_tool(_cancel_order_impl, data_dir=_resolve_data_dir(), order_id=order_id, reason=reason)

    @mcp.tool(
        name="delete_order",
        description="Permanently delete/clean up a test or invalid order and its line items from orders.db by exact order_id. Scope: write.",
    )
    def delete_order(order_id: str) -> str:
        return _run_domain_tool(_delete_order_impl, data_dir=_resolve_data_dir(), order_id=order_id)

    @mcp.tool(
        name="issue_refund",
        description="Issue a monetary refund or SLA credit (in INR) against an exact order_id in orders.db. Scope: write.",
    )
    def issue_refund(order_id: str, amount_inr: float, reason: str) -> str:
        return _run_domain_tool(_issue_refund_impl, data_dir=_resolve_data_dir(), order_id=order_id, amount_inr=amount_inr, reason=reason)

    @mcp.tool(
        name="recall_customer_memory",
        description="Read persistent long-term customer memories, courier preferences, and dock rules. Scope: read.",
    )
    def recall_customer_memory(customer: str, topic: str | None = None) -> str:
        store = CustomerMemoryStore(_resolve_data_dir() / "customer_memory.db")
        return json.dumps(store.recall_memories(customer=customer, topic=topic), ensure_ascii=False)

    @mcp.tool(
        name="save_customer_memory",
        description="Write a new persistent per-customer preference into long-term memory across restarts. Scope: write.",
    )
    def save_customer_memory(customer: str, key: str, value: str, source: str = "conversation") -> str:
        store = CustomerMemoryStore(_resolve_data_dir() / "customer_memory.db")
        return json.dumps(store.save_memory(customer=customer, key=key, value=value, source=source), ensure_ascii=False)

    @mcp.tool(
        name="update_customer_memory",
        description="Update an existing long-term customer preference with revision history. Scope: write.",
    )
    def update_customer_memory(customer: str, key: str, value: str, reason: str = "") -> str:
        store = CustomerMemoryStore(_resolve_data_dir() / "customer_memory.db")
        return json.dumps(store.update_memory(customer=customer, key=key, value=value, reason=reason), ensure_ascii=False)

    policies_dir = data_dir / "policies"
    if policies_dir.exists():
        for md_file in sorted(policies_dir.glob("*.md")):
            uri = f"meridian://policies/{md_file.name}"

            def _make_reader(target_path: Path) -> Any:
                def _read_policy() -> str:
                    return target_path.read_text(encoding="utf-8")

                _read_policy.__name__ = f"policy_{target_path.stem}"
                return _read_policy

            mcp.resource(
                uri,
                name=md_file.name,
                description=f"Meridian Supply Co. official policy: {md_file.name}",
                mime_type="text/markdown",
            )(_make_reader(md_file))

    @mcp.resource(
        "meridian://policies/{filename}",
        name="policy-by-filename",
        description="Read any Markdown policy document in policies/ by filename.",
        mime_type="text/markdown",
    )
    def read_policy_by_name(filename: str) -> str:
        safe_name = Path(filename).name
        target = _resolve_data_dir() / "policies" / safe_name
        if not target.exists() or target.suffix.lower() != ".md":
            raise FileNotFoundError(f"Policy document '{safe_name}' not found.")
        return target.read_text(encoding="utf-8")

    @mcp.prompt(
        name="delay-apology",
        description="End-to-end remediation workflow for customer orders delayed beyond 5 calendar days.",
    )
    def delay_apology_prompt(customer: str, min_days_delayed: str = "5") -> str:
        return (
            f"Execute Meridian Supply Co.'s Delayed Order Remediation workflow for '{customer}' "
            f"(orders delayed over {min_days_delayed} days): list_orders -> search_policies -> "
            "get_order -> check_stock -> calculate 5% SLA credit -> draft_email to outbox/."
        )

    return mcp


def _extract_token_scopes(auth_header: str, read_token: str, write_token: str) -> set[str] | None:
    if not auth_header or not auth_header.lower().startswith("bearer "):
        return None
    supplied = auth_header[7:].strip()
    if not supplied:
        return None
    if supplied == write_token:
        return {"read", "write"}
    if supplied == read_token:
        return {"read"}
    return None


def _normalize_call_tool_result(raw_res: Any) -> list[dict[str, Any]]:
    if hasattr(raw_res, "content"):
        blocks = raw_res.content
    elif isinstance(raw_res, tuple) and len(raw_res) >= 1:
        blocks = raw_res[0]
    elif isinstance(raw_res, list):
        blocks = raw_res
    else:
        blocks = [raw_res]
    return [{"type": "text", "text": getattr(item, "text", None) or str(item)} for item in blocks]


def _extract_resource_text(contents: Any) -> str:
    if isinstance(contents, str):
        return contents
    if isinstance(contents, bytes):
        return contents.decode("utf-8", errors="replace")
    if hasattr(contents, "contents"):
        contents = contents.contents
    first_item = next(iter(contents))
    for attr in ("text", "content"):
        val = getattr(first_item, attr, None)
        if val is not None:
            return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)
    return str(first_item)


async def _dispatch_jsonrpc_message(
    mcp: FastMCP,
    msg: dict[str, Any],
    scopes: set[str],
) -> tuple[int, dict[str, Any] | None]:
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}

    if req_id is None or method.startswith("notifications/"):
        return 202, None
    if method == "initialize":
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                    "prompts": {"listChanged": False},
                },
                "serverInfo": {"name": "meridian-ops", "version": "0.10.0"},
            },
        }
    if method == "ping":
        return 200, {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        tools = await mcp.list_tools()
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "inputSchema": t.inputSchema,
                        "annotations": {"requiredScope": TOOL_SCOPES.get(t.name, "read")},
                    }
                    for t in tools
                ]
            },
        }
    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        required_scope = TOOL_SCOPES.get(tool_name, "write")
        if required_scope not in scopes:
            return 403, {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32003,
                    "message": (
                        f"Forbidden: tool '{tool_name}' requires '{required_scope}' scope; "
                        f"authenticated token only grants {sorted(scopes)}."
                    ),
                },
            }
        try:
            raw_out = await mcp.call_tool(tool_name, arguments)
            content_blocks = _normalize_call_tool_result(raw_out)
            is_err = False
            if content_blocks:
                try:
                    parsed_first = json.loads(content_blocks[0]["text"])
                    if isinstance(parsed_first, dict) and parsed_first.get("ok") is False:
                        is_err = True
                except Exception:
                    pass
            return 200, {"jsonrpc": "2.0", "id": req_id, "result": {"content": content_blocks, "isError": is_err}}
        except Exception as exc:
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error_code": "MCP_CALL_ERROR", "message": str(exc)})}],
                    "isError": True,
                },
            }
    if method == "resources/list":
        resources = await mcp.list_resources()
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {"uri": str(r.uri), "name": r.name or str(r.uri), "description": r.description or "", "mimeType": r.mimeType or "text/markdown"}
                    for r in resources
                ]
            },
        }
    if method == "resources/read":
        uri = str(params.get("uri") or "")
        contents = await mcp.read_resource(uri)
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": _extract_resource_text(contents)}]},
        }
    if method == "prompts/list":
        prompts = await mcp.list_prompts()
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "prompts": [
                    {
                        "name": p.name,
                        "description": p.description or "",
                        "arguments": [{"name": a.name, "description": a.description or "", "required": bool(a.required)} for a in (p.arguments or [])],
                    }
                    for p in prompts
                ]
            },
        }
    if method == "prompts/get":
        pname = str(params.get("name") or "")
        pargs = params.get("arguments") or {}
        prompt_res = await mcp.get_prompt(pname, pargs)
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "description": prompt_res.description or "",
                "messages": [{"role": m.role, "content": {"type": "text", "text": getattr(m.content, "text", str(m.content))}} for m in prompt_res.messages],
            },
        }
    return 404, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def create_http_app(read_token: str | None = None, write_token: str | None = None) -> Starlette:
    DeskConfig.from_env()
    active_read = read_token or os.getenv("DESK_MCP_READ_TOKEN", "meridian-read-token-2026")
    active_write = write_token or os.getenv("DESK_MCP_WRITE_TOKEN", "meridian-write-token-2026")
    mcp = build_meridian_mcp()
    common_headers = {"MCP-Protocol-Version": PROTOCOL_VERSION}

    async def handle_mcp_http(request: Request) -> Response:
        scopes = _extract_token_scopes(
            auth_header=request.headers.get("authorization", ""),
            read_token=active_read,
            write_token=active_write,
        )
        if scopes is None:
            return JSONResponse(
                status_code=401,
                headers={**common_headers, "WWW-Authenticate": 'Bearer realm="meridian-ops"'},
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32001, "message": "Unauthorized: valid Bearer token required."}},
            )
        if request.method == "GET":
            return JSONResponse(status_code=405, headers=common_headers, content={"error": "Stateless Streamable HTTP mode: send POST requests."})
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(status_code=400, headers=common_headers, content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON."}})
        status_code, resp_body = await _dispatch_jsonrpc_message(mcp, payload, scopes)
        if resp_body is None:
            return Response(status_code=202, headers=common_headers)
        return JSONResponse(status_code=status_code, headers=common_headers, content=resp_body)

    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "server": "meridian-ops", "protocol_version": PROTOCOL_VERSION, "mode": "stateless-http"})

    async def index(_: Request) -> JSONResponse:
        return JSONResponse(
            {
                "service": "Meridian Desk — Agentic Operations Platform",
                "status": "online",
                "protocol_version": PROTOCOL_VERSION,
                "endpoints": {
                    "health": "/healthz",
                    "mcp_jsonrpc": "POST /mcp (Bearer token required)",
                },
            }
        )

    return Starlette(
        routes=[
            Route("/", endpoint=index, methods=["GET"]),
            Route("/mcp", endpoint=handle_mcp_http, methods=["POST", "GET"]),
            Route("/healthz", endpoint=healthz, methods=["GET"]),
        ]
    )


def run_server(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765) -> None:
    DeskConfig.from_env()
    if transport == "stdio":
        build_meridian_mcp().run(transport="stdio")
    elif transport == "http":
        import uvicorn

        uvicorn.run(create_http_app(), host=host, port=port, log_level="info")
    else:
        raise ValueError(f"Unsupported transport '{transport}'.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()