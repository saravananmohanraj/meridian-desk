from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Keep stdio JSON-RPC stdout completely clean of progress bars and telemetry
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")

from mcp.server.fastmcp import FastMCP  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import JSONResponse, Response  # noqa: E402
from starlette.routing import Route  # noqa: E402

from desk.config import DeskConfig  # noqa: E402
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
    "search_catalog": "read",
    "check_stock": "read",
    "calculate": "read",
    "search_policies": "read",
    "draft_email": "write",
}

_RETRIEVER_CACHE: dict[str, Any] = {}


def _resolve_data_dir() -> Path:
    raw = os.getenv("DESK_DATA_DIR", "./data").strip()
    path = Path(raw)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def _get_cached_retriever(data_dir: Path) -> Any:
    """Lazy-import heavy RAG models only when search_policies is called."""
    key = str(data_dir)
    if key not in _RETRIEVER_CACHE:
        from desk.rag.retriever import AdvancedRAGRetriever

        _RETRIEVER_CACHE[key] = AdvancedRAGRetriever(data_dir=data_dir)
    return _RETRIEVER_CACHE[key]


def _run_domain_tool(fn: Any, **kwargs: Any) -> str:
    try:
        payload = fn(**kwargs)
    except ToolExecutionError as exc:
        payload = {"ok": False, "error_code": exc.code, "message": exc.message}
    except Exception as exc:
        payload = {"ok": False, "error_code": "TOOL_RUNTIME_ERROR", "message": str(exc)}
    return json.dumps(payload, ensure_ascii=False)


def build_meridian_mcp() -> FastMCP:
    """Construct the meridian-ops FastMCP server."""
    mcp = FastMCP("meridian-ops")
    data_dir = _resolve_data_dir()

    @mcp.tool(
        name="get_order",
        description=(
            "Fetch complete live order details and SKU line items from orders.db for an exact "
            "order ID such as 'MS-10422'. Required scope: read."
        ),
    )
    def get_order(order_id: str) -> str:
        return _run_domain_tool(impl_get_order, data_dir=_resolve_data_dir(), order_id=order_id)

    @mcp.tool(
        name="list_orders",
        description=(
            "Search order summary headers in orders.db filtered by customer name "
            "(e.g. 'Apex Industries') and/or status ('processing', 'shipped', 'delivered', 'delayed', 'cancelled'). "
            "Call get_order(order_id) afterward for SKU line items. Required scope: read."
        ),
    )
    def list_orders(
        customer: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> str:
        return _run_domain_tool(
            impl_list_orders,
            data_dir=_resolve_data_dir(),
            customer=customer,
            status=status,
            limit=limit,
        )

    @mcp.tool(
        name="search_catalog",
        description=(
            "Search Meridian's 200-SKU industrial catalog (catalog.csv) by keyword, specs, or SKU, "
            "with optional filters: category, min_price, max_price, in_stock_only. Required scope: read."
        ),
    )
    def search_catalog(query: str, filters: dict[str, Any] | None = None) -> str:
        return _run_domain_tool(
            impl_search_catalog,
            data_dir=_resolve_data_dir(),
            query=query,
            filters=filters,
        )

    @mcp.tool(
        name="check_stock",
        description=(
            "Check live warehouse stock quantity, availability boolean, and catalog unit price "
            "for a single exact SKU such as 'MS-VLV-0200'. Required scope: read."
        ),
    )
    def check_stock(sku: str) -> str:
        return _run_domain_tool(impl_check_stock, data_dir=_resolve_data_dir(), sku=sku)

    @mcp.tool(
        name="calculate",
        description=(
            "Safely evaluate deterministic mathematical arithmetic via AST inspection (no currency symbols "
            "or commas, e.g. 'min(32400 * 0.05, 5000)'). Supports round, min, max, abs. Required scope: read."
        ),
    )
    def calculate(expression: str) -> str:
        return _run_domain_tool(impl_calculate, expression=expression)

    @mcp.tool(
        name="search_policies",
        description=(
            "Hybrid + Cross-Encoder Agentic RAG search over Meridian's operating policies with automatic "
            "effective-date superseding resolution and [filename.md#chunk] citations. Required scope: read."
        ),
    )
    def search_policies(query: str) -> str:
        ddir = _resolve_data_dir()
        return _run_domain_tool(
            impl_search_policies,
            data_dir=ddir,
            query=query,
            retriever=_get_cached_retriever(ddir),
        )

    @mcp.tool(
        name="draft_email",
        description=(
            "Save a customer or operations email draft locally to outbox/ without sending externally. "
            "Verify all order, stock, math, and policy facts first. Required scope: write."
        ),
    )
    def draft_email(to: str, subject: str, body: str) -> str:
        return _run_domain_tool(
            impl_draft_email,
            data_dir=_resolve_data_dir(),
            to=to,
            subject=subject,
            body=body,
        )

    # Expose every Markdown policy in data/policies/ as a static discoverable MCP resource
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
        description="Read any Markdown policy document in policies/ by filename (e.g. returns_2026.md).",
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
            f"Execute Meridian Supply Co.'s Delayed Order Remediation workflow for customer '{customer}' "
            f"(orders delayed more than {min_days_delayed} calendar days past promised_date):\n"
            "1. Call `list_orders` for the customer with `status='delayed'` and filter to orders strictly "
            f"exceeding {min_days_delayed} days past `promised_date`.\n"
            "2. Call `search_policies` to retrieve Policy POL-SHP-2026 Section 4.2 (`[shipping_and_delays.md#3]`).\n"
            "3. Call `get_order(order_id)` for each qualifying delayed order to retrieve its exact SKU line items.\n"
            "4. Call `check_stock(sku)` on every SKU across those delayed orders.\n"
            "5. Call `calculate` to compute the 5% SLA delay credit (`min(total_inr * 0.05, 5000)`) per order.\n"
            "6. Call `draft_email` to save a formal apology to `outbox/` citing POL-SHP-2026 Section 4.2, "
            "listing in-stock SKUs for split-dispatch, out-of-stock SKUs awaiting replenishment, and the credit."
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

    serialized: list[dict[str, Any]] = []
    for item in blocks:
        txt = getattr(item, "text", None)
        serialized.append({"type": "text", "text": txt if txt is not None else str(item)})
    return serialized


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
                "serverInfo": {"name": "meridian-ops", "version": "0.8.0"},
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
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content_blocks, "isError": is_err},
            }
        except Exception as exc:
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {"ok": False, "error_code": "MCP_CALL_ERROR", "message": str(exc)}
                            ),
                        }
                    ],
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
                    {
                        "uri": str(r.uri),
                        "name": r.name or str(r.uri),
                        "description": r.description or "",
                        "mimeType": r.mimeType or "text/markdown",
                    }
                    for r in resources
                ]
            },
        }

    if method == "resources/templates/list":
        templates = await mcp.list_resource_templates()
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resourceTemplates": [
                    {
                        "uriTemplate": str(t.uriTemplate),
                        "name": t.name or "",
                        "description": t.description or "",
                        "mimeType": t.mimeType or "text/markdown",
                    }
                    for t in templates
                ]
            },
        }

    if method == "resources/read":
        uri = str(params.get("uri") or "")
        contents = await mcp.read_resource(uri)
        text_val = _extract_resource_text(contents)
        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text_val}]},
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
                        "arguments": [
                            {
                                "name": a.name,
                                "description": a.description or "",
                                "required": bool(a.required),
                            }
                            for a in (p.arguments or [])
                        ],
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
                "messages": [
                    {
                        "role": m.role,
                        "content": {
                            "type": "text",
                            "text": getattr(m.content, "text", str(m.content)),
                        },
                    }
                    for m in prompt_res.messages
                ],
            },
        }

    return 404, {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def create_http_app(
    read_token: str | None = None,
    write_token: str | None = None,
) -> Starlette:
    """Create the stateless Streamable HTTP ASGI app (spec 2026-07-28) with read/write Bearer auth."""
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
                content={
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32001, "message": "Unauthorized: valid Bearer token required."},
                },
            )

        if request.method == "GET":
            return JSONResponse(
                status_code=405,
                headers=common_headers,
                content={"error": "Stateless Streamable HTTP mode: send self-contained POST requests."},
            )

        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                headers=common_headers,
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON."}},
            )

        if isinstance(payload, list):
            responses: list[dict[str, Any]] = []
            highest_status = 200
            for item in payload:
                st, body = await _dispatch_jsonrpc_message(mcp, item, scopes)
                if st >= 400:
                    highest_status = st
                if body is not None:
                    responses.append(body)
            if not responses:
                return Response(status_code=202, headers=common_headers)
            return JSONResponse(status_code=highest_status, headers=common_headers, content=responses)

        status_code, resp_body = await _dispatch_jsonrpc_message(mcp, payload, scopes)
        if resp_body is None:
            return Response(status_code=202, headers=common_headers)

        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept and "application/json" not in accept:
            sse_data = f"event: message\ndata: {json.dumps(resp_body, ensure_ascii=False)}\n\n"
            return Response(
                content=sse_data,
                status_code=status_code,
                media_type="text/event-stream",
                headers=common_headers,
            )
        return JSONResponse(status_code=status_code, headers=common_headers, content=resp_body)

    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse(
            {"ok": True, "server": "meridian-ops", "protocol_version": PROTOCOL_VERSION, "mode": "stateless-http"}
        )

    return Starlette(
        routes=[
            Route("/mcp", endpoint=handle_mcp_http, methods=["POST", "GET"]),
            Route("/healthz", endpoint=healthz, methods=["GET"]),
        ]
    )


def run_server(transport: str = "stdio", host: str = "127.0.0.1", port: int = 8765) -> None:
    DeskConfig.from_env()
    if transport == "stdio":
        mcp = build_meridian_mcp()
        mcp.run(transport="stdio")
    elif transport == "http":
        import uvicorn

        print(
            f"Starting meridian-ops Stateless Streamable HTTP MCP server ({PROTOCOL_VERSION}) "
            f"on http://{host}:{port}/mcp",
            file=sys.stderr,
        )
        app = create_http_app()
        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        raise ValueError(f"Unsupported transport '{transport}'. Expected 'stdio' or 'http'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Meridian Supply Co. MCP Server (meridian-ops)")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    run_server(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()