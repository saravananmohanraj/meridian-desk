from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROTOCOL_VERSION = "2026-07-28"
ENV_VAR_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


@dataclass
class MCPCallRecord:
    call_id: str
    name: str
    arguments: Any
    ok: bool
    error_code: str | None
    latency_ms: float
    result_json: str

    @property
    def result_bytes(self) -> int:
        return len(self.result_json.encode("utf-8"))


@dataclass
class MCPServerConfig:
    name: str
    transport: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class MCPInspectionReport:
    server_name: str
    transport: str
    ok: bool
    tools: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    error: str = ""


def _expand_env_placeholders(raw: str) -> str:
    return ENV_VAR_PATTERN.sub(
        lambda m: os.getenv(m.group(1), m.group(2) or ""),
        raw,
    )


def _resolve_executable(command: str) -> str:
    clean = command.strip()
    if clean in {"python", "python3"}:
        return sys.executable
    found = shutil.which(clean)
    if found:
        return found
    if os.name == "nt" and not clean.lower().endswith((".exe", ".cmd", ".bat")):
        for ext in (".cmd", ".exe", ".bat"):
            cand = shutil.which(clean + ext)
            if cand:
                return cand
    return clean


def _clean_json_schema_for_llm(raw_schema: dict[str, Any] | None) -> dict[str, Any]:
    if not raw_schema or not isinstance(raw_schema, dict):
        return {"type": "object", "properties": {}, "additionalProperties": False}

    def _strip(node: Any) -> Any:
        if isinstance(node, dict):
            cleaned = {k: _strip(v) for k, v in node.items() if k not in {"title", "$schema"}}
            if cleaned.get("type") == "object" and "properties" not in cleaned:
                cleaned["properties"] = {}
            return cleaned
        if isinstance(node, list):
            return [_strip(x) for x in node]
        return node

    out = _strip(raw_schema)
    out.setdefault("type", "object")
    out.setdefault("properties", {})
    return out


class MCPToolRouter:
    """Config-driven MCP client with persistent single-task stdio session pooling and zero hardcoded tools."""

    def __init__(
        self,
        config_path: Path,
        data_dir: Path,
        project_root: Path | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.config_path = config_path
        self.data_dir = data_dir
        self.project_root = project_root or config_path.resolve().parent
        self.log_path = log_path or (data_dir / "output" / "mcp_tool_calls.jsonl")
        self.servers: dict[str, MCPServerConfig] = self._load_config(config_path)
        self._definitions: list[dict[str, Any]] | None = None
        self._tool_route_map: dict[str, tuple[str, str]] = {}

        self._req_queue: queue.Queue[tuple[str, Any, concurrent.futures.Future[Any]] | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        atexit.register(self.close)

    def __enter__(self) -> MCPToolRouter:
        self._ensure_worker()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @staticmethod
    def _load_config(path: Path) -> dict[str, MCPServerConfig]:
        if not path.exists():
            raise FileNotFoundError(f"MCP configuration file not found: {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("mcpServers") or raw.get("servers") or {}
        parsed: dict[str, MCPServerConfig] = {}

        for name, spec in entries.items():
            if not isinstance(spec, dict) or spec.get("disabled") is True:
                continue
            transport = str(
                spec.get("transport") or spec.get("type") or ("http" if "url" in spec else "stdio")
            ).lower()
            if transport in {"streamable-http", "streamable_http"}:
                transport = "http"
            parsed[name] = MCPServerConfig(
                name=name,
                transport=transport,
                command=str(spec.get("command") or ""),
                args=[_expand_env_placeholders(str(a)) for a in (spec.get("args") or [])],
                env={str(k): _expand_env_placeholders(str(v)) for k, v in (spec.get("env") or {}).items()},
                url=_expand_env_placeholders(str(spec.get("url") or "")),
                headers={str(k): _expand_env_placeholders(str(v)) for k, v in (spec.get("headers") or {}).items()},
            )
        return parsed

    def _build_stdio_params(self, srv: MCPServerConfig) -> StdioServerParameters:
        merged_env = dict(os.environ)
        merged_env.setdefault("ANONYMIZED_TELEMETRY", "False")
        merged_env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        merged_env.setdefault("TQDM_DISABLE", "1")
        merged_env.update(srv.env)
        if "DESK_DATA_DIR" in merged_env and not Path(merged_env["DESK_DATA_DIR"]).is_absolute():
            merged_env["DESK_DATA_DIR"] = str((self.project_root / merged_env["DESK_DATA_DIR"]).resolve())
        elif "DESK_DATA_DIR" not in merged_env:
            merged_env["DESK_DATA_DIR"] = str(self.data_dir.resolve())

        return StdioServerParameters(
            command=_resolve_executable(srv.command),
            args=srv.args,
            env=merged_env,
            cwd=str(self.project_root),
        )

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            ready = concurrent.futures.Future()  # type: ignore[var-annotated]
            self._worker_thread = threading.Thread(
                target=lambda: asyncio.run(self._worker_loop(ready)),
                daemon=True,
            )
            self._worker_thread.start()
            ready.result(timeout=45.0)

    def close(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._req_queue.put(None)
                self._worker_thread.join(timeout=5.0)
            self._worker_thread = None

    def _submit(self, op: str, payload: Any) -> Any:
        self._ensure_worker()
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._req_queue.put((op, payload, fut))
        return fut.result(timeout=180.0)

    async def _worker_loop(self, ready_fut: concurrent.futures.Future[Any]) -> None:
        """Single async task owning all stdio ClientSessions so cancel scopes enter/exit cleanly."""
        sessions: dict[str, ClientSession] = {}
        init_errors: dict[str, str] = {}

        async with AsyncExitStack() as stack:
            for srv_name, srv in self.servers.items():
                if srv.transport != "stdio":
                    continue
                try:
                    r_stream, w_stream = await stack.enter_async_context(
                        stdio_client(self._build_stdio_params(srv))
                    )
                    sess = await stack.enter_async_context(ClientSession(r_stream, w_stream))
                    await sess.initialize()
                    sessions[srv_name] = sess
                except Exception as exc:
                    init_errors[srv_name] = str(exc)

            if not ready_fut.done():
                ready_fut.set_result(True)

            while True:
                item = await asyncio.to_thread(self._req_queue.get)
                if item is None:
                    break
                op, payload, fut = item
                try:
                    if op == "discover":
                        res = await self._op_discover(sessions, init_errors)
                    elif op == "call_batch":
                        res = await self._op_call_batch(sessions, payload)
                    elif op == "read_resource":
                        srv_n, uri = payload
                        res = await self._op_read_resource(sessions, srv_n, uri)
                    elif op == "get_prompt":
                        srv_n, p_name, p_args = payload
                        res = await self._op_get_prompt(sessions, srv_n, p_name, p_args)
                    else:
                        raise ValueError(f"Unknown worker op: {op}")
                    fut.set_result(res)
                except Exception as exc:
                    fut.set_exception(exc)

    async def _post_http_rpc(
        self, srv: MCPServerConfig, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
            **srv.headers,
        }
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(srv.url, json=payload, headers=headers)
            body = resp.json() if resp.text.strip() else {}
            if resp.status_code >= 400:
                err_msg = (body.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
                raise RuntimeError(f"MCP HTTP {resp.status_code}: {err_msg}")
            if "error" in body:
                raise RuntimeError(str(body["error"].get("message", body["error"])))
            return body.get("result") or {}

    async def _op_discover(
        self,
        sessions: dict[str, ClientSession],
        init_errors: dict[str, str],
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str]], list[MCPInspectionReport]]:
        defs: list[dict[str, Any]] = []
        route_map: dict[str, tuple[str, str]] = {}
        reports: list[MCPInspectionReport] = []

        for srv_name, srv in self.servers.items():
            if srv_name in init_errors:
                reports.append(MCPInspectionReport(server_name=srv_name, transport=srv.transport, ok=False, error=init_errors[srv_name]))
                continue
            try:
                if srv.transport == "stdio":
                    sess = sessions[srv_name]
                    t_res = await sess.list_tools()
                    tools = [{"name": t.name, "description": t.description or "", "inputSchema": t.inputSchema} for t in t_res.tools]
                    resources: list[str] = []
                    prompts: list[str] = []
                    try:
                        resources = [str(r.uri) for r in (await sess.list_resources()).resources]
                    except Exception:
                        pass
                    try:
                        prompts = [p.name for p in (await sess.list_prompts()).prompts]
                    except Exception:
                        pass
                else:
                    t_dict = await self._post_http_rpc(srv, "tools/list", {})
                    tools = list(t_dict.get("tools") or [])
                    resources = []
                    prompts = []

                reg_names: list[str] = []
                for t in tools:
                    raw_name = str(t["name"])
                    exposed_name = (
                        raw_name
                        if raw_name not in route_map
                        else f"{re.sub(r'[^a-zA-Z0-9_]', '_', srv_name)}__{raw_name}"
                    )
                    route_map[exposed_name] = (srv_name, raw_name)
                    reg_names.append(exposed_name)
                    defs.append(
                        {
                            "name": exposed_name,
                            "description": f"[{srv_name}] {t.get('description', '')}".strip(),
                            "parameters": _clean_json_schema_for_llm(t.get("inputSchema")),
                        }
                    )
                reports.append(MCPInspectionReport(server_name=srv_name, transport=srv.transport, ok=True, tools=reg_names, resources=resources, prompts=prompts))
            except Exception as exc:
                reports.append(MCPInspectionReport(server_name=srv_name, transport=srv.transport, ok=False, error=str(exc)))

        return defs, route_map, reports

    async def _op_call_batch(
        self,
        sessions: dict[str, ClientSession],
        tool_calls: list[dict[str, Any]],
    ) -> list[MCPCallRecord]:
        results: list[MCPCallRecord] = []
        for idx, tc in enumerate(tool_calls):
            exposed_name = str(tc.get("name") or "")
            call_id = str(tc.get("id") or f"mcp_{idx + 1}")
            args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}

            if exposed_name not in self._tool_route_map:
                results.append(
                    MCPCallRecord(
                        call_id=call_id,
                        name=exposed_name,
                        arguments=args,
                        ok=False,
                        error_code="UNKNOWN_MCP_TOOL",
                        latency_ms=0.0,
                        result_json=json.dumps({"ok": False, "error_code": "UNKNOWN_MCP_TOOL", "message": f"Tool '{exposed_name}' not found."}),
                    )
                )
                continue

            srv_name, remote_name = self._tool_route_map[exposed_name]
            srv = self.servers[srv_name]
            t0 = time.perf_counter()
            try:
                if srv.transport == "stdio":
                    res = await asyncio.wait_for(
                        sessions[srv_name].call_tool(remote_name, args),
                        timeout=120.0,
                    )
                    texts = [str(getattr(c, "text", c)) for c in (res.content or [])]
                    joined = "\n".join(texts).strip() or "{}"
                    ok = not bool(getattr(res, "isError", False))
                else:
                    res_d = await self._post_http_rpc(srv, "tools/call", {"name": remote_name, "arguments": args})
                    joined = "\n".join(str(b.get("text", "")) for b in (res_d.get("content") or [])).strip() or "{}"
                    ok = not bool(res_d.get("isError", False))

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_code: str | None = "MCP_TOOL_ERROR" if not ok else None
                try:
                    parsed = json.loads(joined)
                    if isinstance(parsed, dict) and parsed.get("ok") is False:
                        ok = False
                        err_code = str(parsed.get("error_code") or "TOOL_ERROR")
                except Exception:
                    pass
                results.append(MCPCallRecord(call_id=call_id, name=exposed_name, arguments=args, ok=ok, error_code=err_code, latency_ms=latency_ms, result_json=joined))
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_code = "FORBIDDEN_SCOPE" if "403" in str(exc) else "MCP_CALL_FAILED"
                results.append(
                    MCPCallRecord(
                        call_id=call_id,
                        name=exposed_name,
                        arguments=args,
                        ok=False,
                        error_code=err_code,
                        latency_ms=latency_ms,
                        result_json=json.dumps({"ok": False, "error_code": err_code, "message": str(exc)}),
                    )
                )
        return results

    async def _op_read_resource(self, sessions: dict[str, ClientSession], server_name: str, uri: str) -> str:
        srv = self.servers[server_name]
        if srv.transport == "stdio":
            res = await sessions[server_name].read_resource(uri)
            first = res.contents[0]
            return str(getattr(first, "text", first))
        res_d = await self._post_http_rpc(srv, "resources/read", {"uri": uri})
        return str((res_d.get("contents") or [{}])[0].get("text", ""))

    async def _op_get_prompt(
        self, sessions: dict[str, ClientSession], server_name: str, prompt_name: str, arguments: dict[str, str]
    ) -> str:
        srv = self.servers[server_name]
        if srv.transport == "stdio":
            res = await sessions[server_name].get_prompt(prompt_name, arguments)
            return "\n".join(str(getattr(m.content, "text", m.content)) for m in res.messages)
        res_d = await self._post_http_rpc(srv, "prompts/get", {"name": prompt_name, "arguments": arguments})
        return "\n".join(str((m.get("content") or {}).get("text", "")) for m in (res_d.get("messages") or []))

    @property
    def definitions(self) -> list[dict[str, Any]]:
        if self._definitions is None:
            self.discover_all()
        assert self._definitions is not None
        return self._definitions

    def discover_all(self) -> list[MCPInspectionReport]:
        defs, route_map, reports = self._submit("discover", None)
        self._definitions = defs
        self._tool_route_map = route_map
        return reports

    def read_resource(self, server_name: str, uri: str) -> str:
        return str(self._submit("read_resource", (server_name, uri)))

    def get_prompt(self, server_name: str, prompt_name: str, arguments: dict[str, str]) -> str:
        return str(self._submit("get_prompt", (server_name, prompt_name, arguments)))

    def execute_batch(self, tool_calls: list[dict[str, Any]]) -> list[MCPCallRecord]:
        if self._definitions is None:
            self.discover_all()
        records: list[MCPCallRecord] = self._submit("call_batch", tool_calls)
        for rec in records:
            self._append_log(rec)
        return records

    def _append_log(self, record: MCPCallRecord) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        srv_name, _ = self._tool_route_map.get(record.name, ("unknown", record.name))
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "server": srv_name,
            "call_id": record.call_id,
            "tool": record.name,
            "arguments": record.arguments,
            "ok": record.ok,
            "error_code": record.error_code,
            "latency_ms": record.latency_ms,
            "result_bytes": record.result_bytes,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")