from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import time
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
    """Protocol-neutral execution record matching AgentLoop's ToolRecord contract."""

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
    transport: str  # "stdio" | "http"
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
    def _repl(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2) or ""
        return os.getenv(var_name, default_val)

    return ENV_VAR_PATTERN.sub(_repl, raw)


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
    """Config-driven MCP client router with zero hardcoded domain tools."""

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
                headers={
                    str(k): _expand_env_placeholders(str(v))
                    for k, v in (spec.get("headers") or {}).items()
                },
            )
        return parsed

    @property
    def definitions(self) -> list[dict[str, Any]]:
        if self._definitions is None:
            self.discover_all()
        assert self._definitions is not None
        return self._definitions

    def discover_all(self) -> list[MCPInspectionReport]:
        return asyncio.run(self._discover_all_async())

    async def _discover_all_async(self) -> list[MCPInspectionReport]:
        defs: list[dict[str, Any]] = []
        route_map: dict[str, tuple[str, str]] = {}
        reports: list[MCPInspectionReport] = []

        for srv_name, srv in self.servers.items():
            try:
                if srv.transport == "stdio":
                    tools, resources, prompts = await self._inspect_stdio_server(srv)
                else:
                    tools, resources, prompts = await self._inspect_http_server(srv)

                registered_names: list[str] = []
                for t in tools:
                    raw_name = str(t["name"])
                    exposed_name = (
                        raw_name
                        if raw_name not in route_map
                        else f"{re.sub(r'[^a-zA-Z0-9_]', '_', srv_name)}__{raw_name}"
                    )
                    route_map[exposed_name] = (srv_name, raw_name)
                    registered_names.append(exposed_name)
                    defs.append(
                        {
                            "name": exposed_name,
                            "description": f"[{srv_name}] {t.get('description', '')}".strip(),
                            "parameters": _clean_json_schema_for_llm(t.get("inputSchema")),
                        }
                    )

                reports.append(
                    MCPInspectionReport(
                        server_name=srv_name,
                        transport=srv.transport,
                        ok=True,
                        tools=registered_names,
                        resources=resources,
                        prompts=prompts,
                    )
                )
            except Exception as exc:
                reports.append(
                    MCPInspectionReport(
                        server_name=srv_name,
                        transport=srv.transport,
                        ok=False,
                        error=str(exc),
                    )
                )

        self._definitions = defs
        self._tool_route_map = route_map
        return reports

    def _build_stdio_params(self, srv: MCPServerConfig) -> StdioServerParameters:
        merged_env = dict(os.environ)
        merged_env.setdefault("ANONYMIZED_TELEMETRY", "False")
        merged_env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        merged_env.setdefault("TQDM_DISABLE", "1")
        merged_env.update(srv.env)
        if "DESK_DATA_DIR" in merged_env and not Path(merged_env["DESK_DATA_DIR"]).is_absolute():
            merged_env["DESK_DATA_DIR"] = str((self.project_root / merged_env["DESK_DATA_DIR"]).resolve())

        return StdioServerParameters(
            command=_resolve_executable(srv.command),
            args=srv.args,
            env=merged_env,
            cwd=str(self.project_root),
        )

    async def _inspect_stdio_server(
        self, srv: MCPServerConfig
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        async with stdio_client(self._build_stdio_params(srv)) as (r_stream, w_stream):
            async with ClientSession(r_stream, w_stream) as session:
                await session.initialize()
                t_res = await session.list_tools()
                tools = [
                    {"name": t.name, "description": t.description or "", "inputSchema": t.inputSchema}
                    for t in t_res.tools
                ]
                resources: list[str] = []
                prompts: list[str] = []
                try:
                    r_res = await session.list_resources()
                    resources = [str(r.uri) for r in r_res.resources]
                except Exception:
                    pass
                try:
                    p_res = await session.list_prompts()
                    prompts = [p.name for p in p_res.prompts]
                except Exception:
                    pass
                return tools, resources, prompts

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

    async def _inspect_http_server(
        self, srv: MCPServerConfig
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        t_res = await self._post_http_rpc(srv, "tools/list", {})
        tools = list(t_res.get("tools") or [])
        resources: list[str] = []
        prompts: list[str] = []
        try:
            r_res = await self._post_http_rpc(srv, "resources/list", {})
            resources = [str(r.get("uri")) for r in (r_res.get("resources") or [])]
        except Exception:
            pass
        try:
            p_res = await self._post_http_rpc(srv, "prompts/list", {})
            prompts = [str(p.get("name")) for p in (p_res.get("prompts") or [])]
        except Exception:
            pass
        return tools, resources, prompts

    def read_resource(self, server_name: str, uri: str) -> str:
        return asyncio.run(self._read_resource_async(server_name, uri))

    async def _read_resource_async(self, server_name: str, uri: str) -> str:
        srv = self.servers[server_name]
        if srv.transport == "stdio":
            async with stdio_client(self._build_stdio_params(srv)) as (r_stream, w_stream):
                async with ClientSession(r_stream, w_stream) as session:
                    await session.initialize()
                    res = await session.read_resource(uri)
                    first = res.contents[0]
                    return str(getattr(first, "text", first))
        res_dict = await self._post_http_rpc(srv, "resources/read", {"uri": uri})
        contents = res_dict.get("contents") or [{}]
        return str(contents[0].get("text", ""))

    def get_prompt(self, server_name: str, prompt_name: str, arguments: dict[str, str]) -> str:
        return asyncio.run(self._get_prompt_async(server_name, prompt_name, arguments))

    async def _get_prompt_async(
        self, server_name: str, prompt_name: str, arguments: dict[str, str]
    ) -> str:
        srv = self.servers[server_name]
        if srv.transport == "stdio":
            async with stdio_client(self._build_stdio_params(srv)) as (r_stream, w_stream):
                async with ClientSession(r_stream, w_stream) as session:
                    await session.initialize()
                    res = await session.get_prompt(prompt_name, arguments)
                    return "\n".join(str(getattr(m.content, "text", m.content)) for m in res.messages)
        res_dict = await self._post_http_rpc(
            srv, "prompts/get", {"name": prompt_name, "arguments": arguments}
        )
        return "\n".join(
            str((m.get("content") or {}).get("text", "")) for m in (res_dict.get("messages") or [])
        )

    def execute_batch(self, tool_calls: list[dict[str, Any]]) -> list[MCPCallRecord]:
        if self._definitions is None:
            self.discover_all()
        records = asyncio.run(self._execute_batch_async(tool_calls))
        for rec in records:
            self._append_log(rec)
        return records

    async def _execute_batch_async(self, tool_calls: list[dict[str, Any]]) -> list[MCPCallRecord]:
        indexed_by_server: dict[str, list[tuple[int, dict[str, Any], str]]] = {}
        ordered_results: dict[int, MCPCallRecord] = {}

        for idx, tc in enumerate(tool_calls):
            exposed_name = str(tc.get("name") or "")
            call_id = str(tc.get("id") or f"mcp_call_{idx + 1}")
            raw_args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}

            if exposed_name not in self._tool_route_map:
                ordered_results[idx] = MCPCallRecord(
                    call_id=call_id,
                    name=exposed_name,
                    arguments=raw_args,
                    ok=False,
                    error_code="UNKNOWN_MCP_TOOL",
                    latency_ms=0.0,
                    result_json=json.dumps(
                        {
                            "ok": False,
                            "error_code": "UNKNOWN_MCP_TOOL",
                            "message": f"Tool '{exposed_name}' not found on any configured MCP server.",
                        }
                    ),
                )
                continue

            srv_name, remote_name = self._tool_route_map[exposed_name]
            indexed_by_server.setdefault(srv_name, []).append((idx, tc, remote_name))

        for srv_name, items in indexed_by_server.items():
            srv = self.servers[srv_name]
            if srv.transport == "stdio":
                try:
                    async with stdio_client(self._build_stdio_params(srv)) as (r_stream, w_stream):
                        async with ClientSession(r_stream, w_stream) as session:
                            await session.initialize()
                            for idx, tc, remote_name in items:
                                ordered_results[idx] = await self._call_one_stdio(
                                    session, tc, remote_name
                                )
                except Exception as exc:
                    for idx, tc, _ in items:
                        ordered_results[idx] = MCPCallRecord(
                            call_id=str(tc.get("id", "")),
                            name=str(tc.get("name", "")),
                            arguments=tc.get("arguments", {}),
                            ok=False,
                            error_code="MCP_TRANSPORT_ERROR",
                            latency_ms=0.0,
                            result_json=json.dumps(
                                {"ok": False, "error_code": "MCP_TRANSPORT_ERROR", "message": str(exc)}
                            ),
                        )
            else:
                for idx, tc, remote_name in items:
                    ordered_results[idx] = await self._call_one_http(srv, tc, remote_name)

        return [ordered_results[i] for i in range(len(tool_calls))]

    @staticmethod
    async def _call_one_stdio(
        session: ClientSession, tc: dict[str, Any], remote_name: str
    ) -> MCPCallRecord:
        t0 = time.perf_counter()
        call_id = str(tc.get("id") or "")
        exposed_name = str(tc.get("name") or remote_name)
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}

        try:
            res = await session.call_tool(remote_name, args)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            texts = [str(getattr(c, "text", c)) for c in (res.content or [])]
            joined = "\n".join(texts).strip() or "{}"
            ok = not bool(getattr(res, "isError", False))
            err_code: str | None = "MCP_TOOL_ERROR" if not ok else None

            try:
                parsed = json.loads(joined)
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    ok = False
                    err_code = str(parsed.get("error_code") or "TOOL_ERROR")
            except Exception:
                pass

            return MCPCallRecord(
                call_id=call_id,
                name=exposed_name,
                arguments=args,
                ok=ok,
                error_code=err_code,
                latency_ms=latency_ms,
                result_json=joined,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return MCPCallRecord(
                call_id=call_id,
                name=exposed_name,
                arguments=args,
                ok=False,
                error_code="MCP_CALL_FAILED",
                latency_ms=latency_ms,
                result_json=json.dumps({"ok": False, "error_code": "MCP_CALL_FAILED", "message": str(exc)}),
            )

    async def _call_one_http(
        self, srv: MCPServerConfig, tc: dict[str, Any], remote_name: str
    ) -> MCPCallRecord:
        t0 = time.perf_counter()
        call_id = str(tc.get("id") or "")
        exposed_name = str(tc.get("name") or remote_name)
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}

        try:
            res_dict = await self._post_http_rpc(
                srv, "tools/call", {"name": remote_name, "arguments": args}
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            blocks = res_dict.get("content") or []
            joined = "\n".join(str(b.get("text", "")) for b in blocks).strip() or "{}"
            ok = not bool(res_dict.get("isError", False))
            err_code: str | None = "MCP_TOOL_ERROR" if not ok else None
            try:
                parsed = json.loads(joined)
                if isinstance(parsed, dict) and parsed.get("ok") is False:
                    ok = False
                    err_code = str(parsed.get("error_code") or "TOOL_ERROR")
            except Exception:
                pass
            return MCPCallRecord(
                call_id=call_id,
                name=exposed_name,
                arguments=args,
                ok=ok,
                error_code=err_code,
                latency_ms=latency_ms,
                result_json=joined,
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_code = (
                "FORBIDDEN_SCOPE"
                if ("403" in str(exc) or "Forbidden" in str(exc))
                else "MCP_HTTP_ERROR"
            )
            return MCPCallRecord(
                call_id=call_id,
                name=exposed_name,
                arguments=args,
                ok=False,
                error_code=err_code,
                latency_ms=latency_ms,
                result_json=json.dumps({"ok": False, "error_code": err_code, "message": str(exc)}),
            )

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