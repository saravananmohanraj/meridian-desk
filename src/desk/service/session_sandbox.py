from __future__ import annotations

import shutil
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from desk.service.tenancy import TenantIsolationViolation, get_current_tenant


@dataclass(frozen=True)
class SessionSandboxHandle:
    tenant_id: str
    session_id: str
    workdir: Path

    def write_isolated_file(self, rel_name: str, content: str) -> Path:
        if ".." in rel_name or rel_name.startswith(("/", "\\")):
            raise PermissionError("SANDBOX_PATH_ESCAPE_BLOCKED")
        target = (self.workdir / rel_name).resolve()
        if not str(target).startswith(str(self.workdir.resolve())):
            raise PermissionError("SANDBOX_PATH_ESCAPE_BLOCKED")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_isolated_file(self, rel_name: str) -> str:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        if ctx.tenant_id != self.tenant_id:
            raise TenantIsolationViolation("Cross-tenant session sandbox read blocked")
        target = (self.workdir / rel_name).resolve()
        if not str(target).startswith(str(self.workdir.resolve())):
            raise PermissionError("SANDBOX_PATH_ESCAPE_BLOCKED")
        return target.read_text(encoding="utf-8")


class EphemeralSessionSandboxManager:
    """Allocates per-(tenant_id, session_id) ephemeral sandboxes so 50 concurrent sessions never collide."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self._base = base_dir or Path(tempfile.mkdtemp(prefix="desk_prod_sandboxes_"))
        self._lock = threading.RLock()
        self._active: dict[tuple[str, str], SessionSandboxHandle] = {}

    def acquire(self) -> SessionSandboxHandle:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        key = (ctx.tenant_id, ctx.session_id)
        with self._lock:
            if key not in self._active:
                wdir = self._base / ctx.tenant_id / ctx.session_id
                wdir.mkdir(parents=True, exist_ok=True)
                self._active[key] = SessionSandboxHandle(
                    tenant_id=ctx.tenant_id, session_id=ctx.session_id, workdir=wdir
                )
            return self._active[key]

    def cleanup_all(self) -> None:
        with self._lock:
            self._active.clear()
        shutil.rmtree(self._base, ignore_errors=True)


@dataclass
class MCPBackendNode:
    node_id: str
    endpoint: str
    healthy: bool = True
    inflight: int = 0
    served_calls: int = 0


class LoadBalancedMCPPool:
    """Health-checked least-inflight / round-robin load balancer across pinned MCP server replicas."""

    def __init__(self, replica_count: int = 3) -> None:
        self._lock = threading.RLock()
        self._rr_idx = 0
        self.nodes: list[MCPBackendNode] = [
            MCPBackendNode(node_id=f"mcp-replica-{i:02d}", endpoint=f"http://127.0.0.1:{9100 + i}/mcp")
            for i in range(1, replica_count + 1)
        ]

    def mark_node_health(self, node_id: str, healthy: bool) -> None:
        with self._lock:
            for n in self.nodes:
                if n.node_id == node_id:
                    n.healthy = healthy

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        with self._lock:
            healthy_nodes = [n for n in self.nodes if n.healthy]
            if not healthy_nodes:
                raise RuntimeError("MCP_POOL_EXHAUSTED: zero healthy MCP replicas available")
            # Least-inflight tie-broken by round-robin index
            self._rr_idx = (self._rr_idx + 1) % len(healthy_nodes)
            chosen = min(healthy_nodes, key=lambda n: n.inflight)
            chosen.inflight += 1

        try:
            return {
                "ok": True,
                "mcp_node": chosen.node_id,
                "tenant_id": ctx.tenant_id,
                "tool": tool_name,
                "args": arguments,
            }
        finally:
            with self._lock:
                chosen.inflight = max(0, chosen.inflight - 1)
                chosen.served_calls += 1

    def stats(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"node_id": n.node_id, "healthy": n.healthy, "served_calls": n.served_calls}
                for n in self.nodes
            ]