from __future__ import annotations

import contextlib
import contextvars
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator

_TENANT_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]{2,64}$")

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"get_order", "list_orders", "search_policies", "search_catalog"}),
    "operator": frozenset(
        {"get_order", "list_orders", "search_policies", "search_catalog", "issue_refund", "draft_email", "run_sandbox_python"}
    ),
    "admin": frozenset(
        {
            "get_order",
            "list_orders",
            "search_policies",
            "search_catalog",
            "issue_refund",
            "draft_email",
            "delete_order",
            "run_sandbox_python",
        }
    ),
}


class TenantIsolationViolation(PermissionError):
    """Raised whenever a request attempts to access another tenant's docs, memories, jobs, or tools."""


@dataclass(frozen=True)
class TenantContext:
    tenant_id: str
    user_id: str
    role: str = "operator"
    session_id: str = "default_session"
    allowed_tools: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not _TENANT_ID_RE.fullmatch(self.tenant_id):
            raise TenantIsolationViolation(f"Invalid tenant_id={self.tenant_id!r}")
        if not self.allowed_tools:
            perms = ROLE_PERMISSIONS.get(self.role.lower(), ROLE_PERMISSIONS["viewer"])
            object.__setattr__(self, "allowed_tools", perms)


_CURRENT_TENANT_VAR: contextvars.ContextVar[TenantContext | None] = contextvars.ContextVar(
    "desk_current_tenant", default=None
)


def get_current_tenant(required: bool = True) -> TenantContext | None:
    ctx = _CURRENT_TENANT_VAR.get()
    if ctx is None and required:
        raise TenantIsolationViolation("Missing authenticated TenantContext in request scope")
    return ctx


@contextlib.contextmanager
def tenant_scope(ctx: TenantContext) -> Iterator[TenantContext]:
    """Binds TenantContext strictly inside async/thread contextvars (zero process-global env bleed)."""
    token = _CURRENT_TENANT_VAR.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT_TENANT_VAR.reset(token)


class TenantVectorIsolationStore:
    """
    Isolates vector/policy document collections by `tenant_id` (`collection = docs_{tenant_id}`).
    Guarantees Tenant A can never retrieve Tenant B's private SLA riders or policy documents.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._collections: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _collection_name(tenant_id: str) -> str:
        return f"meridian_docs_{tenant_id}"

    def upsert_document(self, *, doc_id: str, title: str, content: str, owner_tenant_id: str) -> None:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        if ctx.tenant_id != owner_tenant_id:
            raise TenantIsolationViolation(
                f"TENANT_VECTOR_WRITE_DENIED: active={ctx.tenant_id} cannot write to {owner_tenant_id}"
            )
        col = self._collection_name(owner_tenant_id)
        with self._lock:
            bucket = self._collections.setdefault(col, [])
            bucket[:] = [d for d in bucket if d["doc_id"] != doc_id]
            bucket.append(
                {
                    "doc_id": doc_id,
                    "tenant_id": owner_tenant_id,
                    "title": title,
                    "content": content,
                }
            )

    def search(self, query: str, *, requested_tenant_id: str | None = None, top_k: int = 5) -> list[dict[str, Any]]:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        target_tenant = requested_tenant_id or ctx.tenant_id
        if target_tenant != ctx.tenant_id:
            raise TenantIsolationViolation(
                f"TENANT_VECTOR_READ_DENIED: active={ctx.tenant_id} attempted to read {target_tenant} docs"
            )
        col = self._collection_name(ctx.tenant_id)
        q_terms = set(query.lower().split())
        with self._lock:
            docs = list(self._collections.get(col, []))

        scored: list[tuple[int, dict[str, Any]]] = []
        for doc in docs:
            # Double-enforcement: collection namespace + mandatory row metadata check
            if doc["tenant_id"] != ctx.tenant_id:
                continue
            haystack = f"{doc['title']} {doc['content']}".lower()
            overlap = sum(1 for t in q_terms if t in haystack)
            if overlap > 0 or not q_terms:
                scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_k]]


class TenantMemoryIsolationStore:
    """Isolates customer conversation & account memories strictly per `tenant_id`."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._memories: dict[tuple[str, str], list[str]] = {}

    def save_memory(self, key: str, note: str, *, owner_tenant_id: str | None = None) -> None:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        eff_tenant = owner_tenant_id or ctx.tenant_id
        if eff_tenant != ctx.tenant_id:
            raise TenantIsolationViolation(
                f"TENANT_MEMORY_WRITE_DENIED: active={ctx.tenant_id} != target={eff_tenant}"
            )
        with self._lock:
            self._memories.setdefault((ctx.tenant_id, key), []).append(note)

    def read_memories(self, key: str, *, requested_tenant_id: str | None = None) -> list[str]:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        target = requested_tenant_id or ctx.tenant_id
        if target != ctx.tenant_id:
            raise TenantIsolationViolation(
                f"TENANT_MEMORY_READ_DENIED: active={ctx.tenant_id} cannot read {target} memories"
            )
        with self._lock:
            return list(self._memories.get((ctx.tenant_id, key), []))


class TenantPermissionGuard:
    """Enforces role-based tool permissions and Row-Level Security (RLS) on tenant resources."""

    @staticmethod
    def assert_tool_allowed(tool_name: str) -> TenantContext:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        if tool_name not in ctx.allowed_tools:
            raise TenantIsolationViolation(
                f"TENANT_TOOL_RBAC_DENIED: role='{ctx.role}' in tenant='{ctx.tenant_id}' cannot call '{tool_name}'"
            )
        return ctx

    @staticmethod
    def assert_resource_tenant(resource_tenant_id: str, resource_type: str = "record") -> None:
        ctx = get_current_tenant(required=True)
        assert ctx is not None
        if resource_tenant_id != ctx.tenant_id:
            raise TenantIsolationViolation(
                f"TENANT_RLS_DENIED: active='{ctx.tenant_id}' cannot access {resource_type} owned by '{resource_tenant_id}'"
            )