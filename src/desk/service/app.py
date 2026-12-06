from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from desk.observability.tracing import instrument_desk_runtime, trace_agent_span
from desk.security.guardrails import PromptInjectionClassifier
from desk.service.ai_gateway import (
    ProductionAIGateway,
    ProviderOutageError,
    TenantBudgetExceededError,
)
from desk.service.releases import VersionedReleaseRegistry
from desk.service.session_sandbox import EphemeralSessionSandboxManager, LoadBalancedMCPPool
from desk.service.state import ProductionStateStore
from desk.service.telemetry_ops import ProductionMetricsAggregator
from desk.service.tenancy import (
    TenantContext,
    TenantIsolationViolation,
    TenantMemoryIsolationStore,
    TenantPermissionGuard,
    TenantVectorIsolationStore,
    tenant_scope,
)
from desk.service.workers import HorizontalJobWorker


class ChatStreamRequest(BaseModel):
    message: str
    task_type: str = "auto"
    use_cache: bool = True


class JobSubmitRequest(BaseModel):
    job_type: str = "quarterly_500_order_audit"
    total_shards: int = Field(default=6, ge=1, le=50)
    parameters: dict[str, Any] = Field(default_factory=dict)


class ApprovalWebhookPayload(BaseModel):
    approval_id: str
    order_id: str
    decision: str  # approve | reject | edit
    reviewer: str
    notes: str = ""


class DocUpsertRequest(BaseModel):
    doc_id: str
    title: str
    content: str
    owner_tenant_id: str | None = None


class MemoryWriteRequest(BaseModel):
    customer_key: str
    note: str
    owner_tenant_id: str | None = None


@dataclass
class ProductionClusterRuntime:
    root_dir: Path
    state: ProductionStateStore
    gateway: ProductionAIGateway
    releases: VersionedReleaseRegistry
    vectors: TenantVectorIsolationStore
    memories: TenantMemoryIsolationStore
    sandboxes: EphemeralSessionSandboxManager
    mcp_pool: LoadBalancedMCPPool
    metrics: ProductionMetricsAggregator
    workers: list[HorizontalJobWorker]
    webhook_secret: str = "meridian_prod_hmac_secret"


def build_production_cluster(
    root_dir: Path | None = None,
    *,
    data_subdir: Path | None = None,
    worker_count: int = 3,
    lease_ttl_sec: float = 2.0,
) -> ProductionClusterRuntime:
    instrument_desk_runtime()
    root = root_dir or Path.cwd()
    storage_dir = data_subdir or (root / "data" / "prod_service")
    storage_dir.mkdir(parents=True, exist_ok=True)

    state = ProductionStateStore(storage_dir / "cluster_state.db")
    gateway = ProductionAIGateway(state)
    releases = VersionedReleaseRegistry(storage_dir / "release_registry.db")
    vectors = TenantVectorIsolationStore()
    memories = TenantMemoryIsolationStore()
    sandboxes = EphemeralSessionSandboxManager(storage_dir / "sandboxes")
    mcp_pool = LoadBalancedMCPPool(replica_count=3)
    metrics = ProductionMetricsAggregator()

    workers = [
        HorizontalJobWorker(
            worker_id=f"worker-{idx:02d}",
            state=state,
            gateway=gateway,
            mcp_pool=mcp_pool,
            sandboxes=sandboxes,
            lease_ttl_sec=lease_ttl_sec,
        )
        for idx in range(1, worker_count + 1)
    ]
    return ProductionClusterRuntime(
        root_dir=root,
        state=state,
        gateway=gateway,
        releases=releases,
        vectors=vectors,
        memories=memories,
        sandboxes=sandboxes,
        mcp_pool=mcp_pool,
        metrics=metrics,
        workers=workers,
        webhook_secret=os.environ.get("DESK_WEBHOOK_SECRET", "meridian_prod_hmac_secret"),
    )


def _extract_tenant_dep(
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    x_user_id: str = Header(default="api_user", alias="X-User-ID"),
    x_user_role: str = Header(default="operator", alias="X-User-Role"),
    x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
) -> TenantContext:
    if not x_tenant_id:
        raise HTTPException(status_code=401, detail="Missing X-Tenant-ID header")
    try:
        return TenantContext(
            tenant_id=x_tenant_id,
            user_id=x_user_id,
            role=x_user_role,
            session_id=x_session_id or f"sess_{uuid.uuid4().hex[:8]}",
        )
    except TenantIsolationViolation as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def create_production_app(cluster: ProductionClusterRuntime | None = None) -> FastAPI:
    rt = cluster or build_production_cluster()
    app = FastAPI(title="Meridian Desk Production Service", version="0.15.0")
    app.state.cluster = rt

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend_mode": rt.state.backend_mode,
            "active_release": rt.releases.get_pointer_state()["active_version"],
            "healthy_workers": sum(1 for w in rt.workers if w.is_alive),
        }

    # --- 1. Stateless SSE Chat Endpoint (with Canary/Shadow, Guardrails, Per-Session Sandbox & AI Gateway) ---
    @app.post("/v1/chat/stream")
    async def chat_stream(
        req: ChatStreamRequest,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> StreamingResponse:
        t0 = time.perf_counter()
        inj = PromptInjectionClassifier.inspect(req.message)
        if not inj.allowed:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            rt.metrics.record_request(trace_key=ctx.session_id, latency_ms=lat, status_code=400)
            raise HTTPException(status_code=400, detail=f"SECURITY_GUARDRAIL_BLOCKED: {inj.code}")

        serving_rel, shadow_rel = rt.releases.resolve_for_session(ctx.session_id)

        try:
            with tenant_scope(ctx), trace_agent_span(
                agent_name="desk-stateless-api", run_id=ctx.session_id, prompt_preview=req.message
            ) as span:
                span.set_attribute("desk.tenant_id", ctx.tenant_id)
                span.set_attribute("desk.release_version", serving_rel.version)

                sbx = rt.sandboxes.acquire()
                sbx.write_isolated_file("last_turn.txt", f"tenant={ctx.tenant_id} session={ctx.session_id}")
                mcp_ping = rt.mcp_pool.call_tool("session_context_check", {"session_id": ctx.session_id})

                gw_resp = rt.gateway.complete(
                    prompt=req.message,
                    system_prompt=serving_rel.system_prompt,
                    prompt_version=serving_rel.version,
                    task_type=req.task_type,
                    use_cache=req.use_cache,
                )

                # Non-blocking Shadow Release Evaluation (if shadow_version is active)
                if shadow_rel is not None and shadow_rel.version != serving_rel.version:
                    sh_t0 = time.perf_counter()
                    rt.gateway.complete(
                        prompt=req.message,
                        system_prompt=shadow_rel.system_prompt,
                        prompt_version=shadow_rel.version,
                        task_type=req.task_type,
                        use_cache=True,
                    )
                    rt.releases.record_shadow_comparison(
                        session_id=ctx.session_id,
                        prod_ver=serving_rel.version,
                        shadow_ver=shadow_rel.version,
                        shadow_latency_ms=round((time.perf_counter() - sh_t0) * 1000.0, 2),
                    )
        except TenantBudgetExceededError as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            rt.metrics.record_request(trace_key=ctx.session_id, latency_ms=lat, status_code=429)
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ProviderOutageError as exc:
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            rt.metrics.record_request(trace_key=ctx.session_id, latency_ms=lat, status_code=503)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        total_lat = round((time.perf_counter() - t0) * 1000.0, 2)
        sample_dec = rt.metrics.record_request(
            trace_key=ctx.session_id,
            latency_ms=total_lat,
            status_code=200,
            failover_used=gw_resp.failover_used,
        )

        async def _sse_generator() -> AsyncIterator[str]:
            meta = {
                "tenant_id": ctx.tenant_id,
                "session_id": ctx.session_id,
                "model": gw_resp.model,
                "tier": gw_resp.model_tier,
                "provider": gw_resp.provider,
                "failover_used": gw_resp.failover_used,
                "cached": gw_resp.cached,
                "prompt_version": gw_resp.prompt_version,
                "mcp_node": mcp_ping["mcp_node"],
                "trace_sampled": sample_dec.sampled,
            }
            yield f"event: meta\ndata: {json.dumps(meta)}\n\n"
            yield f"event: token\ndata: {json.dumps({'text': gw_resp.content})}\n\n"
            yield "event: done\ndata: [DONE]\n\n"

        return StreamingResponse(_sse_generator(), media_type="text/event-stream")

    # --- 2. Detached Async Background Job Endpoints (submit / {job_id} / events / result) ---
    @app.post("/v1/jobs/submit", status_code=202)
    async def submit_background_job(
        req: JobSubmitRequest,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with tenant_scope(ctx):
            rec = rt.state.submit_job(
                job_type=req.job_type,
                payload=req.parameters,
                total_shards=req.total_shards,
            )
        rt.metrics.record_request(
            trace_key=rec.job_id, latency_ms=round((time.perf_counter() - t0) * 1000.0, 2), status_code=202
        )
        return {
            "job_id": rec.job_id,
            "tenant_id": rec.tenant_id,
            "status": rec.status,
            "total_shards": rec.total_shards,
            "poll_url": f"/v1/jobs/{rec.job_id}",
            "events_url": f"/v1/jobs/{rec.job_id}/events",
            "result_url": f"/v1/jobs/{rec.job_id}/result",
        }

    @app.get("/v1/jobs/{job_id}")
    async def get_job_status(
        job_id: str,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        try:
            with tenant_scope(ctx):
                rec = rt.state.get_job_for_tenant(job_id)
                return {
                    "job_id": rec.job_id,
                    "tenant_id": rec.tenant_id,
                    "status": rec.status,
                    "checkpoint_shard": rec.checkpoint_shard,
                    "total_shards": rec.total_shards,
                    "worker_id": rec.worker_id,
                    "attempt_count": rec.attempt_count,
                }
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=job_id, latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/v1/jobs/{job_id}/events")
    async def stream_job_events(
        job_id: str,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> StreamingResponse:
        try:
            with tenant_scope(ctx):
                events = rt.state.get_job_events_for_tenant(job_id)
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=job_id, latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _events_sse() -> AsyncIterator[str]:
            for ev in events:
                yield f"event: {ev['event']}\ndata: {json.dumps(ev)}\n\n"
                await asyncio.sleep(0)
            yield "event: end\ndata: [END_OF_EVENTS]\n\n"

        return StreamingResponse(_events_sse(), media_type="text/event-stream")

    @app.get("/v1/jobs/{job_id}/result")
    async def get_job_result(
        job_id: str,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> JSONResponse:
        try:
            with tenant_scope(ctx):
                rec = rt.state.get_job_for_tenant(job_id)
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=job_id, latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if rec.status != "completed":
            return JSONResponse(
                status_code=202,
                content={
                    "job_id": rec.job_id,
                    "status": rec.status,
                    "progress": f"{rec.checkpoint_shard}/{rec.total_shards}",
                },
            )
        return JSONResponse(status_code=200, content={"job_id": rec.job_id, "status": "completed", "result": rec.final_result})

    # --- 3. HMAC-Verified HITL Approval Webhook ---
    @app.post("/v1/webhooks/approvals")
    async def approval_webhook(
        payload: ApprovalWebhookPayload,
        ctx: TenantContext = Depends(_extract_tenant_dep),
        x_desk_signature: str = Header(default="", alias="X-Desk-Signature"),
    ) -> dict[str, Any]:
        expected_sig = hmac.new(
            rt.webhook_secret.encode("utf-8"),
            f"{ctx.tenant_id}:{payload.approval_id}:{payload.order_id}:{payload.decision}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(x_desk_signature, expected_sig):
            rt.metrics.record_request(trace_key=payload.approval_id, latency_ms=1.0, status_code=401)
            raise HTTPException(status_code=401, detail="INVALID_WEBHOOK_SIGNATURE")

        with tenant_scope(ctx):
            TenantPermissionGuard.assert_tool_allowed("issue_refund")
            return rt.state.record_approval_webhook(
                approval_id=payload.approval_id,
                tenant_id=ctx.tenant_id,
                order_id=payload.order_id,
                decision=payload.decision,
                reviewer=payload.reviewer,
                notes=payload.notes,
            )

    # --- 4. Tenant-Isolated Docs, Memories & Tool RBAC Endpoints ---
    @app.post("/v1/docs")
    async def upsert_tenant_doc(
        req: DocUpsertRequest,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        try:
            with tenant_scope(ctx):
                rt.vectors.upsert_document(
                    doc_id=req.doc_id,
                    title=req.title,
                    content=req.content,
                    owner_tenant_id=req.owner_tenant_id or ctx.tenant_id,
                )
            return {"stored": True, "tenant_id": ctx.tenant_id, "doc_id": req.doc_id}
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=req.doc_id, latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/v1/docs/search")
    async def search_tenant_docs(
        q: str = Query(...),
        target_tenant_id: str | None = Query(default=None),
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        try:
            with tenant_scope(ctx):
                hits = rt.vectors.search(q, requested_tenant_id=target_tenant_id)
            return {"tenant_id": ctx.tenant_id, "hits": hits}
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=f"doc_search_{ctx.tenant_id}", latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/v1/memories")
    async def write_tenant_memory(
        req: MemoryWriteRequest,
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        try:
            with tenant_scope(ctx):
                rt.memories.save_memory(req.customer_key, req.note, owner_tenant_id=req.owner_tenant_id)
            return {"saved": True, "tenant_id": ctx.tenant_id}
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=f"mem_w_{ctx.tenant_id}", latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/v1/memories/{customer_key}")
    async def read_tenant_memory(
        customer_key: str,
        target_tenant_id: str | None = Query(default=None),
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        try:
            with tenant_scope(ctx):
                notes = rt.memories.read_memories(customer_key, requested_tenant_id=target_tenant_id)
            return {"tenant_id": ctx.tenant_id, "customer_key": customer_key, "memories": notes}
        except TenantIsolationViolation as exc:
            rt.metrics.record_request(trace_key=f"mem_r_{ctx.tenant_id}", latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    # --- 5. Per-Tenant Spend Reports, Ops Dashboard & 1-Step Rollback ---
    @app.get("/v1/tenants/{tenant_id}/spend")
    async def tenant_spend_endpoint(
        tenant_id: str,
        days: int = Query(default=7, ge=1, le=90),
        ctx: TenantContext = Depends(_extract_tenant_dep),
    ) -> dict[str, Any]:
        if ctx.tenant_id != tenant_id and ctx.role != "admin":
            rt.metrics.record_request(trace_key=f"spend_{ctx.tenant_id}", latency_ms=1.0, status_code=403)
            raise HTTPException(status_code=403, detail="TENANT_BILLING_ISOLATION_DENIED")
        rows = rt.state.report_spend_by_tenant(days=days, only_tenant_id=tenant_id)
        return {"tenant_id": tenant_id, "window_days": days, "summary": rows[0] if rows else {"total_cost_usd": 0.0}}

    @app.get("/v1/metrics/dashboard")
    async def dashboard_endpoint() -> dict[str, Any]:
        return {
            "http_slo": rt.metrics.snapshot(),
            "ai_gateway": rt.gateway.gateway_metrics(),
            "mcp_pool": rt.mcp_pool.stats(),
            "releases": rt.releases.get_pointer_state(),
            "shadow_runs": rt.releases.shadow_runs_count(),
            "spend_by_tenant_7d": rt.state.report_spend_by_tenant(days=7),
        }

    @app.post("/v1/releases/rollback")
    async def rollback_endpoint(ctx: TenantContext = Depends(_extract_tenant_dep)) -> dict[str, Any]:
        if ctx.role != "admin":
            raise HTTPException(status_code=403, detail="ADMIN_ROLE_REQUIRED_FOR_ROLLBACK")
        return rt.releases.rollback_one_step()

    return app