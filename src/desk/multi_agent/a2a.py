from __future__ import annotations

import asyncio
import queue
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from desk.config import DeskConfig
from desk.llm.client import DeskLLMClient
from desk.multiagent.blackboard import WorkerReport
from desk.multiagent.subagents import PricingAuditorAgent, SubagentBudget

A2A_PROTOCOL_VERSION = "0.2.5"


def build_pricing_agent_card(base_url: str = "http://127.0.0.1:8780") -> dict[str, Any]:
    clean_base = base_url.rstrip("/")
    return {
        "name": "Meridian Pricing Auditor",
        "description": (
            "Isolated B2B pricing-audit specialist subagent for Meridian Supply Co. "
            "Cross-checks order batches against catalog.csv unit prices, bulk discount tiers, and invoice totals."
        ),
        "url": f"{clean_base}/a2a",
        "version": "0.12.0",
        "protocolVersion": A2A_PROTOCOL_VERSION,
        "provider": {"organization": "Meridian Supply Co.", "url": clean_base},
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json"],
        "skills": [
            {
                "id": "audit-order-pricing",
                "name": "Audit Order Batch Pricing",
                "description": (
                    "Audits a blackboard order shard or inline order batch against catalog.csv "
                    "and bulk_pricing.md, returning compact structured pricing mismatch findings."
                ),
                "tags": ["pricing", "catalog", "audit", "meridian-ops"],
                "examples": [
                    "Audit shard_00 orders against catalog_ref.json for unit-price and bulk-tier mismatches."
                ],
            }
        ],
    }


def _extract_a2a_data_payload(params: dict[str, Any]) -> dict[str, Any]:
    msg = params.get("message") or {}
    for part in msg.get("parts") or []:
        ptype = str(part.get("type") or part.get("kind") or "").lower()
        if ptype == "data" and isinstance(part.get("data"), dict):
            return dict(part["data"])
        if ptype == "text" and part.get("text"):
            import json

            try:
                parsed = json.loads(str(part["text"]))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    if isinstance(params.get("data"), dict):
        return dict(params["data"])
    return {}


def create_pricing_a2a_app(
    cfg: DeskConfig | None = None,
    pool_size: int = 8,
    base_url: str = "http://127.0.0.1:8780",
    budget: SubagentBudget | None = None,
) -> Starlette:
    """Create Starlette A2A Server exposing AgentCard and JSON-RPC 2.0 task execution."""
    active_cfg = cfg or DeskConfig.from_env()
    # Pre-initialize thread-safe pool of DeskLLMClient instances on main thread
    client_pool: queue.Queue[DeskLLMClient] = queue.Queue()
    for _ in range(max(1, pool_size)):
        client_pool.put(DeskLLMClient(config=active_cfg, max_attempts=3, base_backoff_seconds=0.8))

    tasks_store: dict[str, dict[str, Any]] = {}
    card = build_pricing_agent_card(base_url=base_url)

    async def handle_agent_card(_: Request) -> JSONResponse:
        return JSONResponse(card)

    async def handle_healthz(_: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "agent": card["name"], "protocolVersion": A2A_PROTOCOL_VERSION})

    async def handle_a2a_rpc(request: Request) -> JSONResponse:
        try:
            rpc = await request.json()
        except Exception:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON"}},
                status_code=400,
            )

        req_id = rpc.get("id")
        method = str(rpc.get("method") or "")
        params = rpc.get("params") or {}

        if method == "tasks/get":
            tid = str(params.get("id") or "")
            if tid not in tasks_store:
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": f"Task '{tid}' not found"}},
                    status_code=404,
                )
            return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": tasks_store[tid]})

        if method not in {"message/send", "tasks/send"}:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unsupported A2A method '{method}'"}},
                status_code=404,
            )

        task_id = str(params.get("id") or f"a2a_task_{uuid.uuid4().hex[:10]}")
        context_id = str((params.get("message") or {}).get("contextId") or f"ctx_{uuid.uuid4().hex[:8]}")
        data_in = _extract_a2a_data_payload(params)

        # Optional deterministic fault simulation for worker retry/crash resilience proofs
        sim_fault = str(data_in.get("simulate_fault") or "")
        if sim_fault == "crash":
            failed_task = {
                "id": task_id,
                "contextId": context_id,
                "status": {
                    "state": "failed",
                    "message": "Simulated A2A pricing worker crash",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
                "artifacts": [],
            }
            tasks_store[task_id] = failed_task
            return JSONResponse(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32050, "message": "A2A worker crashed"}},
                status_code=500,
            )

        shard_id = str(data_in.get("shard_id") or "inline_batch")
        shard_path = Path(data_in["shard_path"]) if data_in.get("shard_path") else None
        catalog_path = Path(data_in["catalog_path"]) if data_in.get("catalog_path") else None
        policy_pack_path = Path(data_in["policy_pack_path"]) if data_in.get("policy_pack_path") else None
        directive = str(data_in.get("orchestrator_directive") or "")

        def _run_isolated_worker() -> WorkerReport:
             borrowed = client_pool.get()
            try:
                auditor = PricingAuditorAgent(client=borrowed, budget=budget)
                rep = auditor.audit_shard(
                    shard_id=shard_id,
                    shard_path=shard_path,
                    catalog_path=catalog_path,
                    policy_pack_path=policy_pack_path,
                    inline_orders=data_in.get("orders"),
                    inline_catalog=data_in.get("catalog"),
                    orchestrator_directive=directive,
                )
                rep.transport = "a2a_jsonrpc"
                return rep
            finally:
                client_pool.put(borrowed)

        try:
            report = await asyncio.to_thread(_run_isolated_worker)
        except Exception as exc:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}},
                status_code=500,
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        task_obj = {
            "id": task_id,
            "contextId": context_id,
            "status": {"state": "completed", "timestamp": now_iso},
            "artifacts": [
                {
                    "artifactId": f"art_{shard_id}",
                    "name": "pricing_audit_report",
                    "parts": [{"type": "data", "data": report.to_dict()}],
                }
            ],
            "metadata": {
                "skillId": "audit-order-pricing",
                "shardId": shard_id,
                "inputTokens": report.input_tokens,
                "outputTokens": report.output_tokens,
                "costUsd": round(report.cost_usd, 6),
            },
        }
        tasks_store[task_id] = task_obj
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": task_obj})

    return Starlette(
        routes=[
            Route("/.well-known/agent.json", endpoint=handle_agent_card, methods=["GET"]),
            Route("/.well-known/agent-card.json", endpoint=handle_agent_card, methods=["GET"]),
            Route("/healthz", endpoint=handle_healthz, methods=["GET"]),
            Route("/a2a", endpoint=handle_a2a_rpc, methods=["POST"]),
        ]
    )


class A2APricingClient:
    """A2A protocol client discovering /.well-known/agent.json and dispatching pricing tasks to /a2a."""

    def __init__(self, app: Starlette | None = None, base_url: str = "http://127.0.0.1:8780") -> None:
        self.app = app
        self.base_url = base_url.rstrip("/")
        self._cached_card: dict[str, Any] | None = None

    def _build_http_client(self, timeout_s: float = 65.0) -> httpx.AsyncClient:
        if self.app is not None:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url=self.base_url,
                timeout=timeout_s,
            )
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout_s)

    async def discover_agent_card(self) -> dict[str, Any]:
        if self._cached_card is not None:
            return self._cached_card
        async with self._build_http_client(timeout_s=10.0) as http:
            resp = await http.get("/.well-known/agent.json")
            resp.raise_for_status()
            card = resp.json()
            skills = {s.get("id") for s in card.get("skills", [])}
            if "audit-order-pricing" not in skills:
                raise RuntimeError(f"Remote A2A agent missing 'audit-order-pricing' skill: {skills}")
            self._cached_card = card
            return card

    async def audit_shard_via_a2a(
        self,
        payload: dict[str, Any],
        timeout_s: float = 65.0,
    ) -> WorkerReport:
        await self.discover_agent_card()
        req_id = f"rpc_{uuid.uuid4().hex[:8]}"
        task_id = f"task_{payload.get('shard_id', 'batch')}_{uuid.uuid4().hex[:6]}"
        rpc_body = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "message/send",
            "params": {
                "id": task_id,
                "message": {
                    "role": "user",
                    "messageId": f"msg_{uuid.uuid4().hex[:8]}",
                    "parts": [{"type": "data", "data": payload}],
                },
            },
        }
        async with self._build_http_client(timeout_s=timeout_s) as http:
            resp = await http.post("/a2a", json=rpc_body)
            if resp.status_code >= 400:
                raise RuntimeError(f"A2A HTTP {resp.status_code}: {resp.text[:240]}")
            body = resp.json()
            if "error" in body:
                raise RuntimeError(f"A2A RPC Error: {body['error']}")
            result = body["result"]
            art_data = result["artifacts"][0]["parts"][0]["data"]
            return WorkerReport.from_dict(art_data)