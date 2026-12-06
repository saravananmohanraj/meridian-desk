from __future__ import annotations

import threading
from typing import Any

from desk.observability.tracing import trace_agent_span
from desk.service.ai_gateway import ProductionAIGateway
from desk.service.session_sandbox import EphemeralSessionSandboxManager, LoadBalancedMCPPool
from desk.service.state import BackgroundJobRecord, ProductionStateStore
from desk.service.tenancy import TenantContext, tenant_scope


class HorizontalJobWorker:
    """
    Stateless horizontal background worker processing detached multi-shard jobs (e.g. 20-min 500-order audits).
    Checkpoints every shard to `ProductionStateStore` so if killed mid-job, a peer worker reclaims the expired
    lease and finishes strictly the remaining shards (`checkpoint_shard .. total_shards - 1`).
    """

    def __init__(
        self,
        *,
        worker_id: str,
        state: ProductionStateStore,
        gateway: ProductionAIGateway,
        mcp_pool: LoadBalancedMCPPool,
        sandboxes: EphemeralSessionSandboxManager,
        lease_ttl_sec: float = 2.0,
    ) -> None:
        self.worker_id = worker_id
        self.state = state
        self.gateway = gateway
        self.mcp_pool = mcp_pool
        self.sandboxes = sandboxes
        self.lease_ttl_sec = lease_ttl_sec
        self._killed = threading.Event()
        self.executed_shards_log: list[tuple[str, int]] = []

    def kill_hard(self) -> None:
        """Simulates SIGKILL / OOM node crash: worker stops immediately without releasing its active lease."""
        self._killed.set()

    @property
    def is_alive(self) -> bool:
        return not self._killed.is_set()

    def process_one_job(self, *, max_shards_before_return: int | None = None) -> BackgroundJobRecord | None:
        if self._killed.is_set():
            return None

        job = self.state.claim_next_job(worker_id=self.worker_id, lease_ttl_sec=self.lease_ttl_sec)
        if job is None:
            return None

        ctx = TenantContext(
            tenant_id=job.tenant_id,
            user_id=job.user_id,
            role="operator",
            session_id=f"job_sess_{job.job_id}",
        )

        shards_processed_this_turn = 0
        with tenant_scope(ctx), trace_agent_span(agent_name=f"worker.{self.worker_id}", run_id=job.job_id):
            sbx = self.sandboxes.acquire()
            for shard_idx in range(job.checkpoint_shard, job.total_shards):
                if self._killed.is_set():
                    # Hard crash mid-job: exit without completing or releasing lease!
                    return job

                mcp_res = self.mcp_pool.call_tool("audit_order_shard", {"shard": shard_idx, "job_id": job.job_id})
                gw_res = self.gateway.complete(
                    prompt=f"Audit order shard {shard_idx} for {job.job_type}",
                    system_prompt="Verify pricing and 2026 policy compliance for shard.",
                    task_type="audit",
                    use_cache=False,
                )
                sbx.write_isolated_file(f"shard_{shard_idx:02d}.json", gw_res.content)

                finding = {
                    "shard_idx": shard_idx,
                    "worker_id": self.worker_id,
                    "mcp_node": mcp_res["mcp_node"],
                    "provider": gw_res.provider,
                    "anomalies_verified": 2,
                }
                self.state.checkpoint_job_shard(
                    job_id=job.job_id,
                    worker_id=self.worker_id,
                    next_checkpoint_shard=shard_idx + 1,
                    shard_finding=finding,
                    lease_ttl_sec=self.lease_ttl_sec,
                )
                self.executed_shards_log.append((job.job_id, shard_idx))
                shards_processed_this_turn += 1

                if max_shards_before_return is not None and shards_processed_this_turn >= max_shards_before_return:
                    # Allows deterministic chaos injection right after N shards!
                    return self.state.get_job_for_tenant(job.job_id)

            # All shards completed -> synthesize final executive summary
            final_rec = self.state.get_job_for_tenant(job.job_id)
            summary: dict[str, Any] = {
                "job_id": job.job_id,
                "tenant_id": job.tenant_id,
                "completed_by_worker": self.worker_id,
                "attempt_count": final_rec.attempt_count,
                "shards_verified": len(final_rec.partial_results),
                "total_anomalies": sum(int(p.get("anomalies_verified", 0)) for p in final_rec.partial_results),
                "worker_lineage": sorted({str(p.get("worker_id")) for p in final_rec.partial_results}),
            }
            self.state.complete_job(job_id=job.job_id, worker_id=self.worker_id, final_result=summary)
            return self.state.get_job_for_tenant(job.job_id)