from __future__ import annotations

import asyncio
import queue
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from desk.config import DeskConfig
from desk.llm.client import DeskLLMClient
from desk.multiagent.a2a import A2APricingClient, create_pricing_a2a_app
from desk.multiagent.blackboard import (
    AuditFinding,
    BlackboardStore,
    ShardFailureRecord,
    WorkerReport,
)
from desk.multiagent.dataset import (
    PlantedMismatch,
    load_catalog_map,
    read_all_orders_with_items,
)
from desk.multiagent.subagents import (
    PolicyAuditorAgent,
    SubagentBudget,
    SummariserAgent,
    VerifierAgent,
)


@dataclass
class RoleMetrics:
    role: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    retries_used: int = 0
    failures: int = 0
    findings_emitted: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class MultiAgentAuditResult:
    audit_id: str
    status: str  # "completed" | "completed_partial"
    wall_clock_s: float
    total_orders: int
    orders_audited_pricing: int
    orders_audited_policy: int
    batch_size: int
    concurrency_cap: int
    a2a_agent_card: dict[str, Any]
    verified_findings: list[AuditFinding]
    planted_total: int
    planted_caught_count: int
    planted_caught_ids: list[str]
    planted_missed_ids: list[str]
    verifier_stats: dict[str, Any]
    role_metrics: dict[str, RoleMetrics]
    partial_failures: list[ShardFailureRecord] = field(default_factory=list)
    executive_summary: str = ""
    blackboard_dir: str = ""

    @property
    def total_input_tokens(self) -> int:
        return sum(m.input_tokens for m in self.role_metrics.values())

    @property
    def total_output_tokens(self) -> int:
        return sum(m.output_tokens for m in self.role_metrics.values())

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return round(sum(m.cost_usd for m in self.role_metrics.values()), 6)


DEFAULT_ORCHESTRATOR_PROMPT = (
    "Audit every order in your assigned 50-order shard with high precision: cross-check all SKU unit prices, "
    "bulk discount quantity thresholds, and header-vs-line invoice arithmetic, and flag every policy breach."
)


class LeadAuditOrchestrator:
    """Partitions 500-order audits onto a Blackboard and coordinates isolated subagents + A2A pricing."""

    def __init__(
        self,
        cfg: DeskConfig | None = None,
        batch_size: int = 50,
        concurrency_cap: int = 6,
        orchestrator_directive: str = DEFAULT_ORCHESTRATOR_PROMPT,
        a2a_base_url: str | None = None,
    ) -> None:
        self.cfg = cfg or DeskConfig.from_env()
        self.batch_size = batch_size
        self.concurrency_cap = max(1, concurrency_cap)
        self.orchestrator_directive = orchestrator_directive
        self.a2a_base_url = a2a_base_url

    async def _execute_worker_with_resilience(
        self,
        sem: asyncio.Semaphore,
        shard_id: str,
        order_range: str,
        role: str,
        budget: SubagentBudget,
        coro_factory: Callable[[int], Any],
    ) -> tuple[WorkerReport | None, ShardFailureRecord | None, int]:
        retries_used = 0
        last_err = ""

        for attempt in range(1, budget.max_retries + 2):
            async with sem:
                try:
                    rep: WorkerReport = await asyncio.wait_for(
                        coro_factory(attempt),
                        timeout=budget.timeout_seconds,
                    )
                    rep.attempts = attempt
                    return rep, None, retries_used
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    if attempt <= budget.max_retries:
                        retries_used += 1
                        await asyncio.sleep(0.35 * (2 ** (attempt - 1)))
                    else:
                        fail = ShardFailureRecord(
                            shard_id=shard_id,
                            agent_role=role,
                            order_range=order_range,
                            attempts=attempt,
                            error=last_err[:220],
                        )
                        return None, fail, retries_used

        return None, ShardFailureRecord(shard_id, role, order_range, 1, last_err), retries_used

    async def run_audit_async(
        self,
        audit_db_path: Path,
        planted_manifest: list[PlantedMismatch] | None = None,
        audit_id: str | None = None,
        fault_injection: dict[str, str] | None = None,
        extra_verifier_false_positives: list[AuditFinding] | None = None,
    ) -> MultiAgentAuditResult:
        t_start = time.perf_counter()
        faults = fault_injection or {}

        bb_root = self.cfg.data_dir / "output" / "blackboard"
        blackboard = BlackboardStore(root_dir=bb_root, audit_id=audit_id)

        # 1. Partition 500 orders + catalog + policy pack onto the Blackboard (zero bulk data in prompts)
        catalog_map = load_catalog_map(self.cfg.data_dir / "catalog.csv")
        all_orders = read_all_orders_with_items(audit_db_path)
        catalog_path = blackboard.write_catalog_snapshot(catalog_map)
        policy_pack_path = blackboard.write_policy_pack(self.cfg.data_dir / "policies")
        shards = blackboard.write_order_shards(all_orders, batch_size=self.batch_size)

        # 2. Pre-create thread-safe client pool on main thread (avoids botocore lazy-init races)
        client_pool: queue.Queue[DeskLLMClient] = queue.Queue()
        for _ in range(self.concurrency_cap + 2):
            client_pool.put(DeskLLMClient(config=self.cfg, max_attempts=3, base_backoff_seconds=0.8))

        pricing_budget = SubagentBudget(role="pricing_auditor", max_retries=2, timeout_seconds=65.0)
        policy_budget = SubagentBudget(role="policy_auditor", max_retries=2, timeout_seconds=65.0)

        # 3. Set up A2A Pricing Server & Client (discovers /.well-known/agent.json)
        if self.a2a_base_url:
            a2a_client = A2APricingClient(app=None, base_url=self.a2a_base_url)
        else:
            a2a_app = create_pricing_a2a_app(
                cfg=self.cfg,
                pool_size=self.concurrency_cap,
                budget=pricing_budget,
            )
            a2a_client = A2APricingClient(app=a2a_app)

        agent_card = await a2a_client.discover_agent_card()
        sem = asyncio.Semaphore(self.concurrency_cap)

        # 4. Dispatch isolated Pricing (via A2A) & Policy subagents across all shards concurrently
        tasks: list[Any] = []
        for sh in shards:
            sid = str(sh["shard_id"])
            spath = Path(sh["shard_path"])
            orange = str(sh["order_range"])

            def _make_pricing_coro(s_id: str = sid, s_path: Path = spath) -> Callable[[int], Any]:
                async def _call(attempt: int) -> WorkerReport:
                    f_mode = faults.get(f"pricing:{s_id}", "")
                    sim_fault = ""
                    if f_mode == "transient_once" and attempt == 1:
                        sim_fault = "crash"
                    elif f_mode == "permanent_crash":
                        sim_fault = "crash"
                    return await a2a_client.audit_shard_via_a2a(
                        payload={
                            "shard_id": s_id,
                            "shard_path": str(s_path),
                            "catalog_path": str(catalog_path),
                            "policy_pack_path": str(policy_pack_path),
                            "orchestrator_directive": self.orchestrator_directive,
                            "simulate_fault": sim_fault,
                        },
                        timeout_s=pricing_budget.timeout_seconds,
                    )

                return _call

            def _make_policy_coro(s_id: str = sid, s_path: Path = spath) -> Callable[[int], Any]:
                async def _call(attempt: int) -> WorkerReport:
                    f_mode = faults.get(f"policy:{s_id}", "")
                    if f_mode == "transient_once" and attempt == 1:
                        raise TimeoutError(f"Simulated transient timeout on policy:{s_id} attempt 1")
                    if f_mode == "permanent_crash":
                        raise RuntimeError(f"Simulated worker crash on policy:{s_id}")

                    def _sync_policy() -> WorkerReport:
                        c = client_pool.get()
                        try:
                            return PolicyAuditorAgent(client=c, budget=policy_budget).audit_shard(
                                shard_id=s_id,
                                shard_path=s_path,
                                policy_pack_path=policy_pack_path,
                                orchestrator_directive=self.orchestrator_directive,
                            )
                        finally:
                            client_pool.put(c)

                    return await asyncio.to_thread(_sync_policy)

                return _call

            tasks.append(
                self._execute_worker_with_resilience(
                    sem, sid, orange, "pricing_auditor", pricing_budget, _make_pricing_coro()
                )
            )
            tasks.append(
                self._execute_worker_with_resilience(
                    sem, sid, orange, "policy_auditor", policy_budget, _make_policy_coro()
                )
            )

        worker_outcomes = await asyncio.gather(*tasks)

        role_metrics: dict[str, RoleMetrics] = {
            "pricing_auditor": RoleMetrics(role="pricing_auditor"),
            "policy_auditor": RoleMetrics(role="policy_auditor"),
            "verifier": RoleMetrics(role="verifier"),
            "summariser": RoleMetrics(role="summariser"),
        }

        candidate_findings: list[AuditFinding] = []
        partial_failures: list[ShardFailureRecord] = []
        orders_pricing = 0
        orders_policy = 0

        for rep, fail, retries in worker_outcomes:
            if rep is not None:
                blackboard.write_worker_report(rep)
                rm = role_metrics[rep.agent_role]
                rm.calls += rep.attempts
                rm.input_tokens += rep.input_tokens
                rm.output_tokens += rep.output_tokens
                rm.cost_usd += rep.cost_usd
                rm.retries_used += retries
                rm.findings_emitted += len(rep.findings)
                candidate_findings.extend(rep.findings)
                if rep.agent_role == "pricing_auditor":
                    orders_pricing += rep.orders_audited
                elif rep.agent_role == "policy_auditor":
                    orders_policy += rep.orders_audited
            elif fail is not None:
                partial_failures.append(fail)
                rm = role_metrics[fail.agent_role]
                rm.calls += fail.attempts
                rm.retries_used += retries
                rm.failures += 1

        if extra_verifier_false_positives:
            candidate_findings.extend(extra_verifier_false_positives)

        # 5. Independent Verifier Agent re-checks sampled findings against raw SQLite + catalog
        lead_client = client_pool.get()
        try:
            verifier = VerifierAgent(client=lead_client)
            verified_findings, ver_rep, ver_stats = await asyncio.to_thread(
                verifier.verify_findings,
                candidate_findings,
                audit_db_path,
                catalog_map,
            )
            vm = role_metrics["verifier"]
            vm.calls = 1
            vm.input_tokens = ver_rep.input_tokens
            vm.output_tokens = ver_rep.output_tokens
            vm.cost_usd = ver_rep.cost_usd
            vm.findings_emitted = len(verified_findings)

            vf_path = blackboard.write_verified_findings(verified_findings, ver_stats)

            # 6. Isolated Summariser Agent generates customer-grouped report from compact findings
            summariser = SummariserAgent(client=lead_client)
            partial_dicts = [
                {
                    "shard_id": pf.shard_id,
                    "role": pf.agent_role,
                    "order_range": pf.order_range,
                    "error": pf.error,
                }
                for pf in partial_failures
            ]
            summary_md, sum_rep = await asyncio.to_thread(
                summariser.summarise_from_blackboard,
                vf_path,
                min(orders_pricing, orders_policy) if not partial_failures else max(orders_pricing, orders_policy),
                partial_dicts,
            )
            sm = role_metrics["summariser"]
            sm.calls = 1
            sm.input_tokens = sum_rep.input_tokens
            sm.output_tokens = sum_rep.output_tokens
            sm.cost_usd = sum_rep.cost_usd
            blackboard.write_executive_summary(summary_md)
        finally:
            client_pool.put(lead_client)

        # 7. Score against the 10 Planted Pricing Mismatches manifest
        caught_pricing_ids = {
            f.order_id for f in verified_findings if f.finding_type == "pricing_mismatch"
        }
        planted_list = planted_manifest or []
        planted_ids = [p.order_id for p in planted_list]
        caught_planted = sorted([oid for oid in planted_ids if oid in caught_pricing_ids])
        missed_planted = sorted([oid for oid in planted_ids if oid not in caught_pricing_ids])

        wall_s = round(time.perf_counter() - t_start, 2)
        status = "completed_partial" if partial_failures else "completed"

        return MultiAgentAuditResult(
            audit_id=blackboard.audit_id,
            status=status,
            wall_clock_s=wall_s,
            total_orders=len(all_orders),
            orders_audited_pricing=orders_pricing,
            orders_audited_policy=orders_policy,
            batch_size=self.batch_size,
            concurrency_cap=self.concurrency_cap,
            a2a_agent_card=agent_card,
            verified_findings=verified_findings,
            planted_total=len(planted_ids),
            planted_caught_count=len(caught_planted),
            planted_caught_ids=caught_planted,
            planted_missed_ids=missed_planted,
            verifier_stats=ver_stats,
            role_metrics=role_metrics,
            partial_failures=partial_failures,
            executive_summary=summary_md,
            blackboard_dir=str(blackboard.base_dir),
        )

    def run_audit(
        self,
        audit_db_path: Path,
        planted_manifest: list[PlantedMismatch] | None = None,
        audit_id: str | None = None,
        fault_injection: dict[str, str] | None = None,
        extra_verifier_false_positives: list[AuditFinding] | None = None,
    ) -> MultiAgentAuditResult:
        return asyncio.run(
            self.run_audit_async(
                audit_db_path=audit_db_path,
                planted_manifest=planted_manifest,
                audit_id=audit_id,
                fault_injection=fault_injection,
                extra_verifier_false_positives=extra_verifier_false_positives,
            )
        )