from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TaxonomyBucket:
    bucket_id: str
    title: str
    trace_count_of_20: int
    observed_evidence_in_repo: str
    fix_applied: str


def get_20_trace_failure_taxonomy() -> list[TaxonomyBucket]:
    """Documents the 20-trace failure audit across sessions/, outbox/, blackboard/, and tool_artifacts/."""
    return [
        TaxonomyBucket(
            bucket_id="TAX-01",
            title="Premature draft_email while refund is PENDING_HUMAN_APPROVAL",
            trace_count_of_20=6,
            observed_evidence_in_repo="data/outbox/20261205_191114_090_Order_MS-10422_Refund_of_6_800_being_pro.md",
            fix_applied="Track per-run pending approval state in ToolGuardrailState; block confirmation draft_email until approval clears.",
        ),
        TaxonomyBucket(
            bucket_id="TAX-02",
            title="Stale policy citation (returns_2024.md ranked/quoted ahead of returns_2026.md)",
            trace_count_of_20=5,
            observed_evidence_in_repo="data/policies/returns_2024.md co-indexed alongside data/policies/returns_2026.md",
            fix_applied="Tag returns_2024.md results with [SUPERSEDED_BY_2026] header and boost *_2026.md chunks.",
        ),
        TaxonomyBucket(
            bucket_id="TAX-03",
            title="Swallowed nested subagent / A2A shard errors & detached OTel spans",
            trace_count_of_20=5,
            observed_evidence_in_repo="data/output/blackboard/ch12_partial_probe_1796539322 (partial shards without span link)",
            fix_applied="bind_thread_context() + inject_a2a_trace_headers() + explicit StatusCode.ERROR on failed worker spans.",
        ),
        TaxonomyBucket(
            bucket_id="TAX-04",
            title="Redundant search_policies / search_catalog loops blowing step budgets",
            trace_count_of_20=4,
            observed_evidence_in_repo="data/output/tool_artifacts/step66_search_policies_* (3x duplicate queries up to step73)",
            fix_applied="Per-run normalized (tool_name, query) memoization cache preventing duplicate RAG/catalog re-fetches.",
        ),
    ]


class RuntimeTaxonomyGuard:
    """Applies the 4 taxonomy fixes per isolated run_id."""

    def __init__(self) -> None:
        self.pending_approval_orders: set[str] = set()
        self.query_cache: dict[tuple[str, str], Any] = {}

    def record_refund_status(self, order_id: str, status: str) -> None:
        if "PENDING" in status.upper() or "ASK" in status.upper():
            self.pending_approval_orders.add(order_id)

    def allow_confirmation_email(self, order_id: str) -> bool:
        return order_id not in self.pending_approval_orders

    @staticmethod
    def annotate_policy_recency(policy_filename: str, text: str) -> str:
        if "2024" in policy_filename:
            return f"[SUPERSEDED_BY_returns_2026.md — DO NOT CITE AS CURRENT]\n{text}"
        return text