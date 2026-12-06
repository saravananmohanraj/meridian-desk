from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def make_audit_id(prefix: str = "audit_q4") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:6]}"


@dataclass
class AuditFinding:
    order_id: str
    customer: str
    finding_type: str  # "pricing_mismatch" | "policy_violation"
    subtype: str
    sku: str = ""
    expected_value: str = ""
    actual_value: str = ""
    delta_inr: float = 0.0
    citation: str = ""
    summary: str = ""
    shard_id: str = ""
    verified: bool = False
    verifier_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AuditFinding:
        raw_delta = d.get("delta_inr", 0.0)
        try:
            clean_delta = round(float(str(raw_delta).replace(",", "").replace("₹", "").strip() or 0.0), 2)
        except Exception:
            clean_delta = 0.0
        return cls(
            order_id=str(d.get("order_id", "")).strip().upper(),
            customer=str(d.get("customer", "Unknown")).strip(),
            finding_type=str(d.get("finding_type", "pricing_mismatch")).strip(),
            subtype=str(d.get("subtype", "mismatch")).strip(),
            sku=str(d.get("sku", "")).strip(),
            expected_value=str(d.get("expected_value", "")).strip(),
            actual_value=str(d.get("actual_value", "")).strip(),
            delta_inr=clean_delta,
            citation=str(d.get("citation", "")).strip(),
            summary=str(d.get("summary", "")).strip()[:220],
            shard_id=str(d.get("shard_id", "")).strip(),
            verified=bool(d.get("verified", False)),
            verifier_note=str(d.get("verifier_note", "")).strip()[:180],
        )


@dataclass
class WorkerReport:
    shard_id: str
    agent_role: str
    status: str  # "ok" | "failed"
    orders_audited: int
    findings: list[AuditFinding] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 1
    transport: str = "local_isolated"
    error: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "agent_role": self.agent_role,
            "status": self.status,
            "orders_audited": self.orders_audited,
            "findings": [f.to_dict() for f in self.findings],
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 2),
            "attempts": self.attempts,
            "transport": self.transport,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WorkerReport:
        return cls(
            shard_id=str(d.get("shard_id", "")),
            agent_role=str(d.get("agent_role", "")),
            status=str(d.get("status", "ok")),
            orders_audited=int(d.get("orders_audited", 0)),
            findings=[AuditFinding.from_dict(x) for x in (d.get("findings") or [])],
            input_tokens=int(d.get("input_tokens", 0)),
            output_tokens=int(d.get("output_tokens", 0)),
            cost_usd=float(d.get("cost_usd", 0.0)),
            latency_ms=float(d.get("latency_ms", 0.0)),
            attempts=int(d.get("attempts", 1)),
            transport=str(d.get("transport", "local_isolated")),
            error=str(d.get("error", "")),
        )


@dataclass
class ShardFailureRecord:
    shard_id: str
    agent_role: str
    order_range: str
    attempts: int
    error: str


class BlackboardStore:
    """Shared file-backed blackboard keeping bulk order shards and findings out of orchestrator prompts."""

    def __init__(self, root_dir: Path, audit_id: str | None = None) -> None:
        self.audit_id = audit_id or make_audit_id()
        self.base_dir = root_dir / self.audit_id
        self.shards_dir = self.base_dir / "shards"
        self.findings_dir = self.base_dir / "findings"
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.findings_dir.mkdir(parents=True, exist_ok=True)

    def write_catalog_snapshot(self, catalog_map: dict[str, dict[str, Any]]) -> Path:
        p = self.base_dir / "catalog_ref.json"
        p.write_text(json.dumps(catalog_map, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def write_policy_pack(self, policies_dir: Path) -> Path:
        pack: dict[str, str] = {}
        if policies_dir.is_dir():
            for md in sorted(policies_dir.glob("*.md")):
                pack[md.name] = md.read_text(encoding="utf-8")
        p = self.base_dir / "policy_pack.json"
        p.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def write_order_shards(self, orders: list[dict[str, Any]], batch_size: int = 50) -> list[dict[str, Any]]:
        shard_descriptors: list[dict[str, Any]] = []
        for idx, start in enumerate(range(0, len(orders), batch_size)):
            chunk = orders[start : start + batch_size]
            shard_id = f"shard_{idx:02d}"
            shard_path = self.shards_dir / f"{shard_id}.json"
            payload = {
                "shard_id": shard_id,
                "start_index": start + 1,
                "end_index": start + len(chunk),
                "order_range": f"{chunk[0]['order_id']}..{chunk[-1]['order_id']}" if chunk else "empty",
                "orders": chunk,
            }
            shard_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            shard_descriptors.append(
                {
                    "shard_id": shard_id,
                    "shard_path": str(shard_path),
                    "order_count": len(chunk),
                    "order_range": payload["order_range"],
                }
            )
        return shard_descriptors

    def write_worker_report(self, report: WorkerReport) -> Path:
        p = self.findings_dir / f"{report.agent_role}_{report.shard_id}.json"
        p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    def write_verified_findings(self, findings: list[AuditFinding], stats: dict[str, Any]) -> Path:
        p = self.base_dir / "verified_findings.json"
        p.write_text(
            json.dumps(
                {"stats": stats, "verified_findings": [f.to_dict() for f in findings]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return p

    def write_executive_summary(self, markdown_text: str) -> Path:
        p = self.base_dir / "executive_summary.md"
        p.write_text(markdown_text, encoding="utf-8")
        return p
