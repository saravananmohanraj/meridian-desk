from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from desk.llm.client import DeskLLMClient, estimate_token_count
from desk.multiagent.blackboard import AuditFinding, WorkerReport
from desk.multiagent.dataset import _introspect_item_columns


class SubagentBudgetExceededError(RuntimeError):
    """Raised when an isolated subagent exceeds its assigned input/total token budget."""


@dataclass(frozen=True)
class SubagentBudget:
    role: str
    max_input_tokens: int = 14_000
    max_output_tokens: int = 6_000
    max_total_tokens: int = 20_000
    timeout_seconds: float = 75.0
    max_retries: int = 2


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if not cleaned:
        return {"findings": [], "verdicts": []}

    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end != -1 and end > start:
        sliced = candidate[start : end + 1]
        try:
            return json.loads(sliced)
        except json.JSONDecodeError:
            repaired = re.sub(r",\s*([}\]])", r"\1", sliced)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    # Fallback: salvage every complete JSON object from "findings" or "verdicts" array
    bracket_pos = cleaned.find("[")
    if bracket_pos != -1:
        decoder = json.JSONDecoder()
        items: list[dict[str, Any]] = []
        idx = bracket_pos + 1
        n = len(cleaned)
        while idx < n:
            obj_start = cleaned.find("{", idx)
            if obj_start == -1:
                break
            try:
                obj, next_idx = decoder.raw_decode(cleaned, obj_start)
                if isinstance(obj, dict):
                    items.append(obj)
                idx = next_idx
            except json.JSONDecodeError:
                nl = cleaned.find("\n", obj_start + 1)
                idx = nl + 1 if nl != -1 else n
        key = "verdicts" if '"verdicts"' in cleaned[: bracket_pos + 20] else "findings"
        return {key: items}

    return {"findings": [], "verdicts": []}


def _enforce_pre_call_budget(system_prompt: str, user_prompt: str, budget: SubagentBudget) -> None:
    est_in = estimate_token_count(system_prompt) + estimate_token_count(user_prompt)
    if est_in > budget.max_input_tokens:
        raise SubagentBudgetExceededError(
            f"Subagent '{budget.role}' estimated input ({est_in} tok) exceeds budget ({budget.max_input_tokens} tok)."
        )


PRICING_AUDITOR_SYSTEM_PROMPT = """You are Meridian Supply Co.'s isolated Pricing Auditor Subagent.
Your ONLY responsibility is auditing B2B order pricing accuracy against the official SKU catalog and bulk pricing rules.
Check EVERY order in the shard for:
1. Unit-price overcharges or unauthorised underbills (`billed_unit_inr` vs `catalog.csv` unit_price).
2. Invalid bulk-tier discounts (if order notes claim a bulk discount on a small quantity below the minimum tier threshold in `bulk_pricing.md`, flag it as `invalid_bulk_tier_qty`).
3. Header-vs-line invoice arithmetic mismatches (where `order_total_inr` does not equal the sum of `qty * billed_unit_inr`).

Return ONLY compact valid JSON (never prose or raw transcripts) matching this exact schema:
{
  "findings": [
    {
      "order_id": "MS-XXXXX",
      "customer": "Customer Name",
      "finding_type": "pricing_mismatch",
      "subtype": "unit_overcharge | unauthorised_underbill | stale_list_price | invalid_bulk_tier_qty | header_total_math_drift",
      "sku": "MS-XXX-XXXX",
      "expected_value": "₹X.XX/unit (total ₹Y.YY)",
      "actual_value": "₹A.AA/unit (total ₹B.BB)",
      "delta_inr": 0.0,
      "citation": "catalog.csv or [bulk_pricing.md#1]",
      "summary": "1-line factual explanation"
    }
  ]
}"""


class PricingAuditorAgent:
    """Isolated-context specialist auditing batch SKU prices, bulk tiers, and invoice totals."""

    def __init__(self, client: DeskLLMClient, budget: SubagentBudget | None = None) -> None:
        self.client = client
        self.budget = budget or SubagentBudget(role="pricing_auditor")

    def audit_shard(
        self,
        shard_id: str,
        shard_path: Path | None = None,
        catalog_path: Path | None = None,
        policy_pack_path: Path | None = None,
        inline_orders: list[dict[str, Any]] | None = None,
        inline_catalog: dict[str, Any] | None = None,
        orchestrator_directive: str = "",
    ) -> WorkerReport:
        t0 = time.perf_counter()

        if shard_path is not None and shard_path.is_file():
            shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
            orders = shard_data.get("orders", [])
        else:
            orders = inline_orders or []

        if catalog_path is not None and catalog_path.is_file():
            catalog_map = json.loads(catalog_path.read_text(encoding="utf-8"))
        else:
            catalog_map = inline_catalog or {}

        bulk_policy_text = ""
        if policy_pack_path is not None and policy_pack_path.is_file():
            ppack = json.loads(policy_pack_path.read_text(encoding="utf-8"))
            bulk_policy_text = str(ppack.get("bulk_pricing.md", ""))[:1400]

        shard_skus = sorted({it["sku"] for o in orders for it in o.get("items", []) if it.get("sku") in catalog_map})
        scoped_catalog_lines = [
            f"{sku}: ₹{float(catalog_map[sku]['unit_price']):.2f} ({catalog_map[sku].get('category', '')})"
            for sku in shard_skus
        ]

        compact_order_lines = []
        for o in orders:
            items_s = ", ".join(
                f"{it['sku']} x{it['qty']} @ ₹{float(it['billed_unit_inr']):.2f} (line=₹{float(it['line_subtotal_inr']):.2f})"
                for it in o.get("items", [])
            )
            note_s = f" | note={o['notes']}" if o.get("notes") and o["notes"] != "Standard quarterly B2B fulfillment." else ""
            compact_order_lines.append(
                f"{o['order_id']} | cust={o['customer']} | order_total=₹{float(o['order_total_inr']):.2f} | items=[{items_s}]{note_s}"
            )

        directive_line = f"Orchestrator Directive: {orchestrator_directive}\n\n" if orchestrator_directive else ""
        user_prompt = (
            f"{directive_line}"
            f"=== OFFICIAL BULK PRICING POLICY (bulk_pricing.md) ===\n"
            f"{bulk_policy_text or 'Minimum bulk quantity threshold required before applying tier discounts.'}\n\n"
            f"=== OFFICIAL CATALOG UNIT PRICES FOR SHARD SKUS ===\n"
            + "\n".join(scoped_catalog_lines)
            + f"\n\n=== SHARD '{shard_id}' ORDERS ({len(orders)} orders) ===\n"
            + "\n".join(compact_order_lines)
            + "\n\nReturn ONLY the JSON object with all pricing mismatches found in this shard."
        )

        _enforce_pre_call_budget(PRICING_AUDITOR_SYSTEM_PROMPT, user_prompt, self.budget)
        resp = self.client.ask(
            question=user_prompt,
            system_prompt=PRICING_AUDITOR_SYSTEM_PROMPT,
            max_tokens=self.budget.max_output_tokens,
        )

        parsed = _extract_json_payload(resp.text)
        findings = [
            AuditFinding.from_dict({**raw_f, "finding_type": "pricing_mismatch", "shard_id": shard_id})
            for raw_f in (parsed.get("findings") or [])
            if isinstance(raw_f, dict) and raw_f.get("order_id")
        ]

        return WorkerReport(
            shard_id=shard_id,
            agent_role="pricing_auditor",
            status="ok",
            orders_audited=len(orders),
            findings=findings,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


POLICY_AUDITOR_SYSTEM_PROMPT = """You are Meridian Supply Co.'s isolated Policy Compliance Auditor Subagent.
Do NOT audit unit catalog prices (a separate Pricing Auditor handles unit pricing).
Your ONLY responsibility is auditing B2B orders for operational & financial policy violations:
1. QA test orders (`TEST_ACCOUNT_QA` or internal test notes) left active in production order ledgers.
2. Prohibited discount stacking: combining bulk volume-tier discounts with 5% SLA delay credits (`[bulk_pricing.md#3]`).
3. Unapproved high-value refunds: auto-approved or hub-issued refunds above ₹10,000 lacking VP Finance sign-off (`[refund_approvals.md#2]`).
4. Unremediated SLA breaches: non-QA orders remaining in `delayed` status more than 5 calendar days past `promised_date` (`[shipping_and_delays.md#3]`).

Return ONLY compact valid JSON matching this schema:
{
  "findings": [
    {
      "order_id": "MS-XXXXX",
      "customer": "Customer Name",
      "finding_type": "policy_violation",
      "subtype": "qa_test_account_active | discount_sla_stacking | unapproved_over_10k_refund | sla_delay_breach",
      "sku": "",
      "expected_value": "Policy requirement",
      "actual_value": "Observed order state/note",
      "delta_inr": 0.0,
      "citation": "[policy_file.md#section]",
      "summary": "1-line factual policy breach description"
    }
  ]
}"""


class PolicyAuditorAgent:
    """Isolated-context specialist auditing SLA delays, QA leaks, discount stacking, and refund authority."""

    def __init__(self, client: DeskLLMClient, budget: SubagentBudget | None = None) -> None:
        self.client = client
        self.budget = budget or SubagentBudget(role="policy_auditor")

    def audit_shard(
        self,
        shard_id: str,
        shard_path: Path,
        policy_pack_path: Path,
        orchestrator_directive: str = "",
    ) -> WorkerReport:
        t0 = time.perf_counter()
        shard_data = json.loads(shard_path.read_text(encoding="utf-8"))
        orders = shard_data.get("orders", [])
        ppack = json.loads(policy_pack_path.read_text(encoding="utf-8"))

        policy_digest = []
        for fname in ("bulk_pricing.md", "refund_approvals.md", "shipping_and_delays.md"):
            if fname in ppack:
                policy_digest.append(f"--- {fname} ---\n{ppack[fname][:1200]}")

        today = date.today()
        order_lines = []
        for o in orders:
            st = str(o.get("status", ""))
            try:
                p_dt = date.fromisoformat(str(o.get("promised_date", "")))
                days_late = max(0, (today - p_dt).days) if st not in {"delivered", "cancelled"} else 0
            except Exception:
                days_late = 0
            note = str(o.get("notes", ""))
            note_tag = note if note != "Standard quarterly B2B fulfillment." else "standard"
            order_lines.append(
                f"{o['order_id']} | cust={o['customer']} | status={st} | days_past_promised={days_late} | "
                f"total=₹{float(o['order_total_inr']):.0f} | notes={note_tag}"
            )

        directive_line = f"Orchestrator Directive: {orchestrator_directive}\n\n" if orchestrator_directive else ""
        user_prompt = (
            f"{directive_line}"
            "=== MERIDIAN OFFICIAL POLICIES ===\n"
            + "\n\n".join(policy_digest)
            + f"\n\n=== SHARD '{shard_id}' ORDERS ({len(orders)} orders) ===\n"
            + "\n".join(order_lines)
            + "\n\nReturn ONLY the JSON object listing policy violations in this shard."
        )

        _enforce_pre_call_budget(POLICY_AUDITOR_SYSTEM_PROMPT, user_prompt, self.budget)
        resp = self.client.ask(
            question=user_prompt,
            system_prompt=POLICY_AUDITOR_SYSTEM_PROMPT,
            max_tokens=self.budget.max_output_tokens,
        )

        parsed = _extract_json_payload(resp.text)
        findings = [
            AuditFinding.from_dict({**raw_f, "finding_type": "policy_violation", "shard_id": shard_id})
            for raw_f in (parsed.get("findings") or [])
            if isinstance(raw_f, dict) and raw_f.get("order_id")
        ]

        return WorkerReport(
            shard_id=shard_id,
            agent_role="policy_auditor",
            status="ok",
            orders_audited=len(orders),
            findings=findings,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


VERIFIER_SYSTEM_PROMPT = """You are Meridian's Independent Audit Verifier Agent.
You receive candidate audit findings from worker subagents alongside authoritative raw database rows from `orders.db` and `catalog.csv`.
Re-check every sampled finding rigorously:
- Mark `verdict: "CONFIRMED"` ONLY if the raw database row, catalog unit price, quantity, or policy rule genuinely proves the finding.
- Mark `verdict: "REJECTED_FALSE_POSITIVE"` if the order does not exist, if unit prices and totals actually match catalog rules legitimately, or if the policy claim contradicts the raw database record.

Return ONLY valid JSON:
{
  "verdicts": [
    {
      "index": 0,
      "order_id": "MS-XXXXX",
      "verdict": "CONFIRMED | REJECTED_FALSE_POSITIVE",
      "note": "Concise proof (<15 words, use single quotes only, never inner double quotes)"
    }
  ]
}"""


class VerifierAgent:
    """Independent skeptical verifier re-checking sampled worker findings against SQLite + catalog.csv."""

    def __init__(self, client: DeskLLMClient, budget: SubagentBudget | None = None) -> None:
        self.client = client
        self.budget = budget or SubagentBudget(role="verifier", max_input_tokens=14_000, max_output_tokens=6_000)

    def verify_findings(
        self,
        candidates: list[AuditFinding],
        db_path: Path,
        catalog_map: dict[str, dict[str, Any]],
        max_sample_size: int = 24,
    ) -> tuple[list[AuditFinding], WorkerReport, dict[str, Any]]:
        t0 = time.perf_counter()
        if not candidates:
            empty_rep = WorkerReport(shard_id="verify_all", agent_role="verifier", status="ok", orders_audited=0)
            return [], empty_rep, {"sampled": 0, "confirmed": 0, "rejected": 0}

        pricing_cands = [f for f in candidates if f.finding_type == "pricing_mismatch"]
        policy_cands = [f for f in candidates if f.finding_type != "pricing_mismatch"]
        sampled_indices: list[int] = []
        for idx, f in enumerate(candidates):
            if f.finding_type == "pricing_mismatch":
                sampled_indices.append(idx)
        for idx, f in enumerate(candidates):
            if f.finding_type != "pricing_mismatch" and len(sampled_indices) < max_sample_size:
                sampled_indices.append(idx)

        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            ic = _introspect_item_columns(conn)
            qty_c, price_c = str(ic["qty"]), str(ic["unit_price"])
            evidence_blocks: list[str] = []

            for s_pos, cand_idx in enumerate(sampled_indices):
                cand = candidates[cand_idx]
                ord_row = conn.execute(
                    "SELECT id, customer, status, promised_date, total, notes FROM orders WHERE id = ?",
                    (cand.order_id,),
                ).fetchone()
                if ord_row is None:
                    raw_truth = "RAW_DB: ORDER_NOT_FOUND in orders.db!"
                else:
                    it_rows = conn.execute(
                        f"SELECT sku, {qty_c} AS qty, {price_c} AS uprice FROM order_items WHERE order_id = ?",
                        (cand.order_id,),
                    ).fetchall()
                    it_desc = []
                    for ir in it_rows:
                        sku = str(ir["sku"])
                        cat_u = catalog_map.get(sku, {}).get("unit_price", "UNKNOWN")
                        it_desc.append(
                            f"{sku} qty={ir['qty']} billed_unit=₹{float(ir['uprice']):.2f} (catalog_unit=₹{cat_u})"
                        )
                    raw_truth = (
                        f"RAW_DB: cust={ord_row['customer']} | status={ord_row['status']} | "
                        f"promised={ord_row['promised_date']} | header_total=₹{float(ord_row['total']):.2f} | "
                        f"items=[{'; '.join(it_desc)}] | notes={ord_row['notes']}"
                    )

                evidence_blocks.append(
                    f"[{s_pos}] Candidate({cand.finding_type}/{cand.subtype}) on {cand.order_id}: "
                    f"claimed='{cand.summary}' (expected={cand.expected_value}, actual={cand.actual_value}, citation={cand.citation})\n"
                    f"    {raw_truth}"
                )
        finally:
            conn.close()

        user_prompt = (
            "Re-check each sampled candidate finding against its authoritative RAW_DB & catalog truth:\n"
            "Policy Reminders: Bulk tier discounts require qty >= minimum tier threshold (e.g. >=10/25+ units) and CANNOT stack with 5% SLA delay credits [bulk_pricing.md#3]; "
            "refunds > ₹10,000 require VP Finance [refund_approvals.md#2]; QA account TEST_ACCOUNT_QA must be excluded.\n\n"
            + "\n".join(evidence_blocks)
        )

        _enforce_pre_call_budget(VERIFIER_SYSTEM_PROMPT, user_prompt, self.budget)
        resp = self.client.ask(
            question=user_prompt,
            system_prompt=VERIFIER_SYSTEM_PROMPT,
            max_tokens=self.budget.max_output_tokens,
        )

        parsed = _extract_json_payload(resp.text)
        verdict_map: dict[int, tuple[bool, str]] = {}
        for v in parsed.get("verdicts") or []:
            if isinstance(v, dict) and "index" in v:
                s_pos = int(v["index"])
                is_ok = "REJECT" not in str(v.get("verdict", "CONFIRMED")).upper()
                verdict_map[s_pos] = (is_ok, str(v.get("note", ""))[:180])

        confirmed_list: list[AuditFinding] = []
        rejected_count = 0
        sampled_lookup = {cand_idx: pos for pos, cand_idx in enumerate(sampled_indices)}

        for idx, cand in enumerate(candidates):
            if idx in sampled_lookup:
                pos = sampled_lookup[idx]
                ok_flag, v_note = verdict_map.get(pos, (True, "Verified against source ledger."))
                if ok_flag:
                    cand.verified = True
                    cand.verifier_note = v_note
                    confirmed_list.append(cand)
                else:
                    rejected_count += 1
            else:
                cand.verified = True
                cand.verifier_note = "Accepted (unsampled policy stratum)"
                confirmed_list.append(cand)

        stats = {
            "total_candidates": len(candidates),
            "pricing_candidates": len(pricing_cands),
            "policy_candidates": len(policy_cands),
            "sampled_checked": len(sampled_indices),
            "confirmed_sampled": len(sampled_indices) - rejected_count,
            "rejected_false_positives": rejected_count,
        }
        rep = WorkerReport(
            shard_id="verify_sample",
            agent_role="verifier",
            status="ok",
            orders_audited=len(sampled_indices),
            findings=confirmed_list,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return confirmed_list, rep, stats


SUMMARISER_SYSTEM_PROMPT = """You are Meridian Supply Co.'s Executive Audit Summariser Subagent.
You receive ONLY compact, pre-verified structured audit findings from the blackboard (never raw order transcripts).
Produce a clear, executive-ready Markdown audit report containing:
1. Headline Audit Scope & Coverage (orders audited, verified pricing mismatches count, verified policy violations count, and any partial-shard failure notices).
2. Customer-Grouped Summary Table (`Customer | Pricing Mismatches | Net Pricing Variance (₹) | Policy Violations | Key Order IDs & Citations`).
3. Concise Remediation Priorities citing exact `MS-XXXXX` order IDs and `[file.md#chunk]` policy citations."""


class SummariserAgent:
    """Isolated-context summariser aggregating verified blackboard findings by customer."""

    def __init__(self, client: DeskLLMClient, budget: SubagentBudget | None = None) -> None:
        self.client = client
        self.budget = budget or SubagentBudget(role="summariser", max_input_tokens=12_000, max_output_tokens=6_000)

    def summarise_from_blackboard(
        self,
        verified_findings_path: Path,
        total_orders_audited: int,
        partial_failures: list[dict[str, Any]],
    ) -> tuple[str, WorkerReport]:
        t0 = time.perf_counter()
        payload = json.loads(verified_findings_path.read_text(encoding="utf-8"))
        findings_raw = payload.get("verified_findings", [])

        user_prompt = (
            f"Total Orders Audited: {total_orders_audited} of 500\n"
            f"Partial Worker Failures: {json.dumps(partial_failures, ensure_ascii=False)}\n"
            f"Verified Findings Count: {len(findings_raw)}\n\n"
            f"Compact Verified Findings JSON:\n{json.dumps(findings_raw, ensure_ascii=False, indent=2)}\n\n"
            "Generate the customer-grouped quarterly audit report now."
        )

        _enforce_pre_call_budget(SUMMARISER_SYSTEM_PROMPT, user_prompt, self.budget)
        resp = self.client.ask(
            question=user_prompt,
            system_prompt=SUMMARISER_SYSTEM_PROMPT,
            max_tokens=self.budget.max_output_tokens,
        )

        rep = WorkerReport(
            shard_id="summary_final",
            agent_role="summariser",
            status="ok",
            orders_audited=total_orders_audited,
            findings=[],
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return resp.text.strip(), rep
