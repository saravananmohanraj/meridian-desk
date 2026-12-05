from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from desk.harness.permissions import PermissionDecision, PermissionEngine

ORDER_ID_RE = re.compile(r"\b(MS-\d{5})\b")

AskPolicy = Literal["halt", "interactive", "defer"]
ApprovalCallback = Callable[[str, dict[str, Any], PermissionDecision], Literal["allow", "deny", "halt"]]


@dataclass
class PreToolOutcome:
    proceed: bool
    halt_run: bool
    decision: PermissionDecision
    synthetic_error_json: str = ""
    error_code: str = ""


@dataclass
class VerificationResult:
    ok: bool
    checks_run: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    verified_order_ids: list[str] = field(default_factory=list)


class HarnessHooks:
    """Executes pre-tool permission gates, post-tool audit logging, and on-stop verification."""

    def __init__(
        self,
        permission_engine: PermissionEngine,
        audit_log_path: Path,
        on_ask: AskPolicy = "halt",
        approval_callback: ApprovalCallback | None = None,
    ) -> None:
        self.permission_engine = permission_engine
        self.audit_log_path = audit_log_path
        self.on_ask = on_ask
        self.approval_callback = approval_callback
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_audit(self, event: dict[str, Any]) -> None:
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), **event}
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def pre_tool(
        self,
        run_id: str,
        step: int,
        call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> PreToolOutcome:
        decision = self.permission_engine.evaluate(tool_name, arguments)

        if decision.action == "allow":
            self._write_audit(
                {
                    "phase": "pre_tool",
                    "run_id": run_id,
                    "step": step,
                    "call_id": call_id,
                    "tool": tool_name,
                    "arguments": arguments,
                    "decision": "allow",
                    "rule_id": decision.rule_id,
                }
            )
            return PreToolOutcome(proceed=True, halt_run=False, decision=decision)

        if decision.action == "deny":
            err = {
                "ok": False,
                "error_code": "PERMISSION_DENIED",
                "rule_id": decision.rule_id,
                "message": decision.reason,
            }
            self._write_audit(
                {
                    "phase": "pre_tool",
                    "run_id": run_id,
                    "step": step,
                    "call_id": call_id,
                    "tool": tool_name,
                    "arguments": arguments,
                    "decision": "deny",
                    "rule_id": decision.rule_id,
                    "reason": decision.reason,
                }
            )
            return PreToolOutcome(
                proceed=False,
                halt_run=False,
                decision=decision,
                synthetic_error_json=json.dumps(err, ensure_ascii=False),
                error_code="PERMISSION_DENIED",
            )

        # decision.action == "ask"
        resolution: Literal["allow", "deny", "halt"] = "halt"
        if self.approval_callback is not None:
            resolution = self.approval_callback(tool_name, arguments, decision)
        elif self.on_ask == "interactive" and sys.stdin is not None and sys.stdin.isatty():
            prompt_txt = (
                f"\n[PERMISSION GATE — {decision.rule_id}] {decision.reason}\n"
                f"Tool: {tool_name}({json.dumps(arguments, ensure_ascii=False)})\n"
                "Approve execution? [y = allow / n = deny / h = halt run]: "
            )
            ans = input(prompt_txt).strip().lower()
            if ans in {"y", "yes"}:
                resolution = "allow"
            elif ans in {"n", "no"}:
                resolution = "deny"
            else:
                resolution = "halt"
        elif self.on_ask == "defer":
            resolution = "deny"
        else:
            resolution = "halt"

        self._write_audit(
            {
                "phase": "pre_tool",
                "run_id": run_id,
                "step": step,
                "call_id": call_id,
                "tool": tool_name,
                "arguments": arguments,
                "decision": f"ask->{resolution}",
                "rule_id": decision.rule_id,
                "reason": decision.reason,
            }
        )

        if resolution == "allow":
            return PreToolOutcome(proceed=True, halt_run=False, decision=decision)

        if resolution == "deny":
            err = {
                "ok": False,
                "error_code": "PENDING_HUMAN_APPROVAL" if self.on_ask == "defer" else "OPERATOR_DECLINED",
                "rule_id": decision.rule_id,
                "message": f"Action not executed — awaiting human approval: {decision.reason}",
            }
            return PreToolOutcome(
                proceed=False,
                halt_run=False,
                decision=decision,
                synthetic_error_json=json.dumps(err, ensure_ascii=False),
                error_code=str(err["error_code"]),
            )

        # Halt cleanly at the permission gate before executing destructive tool
        halt_err = {
            "ok": False,
            "error_code": "HALTED_AT_PERMISSION_GATE",
            "rule_id": decision.rule_id,
            "message": f"Execution stopped at permission gate ({decision.rule_id}): {decision.reason}",
        }
        return PreToolOutcome(
            proceed=False,
            halt_run=True,
            decision=decision,
            synthetic_error_json=json.dumps(halt_err, ensure_ascii=False),
            error_code="HALTED_AT_PERMISSION_GATE",
        )

    def post_tool(
        self,
        run_id: str,
        step: int,
        record: Any,
        decision: PermissionDecision,
    ) -> None:
        self._write_audit(
            {
                "phase": "post_tool",
                "run_id": run_id,
                "step": step,
                "call_id": record.call_id,
                "tool": record.name,
                "ok": record.ok,
                "error_code": record.error_code,
                "result_bytes": record.result_bytes,
                "latency_ms": record.latency_ms,
                "rule_id": decision.rule_id,
            }
        )

    def on_stop_verify(
        self,
        run_id: str,
        final_text: str,
        outbox_files: list[str],
        data_dir: Path,
    ) -> VerificationResult:
        """Mandatory verify-before-finish check: validates drafted email order IDs & self-consistency."""
        checks_run = ["non_empty_response", "draft_email_order_id_grounding"]
        issues: list[str] = []
        verified_ids: list[str] = []

        if not final_text.strip():
            issues.append("Final response text is empty. Provide a complete verified operational response.")

        db_path = data_dir / "orders.db"
        valid_db_ids: set[str] = set()
        if db_path.exists():
            conn = sqlite3.connect(db_path)
            try:
                valid_db_ids = {str(r[0]) for r in conn.execute("SELECT id FROM orders").fetchall()}
            finally:
                conn.close()

        surviving_files: list[str] = []
        for fpath_str in list(outbox_files):
            fp = Path(fpath_str)
            if not fp.is_file():
                continue
            draft_text = fp.read_text(encoding="utf-8", errors="replace")
            cited_ids = sorted(set(ORDER_ID_RE.findall(draft_text)))
            if not cited_ids:
                fp.unlink(missing_ok=True)
                issues.append(
                    f"Drafted email '{fp.name}' cites ZERO real order IDs (expected exact MS-XXXXX from orders.db). "
                    "Quarantined unverified draft — look up the real order ID and re-draft."
                )
                continue

            missing_ids = [oid for oid in cited_ids if valid_db_ids and oid not in valid_db_ids]
            if missing_ids:
                fp.unlink(missing_ok=True)
                issues.append(
                    f"Drafted email '{fp.name}' cites non-existent order ID(s) {missing_ids} not found in orders.db! "
                    "Unverified draft deleted — verify the real order ID in orders.db and re-draft."
                )
                continue

            verified_ids.extend(cited_ids)
            surviving_files.append(fpath_str)

        outbox_files[:] = surviving_files
        ok = len(issues) == 0
        self._write_audit(
            {
                "phase": "on_stop_verify",
                "run_id": run_id,
                "ok": ok,
                "checks_run": checks_run,
                "verified_order_ids": sorted(set(verified_ids)),
                "issues": issues,
            }
        )
        return VerificationResult(
            ok=ok,
            checks_run=checks_run,
            issues=issues,
            verified_order_ids=sorted(set(verified_ids)),
        )