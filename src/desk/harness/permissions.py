from __future__ import annotations

import fnmatch
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

PermissionAction = Literal["allow", "ask", "deny"]
PermissionMode = Literal["read-only", "ask-on-write", "auto"]

READ_TOOL_PATTERNS = (
    "search_tools",
    "read_spilled_result",
    "read_scratchpad",
    "load_skill",
    "get_*",
    "list_*",
    "scan_*",
    "search_*",
    "check_*",
    "calculate",
    "recall_*",
    "*__get_*",
    "*__list_*",
    "*__search_*",
    "*__check_*",
)

SAFE_WORKSPACE_TOOLS = (
    "update_scratchpad",
    "run_python_sandbox",
)


@dataclass(frozen=True)
class PermissionDecision:
    action: PermissionAction
    rule_id: str
    reason: str
    mode: PermissionMode


@dataclass
class PermissionRule:
    rule_id: str
    tool_pattern: str
    action: PermissionAction
    reason: str
    predicate: Callable[[dict[str, Any]], bool] | None = None

    def matches(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        base_name = tool_name.split("__")[-1]
        if not (
            fnmatch.fnmatch(tool_name, self.tool_pattern)
            or fnmatch.fnmatch(base_name, self.tool_pattern)
        ):
            return False
        if self.predicate is None:
            return True
        try:
            return bool(self.predicate(arguments))
        except Exception:
            return False


def _amount_gt(limit: float) -> Callable[[dict[str, Any]], bool]:
    def _check(args: dict[str, Any]) -> bool:
        raw = args.get("amount_inr", args.get("amount", 0.0))
        return float(raw) > limit

    return _check


def default_meridian_rules() -> list[PermissionRule]:
    """High-priority argument-predicate and destructive-action governance rules."""
    return [
        PermissionRule(
            rule_id="RULE_REFUND_OVER_10K_DENY",
            tool_pattern="*refund*",
            action="deny",
            reason="Refunds above ₹10,000 exceed Desk authority (VP Finance required per POL-FIN-2026).",
            predicate=_amount_gt(10000.0),
        ),
        PermissionRule(
            rule_id="RULE_REFUND_5K_TO_10K_MANAGER_ASK",
            tool_pattern="*refund*",
            action="ask",
            reason="Refunds between ₹5,000.01 and ₹10,000 require Operations Manager approval (POL-FIN-2026).",
            predicate=_amount_gt(5000.0),
        ),
        PermissionRule(
            rule_id="RULE_CANCEL_ORDER_ASK",
            tool_pattern="*cancel_order*",
            action="ask",
            reason="Order cancellation mutates customer fulfillment state and requires human confirmation.",
        ),
        PermissionRule(
            rule_id="RULE_DELETE_ORDER_ASK",
            tool_pattern="*delete*order*",
            action="ask",
            reason="Permanent order deletion/cleanup is destructive and requires admin approval.",
        ),
        PermissionRule(
            rule_id="RULE_CLEANUP_ORDERS_ASK",
            tool_pattern="*cleanup*order*",
            action="ask",
            reason="Bulk order cleanup is destructive and requires admin approval.",
        ),
    ]


@dataclass
class PermissionEngine:
    """Evaluates per-tool and per-argument permissions under read-only, ask-on-write, or auto mode."""

    mode: PermissionMode = "ask-on-write"
    rules: list[PermissionRule] = field(default_factory=default_meridian_rules)

    @staticmethod
    def _is_read_tool(tool_name: str) -> bool:
        return any(fnmatch.fnmatch(tool_name, pat) for pat in READ_TOOL_PATTERNS)

    @staticmethod
    def _is_workspace_tool(tool_name: str) -> bool:
        return tool_name in SAFE_WORKSPACE_TOOLS

    def evaluate(self, tool_name: str, arguments: dict[str, Any] | None = None) -> PermissionDecision:
        args = arguments if isinstance(arguments, dict) else {}

        if self._is_read_tool(tool_name):
            return PermissionDecision(
                action="allow",
                rule_id="MODE_READ_ALLOW",
                reason="Read-only lookup/discovery tool allowed in all modes.",
                mode=self.mode,
            )

        if self.mode == "read-only":
            if tool_name == "update_scratchpad":
                return PermissionDecision(
                    action="allow",
                    rule_id="MODE_READONLY_SCRATCHPAD",
                    reason="Ephemeral notes.md scratchpad allowed.",
                    mode=self.mode,
                )
            return PermissionDecision(
                action="deny",
                rule_id="MODE_READONLY_WRITE_DENY",
                reason=f"Tool '{tool_name}' is blocked because harness mode is 'read-only'.",
                mode=self.mode,
            )

        # Evaluate explicit governance rules & argument predicates before mode defaults
        for rule in self.rules:
            if rule.matches(tool_name, args):
                return PermissionDecision(
                    action=rule.action,
                    rule_id=rule.rule_id,
                    reason=rule.reason,
                    mode=self.mode,
                )

        if self._is_workspace_tool(tool_name):
            return PermissionDecision(
                action="allow",
                rule_id="WORKSPACE_ISOLATED_ALLOW",
                reason=f"Workspace tool '{tool_name}' operates inside isolated harness boundaries.",
                mode=self.mode,
            )

        if self.mode == "ask-on-write":
            return PermissionDecision(
                action="ask",
                rule_id="MODE_ASK_ON_WRITE",
                reason=f"Write tool '{tool_name}' requires operator confirmation in 'ask-on-write' mode.",
                mode=self.mode,
            )

        return PermissionDecision(
            action="allow",
            rule_id="MODE_AUTO_WRITE_ALLOW",
            reason=f"Standard write tool '{tool_name}' allowed in 'auto' mode.",
            mode=self.mode,
        )