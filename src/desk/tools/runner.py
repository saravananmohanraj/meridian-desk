from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from desk.llm.client import DeskLLMClient, LLMResponse
from desk.rag.retriever import AdvancedRAGRetriever
from desk.tools.definitions import TOOL_ARG_MODELS, TOOL_DEFINITIONS
from desk.tools.implementations import (
    ToolExecutionError,
    calculate,
    check_stock,
    get_order,
    list_orders,
    search_catalog,
    search_policies,
)

TOOL_SYSTEM_PROMPT = """You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B distributor of industrial supplies.

TOOL USAGE & OPERATIONAL RULES:
1. Live Order Status & History: Always call `get_order(order_id)` for specific order IDs (e.g. MS-10422) or `list_orders(customer, status)` for customer order searches. Never guess order statuses or dates.
2. Catalog & Warehouse Stock: Use `search_catalog(query, filters)` to find SKUs, specs, and unit prices, and `check_stock(sku)` to verify live warehouse inventory.
3. Deterministic Arithmetic: ALWAYS call `calculate(expression)` for any discount, subtotal, credit, or tax calculation. Never rely on mental arithmetic.
4. Policy Grounding & Citations: Always call `search_policies(query)` when answering policy questions (returns, restocking fees, bulk discount tiers, >5-day shipping delay SLAs, hazmat rules, refunds, warranties, cancellations) and cite inline `[filename.md#chunk]` IDs returned by the tool. When a policy chunk includes a `supersedes` field, state both the governing effective date and which older policy it supersedes.
5. Simultaneous Tool Calls: When a request needs two or more independent facts at once (for example, checking a policy tier AND running `calculate`, or checking stock on two known SKUs), emit multiple tool calls in the same turn.
6. Error Handling: If a tool returns `ok: false` (such as `ORDER_NOT_FOUND` or `SKU_NOT_FOUND`), report the issue clearly and politely to the user without fabricating data."""


@dataclass
class ToolCallRecord:
    call_id: str
    name: str
    arguments: Any
    ok: bool
    error_code: str | None
    latency_ms: float
    result_json: str


@dataclass
class SingleRoundOutcome:
    response: LLMResponse
    executed_calls: list[ToolCallRecord] = field(default_factory=list)
    blocked_followup_calls: list[dict[str, Any]] = field(default_factory=list)


class ToolRegistry:
    """Validates arguments, executes domain tools without crashing, and logs every call."""

    def __init__(self, data_dir: Path, log_path: Path | None = None) -> None:
        self.data_dir = data_dir
        self.log_path = log_path or (data_dir / "output" / "tool_calls.jsonl")
        self._retriever: AdvancedRAGRetriever | None = None

    @property
    def definitions(self) -> list[dict[str, Any]]:
        return TOOL_DEFINITIONS

    def _get_retriever(self) -> AdvancedRAGRetriever:
        if self._retriever is None:
            self._retriever = AdvancedRAGRetriever(data_dir=self.data_dir)
        return self._retriever

    def execute_one(self, call_id: str, name: str, raw_arguments: Any) -> ToolCallRecord:
        t0 = time.perf_counter()
        ok = False
        error_code: str | None = None

        try:
            if name not in TOOL_ARG_MODELS:
                raise ToolExecutionError(
                    "UNKNOWN_TOOL",
                    f"Tool '{name}' is not registered. Available tools: {sorted(TOOL_ARG_MODELS.keys())}",
                )

            if not isinstance(raw_arguments, dict) or "_malformed_json" in raw_arguments:
                raise ToolExecutionError(
                    "INVALID_ARGUMENTS",
                    f"Tool '{name}' arguments must be a valid JSON object, got: {raw_arguments}",
                )

            arg_model_cls = TOOL_ARG_MODELS[name]
            validated_args = arg_model_cls.model_validate(raw_arguments)
            payload = self._dispatch(name=name, validated_args=validated_args)
            ok = True

        except ValidationError as exc:
            error_code = "INVALID_ARGUMENTS"
            payload = {
                "ok": False,
                "error_code": error_code,
                "tool": name,
                "message": f"Schema validation failed for '{name}': {exc}",
            }
        except ToolExecutionError as exc:
            error_code = exc.code
            payload = {
                "ok": False,
                "error_code": error_code,
                "tool": name,
                "message": exc.message,
            }
        except Exception as exc:
            error_code = "TOOL_RUNTIME_ERROR"
            payload = {
                "ok": False,
                "error_code": error_code,
                "tool": name,
                "message": f"Unexpected runtime error in '{name}': {exc}",
            }

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result_json = json.dumps(payload, ensure_ascii=False)
        record = ToolCallRecord(
            call_id=call_id,
            name=name,
            arguments=raw_arguments,
            ok=ok,
            error_code=error_code,
            latency_ms=latency_ms,
            result_json=result_json,
        )
        self._append_audit_log(record)
        return record

    def execute_batch(self, tool_calls: list[dict[str, Any]]) -> list[ToolCallRecord]:
        return [
            self.execute_one(
                call_id=str(tc.get("id", f"call_{idx}")),
                name=str(tc.get("name", "")),
                raw_arguments=tc.get("arguments", {}),
            )
            for idx, tc in enumerate(tool_calls, start=1)
        ]

    def _dispatch(self, name: str, validated_args: Any) -> dict[str, Any]:
        if name == "get_order":
            return get_order(data_dir=self.data_dir, order_id=validated_args.order_id)
        if name == "list_orders":
            return list_orders(
                data_dir=self.data_dir,
                customer=validated_args.customer,
                status=validated_args.status,
                limit=validated_args.limit,
            )
        if name == "search_catalog":
            filt = validated_args.filters.model_dump(exclude_none=True) if validated_args.filters else None
            return search_catalog(data_dir=self.data_dir, query=validated_args.query, filters=filt)
        if name == "check_stock":
            return check_stock(data_dir=self.data_dir, sku=validated_args.sku)
        if name == "calculate":
            return calculate(expression=validated_args.expression)
        if name == "search_policies":
            return search_policies(
                data_dir=self.data_dir,
                query=validated_args.query,
                retriever=self._get_retriever(),
            )
        raise ToolExecutionError("UNKNOWN_TOOL", f"Unhandled tool '{name}'.")

    def _append_audit_log(self, record: ToolCallRecord) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "call_id": record.call_id,
            "tool": record.name,
            "arguments": record.arguments,
            "ok": record.ok,
            "error_code": record.error_code,
            "latency_ms": record.latency_ms,
            "result_bytes": len(record.result_json.encode("utf-8")),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run_single_tool_turn(
    client: DeskLLMClient,
    registry: ToolRegistry,
    question: str,
    prior_history: list[dict[str, Any]] | None = None,
    system_prompt: str = TOOL_SYSTEM_PROMPT,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    simulate_failure: str | None = None,
) -> SingleRoundOutcome:
    """Challenge 6 single round-trip: Request -> Tool Call(s) -> Validate & Run -> Final Answer."""
    messages: list[dict[str, Any]] = [*(prior_history or []), {"role": "user", "content": question}]

    # Step 1: First model call (may emit 0, 1, or multiple simultaneous tool calls)
    resp_1 = client.generate_with_tools(
        messages=messages,
        tools=registry.definitions,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        simulate_failure=simulate_failure,
    )

    if not resp_1.tool_calls:
        return SingleRoundOutcome(response=resp_1)

    # Step 2: Validate and execute all Round-1 tool calls (never crashes)
    executed_records = registry.execute_batch(resp_1.tool_calls)
    messages.append(
        {
            "role": "assistant",
            "content": resp_1.text,
            "tool_calls": resp_1.tool_calls,
        }
    )
    messages.append(
        {
            "role": "tool_results",
            "results": [
                {
                    "tool_call_id": rec.call_id,
                    "name": rec.name,
                    "content": rec.result_json,
                    "is_error": not rec.ok,
                }
                for rec in executed_records
            ],
        }
    )

    # Step 3: Return Round-1 results to the model for the final answer
    resp_2 = client.generate_with_tools(
        messages=messages,
        tools=registry.definitions,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    total_in = resp_1.input_tokens + resp_2.input_tokens
    total_out = resp_1.output_tokens + resp_2.output_tokens
    total_latency = resp_1.latency_ms + resp_2.latency_ms
    total_cost = resp_1.cost_usd + resp_2.cost_usd
    blocked_calls: list[dict[str, Any]] = []
    final_text = resp_2.text

    # If a multi-step task asks for a 2nd round of tools, block execution and force a summary of Round 1
    if resp_2.tool_calls:
        blocked_calls = list(resp_2.tool_calls)
        messages.append(
            {
                "role": "assistant",
                "content": resp_2.text,
                "tool_calls": resp_2.tool_calls,
            }
        )
        messages.append(
            {
                "role": "tool_results",
                "results": [
                    {
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "is_error": True,
                        "content": json.dumps(
                            {
                                "ok": False,
                                "error_code": "SINGLE_ROUND_LIMIT_REACHED",
                                "message": (
                                    "Challenge 6 supports only ONE round of tool execution. "
                                    "Do NOT request further tools. Summarize what Round 1 found and "
                                    "explicitly list which dependent tool steps could not be completed."
                                ),
                            }
                        ),
                    }
                    for tc in resp_2.tool_calls
                ],
            }
        )
        resp_summary = client.generate_with_tools(
            messages=messages,
            tools=registry.definitions,
            system_prompt=(
                f"{system_prompt}\n"
                "CRITICAL: Tool execution budget (1 round) is finished. Do NOT emit any tool calls; "
                "write a clear prose response summarizing Round 1 results and remaining unexecuted steps."
            ),
            max_tokens=max_tokens,
            temperature=temperature,
        )
        total_in += resp_summary.input_tokens
        total_out += resp_summary.output_tokens
        total_latency += resp_summary.latency_ms
        total_cost += resp_summary.cost_usd
        final_text = resp_summary.text or resp_2.text

    combined = LLMResponse(
        text=final_text,
        input_tokens=total_in,
        output_tokens=total_out,
        latency_ms=total_latency,
        cost_usd=total_cost,
        model=resp_1.model,
        provider=resp_1.provider,
        tool_calls=[
            {"name": r.name, "arguments": r.arguments, "ok": r.ok, "error_code": r.error_code}
            for r in executed_records
        ],
    )
    return SingleRoundOutcome(
        response=combined,
        executed_calls=executed_records,
        blocked_followup_calls=blocked_calls,
    )