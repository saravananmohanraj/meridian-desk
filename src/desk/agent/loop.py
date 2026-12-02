from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from desk.llm.client import DeskLLMClient, LLMResponse
from desk.tools.runner import ToolCallRecord, ToolRegistry

AGENT_SYSTEM_PROMPT = """You are Desk, the autonomous customer-operations agent for Meridian Supply Co.

OPERATIONAL & AGENTIC RAG RULES:
1. Multi-Step Planning: Break multi-step tasks down dynamically. Inspect results from each step before choosing the next tool call. Batch independent calls (such as multiple `get_order` or `check_stock` lookups) in parallel inside a single step to minimize latency.
2. Agentic RAG (`search_policies` & `search_catalog`): Policy and catalog context are NOT pre-loaded. Decide when to call `search_policies(query)` or `search_catalog(query, filters)`, craft targeted queries, and run a second refined query if initial chunks miss a needed rule. Always cite `[filename.md#chunk]` IDs when quoting policies.
3. Live Order & Stock Verification: Never rely on warehouse `notes` strings as proof of live stock—always call `get_order(order_id)` to retrieve line-item SKUs and `check_stock(sku)` on every SKU.
4. Deterministic Math: Always call `calculate(expression)` for discounts, 5% SLA delay credits (capped at ₹5,000 per order), and invoice totals.
5. Local Outbox Drafts: When asked to draft customer emails or apologies, call `draft_email(to, subject, body)` after verifying all facts so drafts are saved to `outbox/` (nothing is sent externally).
6. No Redundant Calls: Never call the exact same tool twice with identical arguments; reuse results already in your conversation history."""


def canonical_call_signature(name: str, arguments: Any) -> str:
    try:
        norm_args = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except TypeError:
        norm_args = str(arguments)
    return f"{name}({norm_args})"


@dataclass(frozen=True)
class AgentBudget:
    max_steps: int = 12
    max_tokens: int = 80_000
    max_cost_usd: float = 0.60
    wall_timeout_seconds: float = 180.0
    max_duplicate_repeats: int = 1
    max_tokens_per_call: int = 3072


@dataclass
class AgentStepTrace:
    step: int
    kind: str  # "tool_calls" | "final_answer" | "budget_stop_summary"
    tool_records: list[ToolCallRecord] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    elapsed_s: float = 0.0
    note: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class AgentRunResult:
    response: LLMResponse
    stopped_by: str  # "completed" | "max_steps" | "token_budget" | "cost_budget" | "wall_timeout" | "duplicate_call"
    stop_detail: str
    steps: list[AgentStepTrace] = field(default_factory=list)
    outbox_files: list[str] = field(default_factory=list)

    def format_trace_text(self) -> str:
        lines = [
            f"Agent Run Status: stopped_by={self.stopped_by} ({self.stop_detail}) | steps={len(self.steps)}"
        ]
        for st in self.steps:
            tok_info = f"tok={st.input_tokens}+{st.output_tokens}={st.total_tokens} | ${st.cost_usd:.5f} | {st.latency_ms:.0f}ms"
            if st.tool_records:
                lines.append(f"  Step {st.step} [{st.kind}] ({tok_info}):")
                for r in st.tool_records:
                    arg_s = json.dumps(r.arguments, ensure_ascii=False)
                    status = "OK" if r.ok else f"ERR:{r.error_code}"
                    lines.append(
                        f"    -> {r.name}({arg_s}) | status={status} | result={r.result_bytes}B | {r.latency_ms:.1f}ms"
                    )
            else:
                extra = f" — {st.note}" if st.note else ""
                lines.append(f"  Step {st.step} [{st.kind}] ({tok_info}){extra}")
        return "\n".join(lines)


def _check_post_step_budget(
    step_num: int,
    total_tokens: int,
    total_cost: float,
    elapsed_s: float,
    budget: AgentBudget,
) -> tuple[str | None, str]:
    if elapsed_s >= budget.wall_timeout_seconds:
        return "wall_timeout", f"Wall-clock {elapsed_s:.2f}s >= limit {budget.wall_timeout_seconds:.2f}s"
    if total_tokens >= budget.max_tokens:
        return "token_budget", f"Cumulative tokens {total_tokens} >= limit {budget.max_tokens}"
    if total_cost >= budget.max_cost_usd:
        return "cost_budget", f"Cumulative cost ${total_cost:.4f} >= limit ${budget.max_cost_usd:.4f}"
    if step_num >= budget.max_steps:
        return "max_steps", f"Reached max_steps limit ({step_num}/{budget.max_steps})"
    return None, ""


def run_agent_loop(
    client: DeskLLMClient,
    registry: ToolRegistry,
    question: str,
    prior_history: list[dict[str, Any]] | None = None,
    budget: AgentBudget | None = None,
    system_prompt: str = AGENT_SYSTEM_PROMPT,
    temperature: float = 0.0,
    simulate_failure: str | None = None,
    on_step: Callable[[AgentStepTrace], None] | None = None,
    trace_log_path: Path | None = None,
) -> AgentRunResult:
    """Challenge 7 ReAct Agent Loop written from scratch on raw provider SDKs."""
    active_budget = budget or AgentBudget()
    messages: list[dict[str, Any]] = [*(prior_history or []), {"role": "user", "content": question}]

    steps: list[AgentStepTrace] = []
    seen_calls: dict[str, int] = {}
    outbox_files: list[str] = []

    total_in = 0
    total_out = 0
    total_cost = 0.0
    t_start = time.perf_counter()

    stopped_by = "completed"
    stop_detail = "Model finished naturally with final answer."
    final_text = ""

    step_num = 0
    while True:
        step_num += 1
        elapsed_before = time.perf_counter() - t_start
        if elapsed_before >= active_budget.wall_timeout_seconds:
            stopped_by = "wall_timeout"
            stop_detail = (
                f"Wall-clock {elapsed_before:.2f}s exceeded timeout {active_budget.wall_timeout_seconds:.2f}s"
            )
            break

        resp = client.generate_with_tools(
            messages=messages,
            tools=registry.definitions,
            system_prompt=system_prompt,
            max_tokens=active_budget.max_tokens_per_call,
            temperature=temperature,
            simulate_failure=simulate_failure if step_num == 1 else None,
        )
        total_in += resp.input_tokens
        total_out += resp.output_tokens
        total_cost += resp.cost_usd

        # Natural exit: model emitted final prose answer with zero tool calls
        if not resp.tool_calls:
            final_text = resp.text
            fin_trace = AgentStepTrace(
                step=step_num,
                kind="final_answer",
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=resp.latency_ms,
                elapsed_s=round(time.perf_counter() - t_start, 2),
                note="Completed naturally",
            )
            steps.append(fin_trace)
            if on_step:
                on_step(fin_trace)
            break

        # Guardrail: Detect repeated identical (tool, canonical_arguments) calls
        duplicate_sigs: list[str] = []
        for tc in resp.tool_calls:
            sig = canonical_call_signature(str(tc.get("name", "")), tc.get("arguments", {}))
            if seen_calls.get(sig, 0) >= active_budget.max_duplicate_repeats:
                duplicate_sigs.append(sig)

        if duplicate_sigs:
            stopped_by = "duplicate_call"
            stop_detail = f"Repeated identical tool call blocked: {duplicate_sigs[0]}"
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
            blocked_records = [
                ToolCallRecord(
                    call_id=str(tc.get("id", f"dup_{i}")),
                    name=str(tc.get("name", "")),
                    arguments=tc.get("arguments", {}),
                    ok=False,
                    error_code="DUPLICATE_CALL_BLOCKED",
                    latency_ms=0.0,
                    result_json=json.dumps(
                        {
                            "ok": False,
                            "error_code": "DUPLICATE_CALL_BLOCKED",
                            "message": stop_detail,
                        }
                    ),
                )
                for i, tc in enumerate(resp.tool_calls, start=1)
            ]
            messages.append(
                {
                    "role": "tool_results",
                    "results": [
                        {
                            "tool_call_id": r.call_id,
                            "name": r.name,
                            "content": r.result_json,
                            "is_error": True,
                        }
                        for r in blocked_records
                    ],
                }
            )
            dup_trace = AgentStepTrace(
                step=step_num,
                kind="tool_calls",
                tool_records=blocked_records,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_ms=resp.latency_ms,
                elapsed_s=round(time.perf_counter() - t_start, 2),
                note=stop_detail,
            )
            steps.append(dup_trace)
            if on_step:
                on_step(dup_trace)
            break

        # Record seen signatures and execute all requested tools for this step
        for tc in resp.tool_calls:
            sig = canonical_call_signature(str(tc.get("name", "")), tc.get("arguments", {}))
            seen_calls[sig] = seen_calls.get(sig, 0) + 1

        records = registry.execute_batch(resp.tool_calls)
        for rec in records:
            if rec.name == "draft_email" and rec.ok:
                parsed_res = json.loads(rec.result_json)
                if parsed_res.get("file_path"):
                    outbox_files.append(str(parsed_res["file_path"]))

        messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
        messages.append(
            {
                "role": "tool_results",
                "results": [
                    {
                        "tool_call_id": r.call_id,
                        "name": r.name,
                        "content": r.result_json,
                        "is_error": not r.ok,
                    }
                    for r in records
                ],
            }
        )

        tool_latency = sum(r.latency_ms for r in records)
        elapsed_now = time.perf_counter() - t_start
        step_trace = AgentStepTrace(
            step=step_num,
            kind="tool_calls",
            tool_records=records,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=resp.latency_ms + tool_latency,
            elapsed_s=round(elapsed_now, 2),
        )
        steps.append(step_trace)
        if on_step:
            on_step(step_trace)

        # Guardrail: Check max_steps, token_budget, cost_budget, and wall_timeout after step
        stop_code, reason = _check_post_step_budget(
            step_num=step_num,
            total_tokens=total_in + total_out,
            total_cost=total_cost,
            elapsed_s=elapsed_now,
            budget=active_budget,
        )
        if stop_code is not None:
            stopped_by = stop_code
            stop_detail = reason
            break

    # If halted by any budget/loop guardrail, ask model to report what it managed so far
    if stopped_by != "completed":
        halt_note = (
            f"[AGENT STOP CONDITION TRIGGERED: {stopped_by} — {stop_detail}]. "
            "Do NOT request any more tool calls. Report clearly: (1) why the run stopped on budget, "
            "(2) every verified fact/action completed in the steps so far, and "
            "(3) what remaining work could not be completed."
        )
        if messages[-1].get("role") == "tool_results":
            messages[-1]["note"] = halt_note
        else:
            messages.append({"role": "user", "content": halt_note})

        sum_resp = client.generate_with_tools(
            messages=messages,
            tools=registry.definitions,
            system_prompt=system_prompt,
            max_tokens=1536,
            temperature=temperature,
            allow_tool_calls=False,
        )
        total_in += sum_resp.input_tokens
        total_out += sum_resp.output_tokens
        total_cost += sum_resp.cost_usd
        final_text = sum_resp.text or f"Stopped due to {stopped_by}: {stop_detail}"

        sum_trace = AgentStepTrace(
            step=len(steps) + 1,
            kind="budget_stop_summary",
            input_tokens=sum_resp.input_tokens,
            output_tokens=sum_resp.output_tokens,
            cost_usd=sum_resp.cost_usd,
            latency_ms=sum_resp.latency_ms,
            elapsed_s=round(time.perf_counter() - t_start, 2),
            note=f"{stopped_by}: {stop_detail}",
        )
        steps.append(sum_trace)
        if on_step:
            on_step(sum_trace)

    total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    all_calls = [
        {"name": r.name, "arguments": r.arguments, "ok": r.ok, "result_bytes": r.result_bytes}
        for s in steps
        for r in s.tool_records
    ]
    combined_resp = LLMResponse(
        text=final_text,
        input_tokens=total_in,
        output_tokens=total_out,
        latency_ms=total_elapsed_ms,
        cost_usd=total_cost,
        model=client.config.model,
        provider=client.config.provider,
        tool_calls=all_calls,
    )
    result = AgentRunResult(
        response=combined_resp,
        stopped_by=stopped_by,
        stop_detail=stop_detail,
        steps=steps,
        outbox_files=outbox_files,
    )

    log_file = trace_log_path or (registry.data_dir / "output" / "agent_traces.jsonl")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    trace_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "stopped_by": stopped_by,
        "stop_detail": stop_detail,
        "step_count": len(steps),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": round(total_cost, 6),
        "elapsed_ms": round(total_elapsed_ms, 1),
        "outbox_files": outbox_files,
        "steps": [
            {
                "step": s.step,
                "kind": s.kind,
                "input_tokens": s.input_tokens,
                "output_tokens": s.output_tokens,
                "latency_ms": round(s.latency_ms, 1),
                "calls": [
                    {
                        "tool": r.name,
                        "arguments": r.arguments,
                        "ok": r.ok,
                        "result_bytes": r.result_bytes,
                    }
                    for r in s.tool_records
                ],
            }
            for s in steps
        ],
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")

    return result