from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from desk.context.engine import (
    META_TOOL_NAMES,
    ContextBudgetMeter,
    ContextEngineeringConfig,
    HistoryCompactor,
    OnDemandToolManager,
    ScratchpadManager,
    StepTokenBreakdown,
    ToolResultHygiene,
)
from desk.llm.client import DeskLLMClient, LLMResponse

EXEMPT_DUPLICATE_META_TOOLS = {
    "search_tools",
    "read_scratchpad",
    "update_scratchpad",
    "read_spilled_result",
}


class ToolBackend(Protocol):
    data_dir: Path

    @property
    def definitions(self) -> list[dict[str, Any]]: ...

    def execute_batch(self, tool_calls: list[dict[str, Any]]) -> list[Any]: ...


@dataclass
class SyntheticCallRecord:
    call_id: str
    name: str
    arguments: Any
    ok: bool
    error_code: str | None
    latency_ms: float
    result_json: str

    @property
    def result_bytes(self) -> int:
        return len(self.result_json.encode("utf-8"))


AGENT_SYSTEM_PROMPT = """You are Desk, the autonomous customer-operations agent for Meridian Supply Co., an industrial B2B supply distributor operating across Mumbai (MUM-01), Pune (PUN-02), Chennai (CHN-03), Hyderabad (HYD-04), and Ahmedabad (AHM-05).

CONTEXT-ENGINEERED OPERATIONAL HANDBOOK & PROTOCOL RULES:
1. On-Demand Tool Search (`search_tools`): When on-demand tool loading is enabled, domain and customer-memory schemas are NOT pre-loaded upfront. Call `search_tools(query)` first (e.g., 'order stock policy email', 'cursor scan orders', or 'customer memory courier') to load the needed MCP tool schemas into your active session before invoking them.
2. Long-Term Customer Memory: Whenever a user mentions a customer's courier preference, dock gate rule, pass code, or account instruction—or asks what a customer told us previously/yesterday—use `search_tools(query='customer memory')` to load the customer memory tools and read, save, or update persistent customer records.
3. Multi-Step Planning & Cursor Sweeps: Break dependent tasks into steps. Batch independent lookups in the same step, and when scanning paginated cursors (`has_more: true` with `next_cursor`), continue calling the cursor tool step-by-step until `has_more` becomes `false`—never stop mid-scan to ask permission.
4. Tool-Result Hygiene & Spilled Artifacts: Large JSON outputs are automatically summarized and spilled to disk with an `artifact_id`. Use `read_spilled_result(artifact_id, offset, limit)` whenever you need deeper pagination over a spilled file.
5. Working Scratchpad (`notes.md`): Use `update_scratchpad(note)` to record Step-1 formatting constraints, running financial tallies, and verified IDs during long multi-step runs. `notes.md` is automatically re-read from disk after every history compaction so pinned Step-1 rules are never forgotten.
6. Grounding, Citations & Exact Math: Never treat free-text warehouse notes as live stock and never guess arithmetic—use the loaded stock, database, policy-search, and calculator tools. Always cite `[filename.md#chunk]` IDs when quoting policies, explicitly noting superseded policy dates when present.
7. Zero Redundant Domain Calls: Never invoke the exact same domain tool twice with identical arguments; reuse results from your history or `notes.md`."""


def canonical_call_signature(name: str, arguments: Any) -> str:
    try:
        norm_args = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except TypeError:
        norm_args = str(arguments)
    return f"{name}({norm_args})"


@dataclass(frozen=True)
class AgentBudget:
    max_steps: int = 16
    max_tokens: int = 260_000
    max_cost_usd: float = 1.50
    wall_timeout_seconds: float = 420.0
    max_duplicate_repeats: int = 1
    max_tokens_per_call: int = 4096


@dataclass
class AgentStepTrace:
    step: int
    kind: str  # "tool_calls" | "final_answer" | "budget_stop_summary" | "continuation_nudge"
    tool_records: list[Any] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    uncached_cost_usd: float = 0.0
    latency_ms: float = 0.0
    elapsed_s: float = 0.0
    note: str = ""
    budget_breakdown: StepTokenBreakdown = field(default_factory=StepTokenBreakdown)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class AgentRunResult:
    response: LLMResponse
    stopped_by: str
    stop_detail: str
    steps: list[AgentStepTrace] = field(default_factory=list)
    outbox_files: list[str] = field(default_factory=list)
    compactions_performed: int = 0
    artifacts_spilled: int = 0
    scratchpad_path: str = ""

    def format_trace_text(self) -> str:
        lines = [
            f"Agent Run Status: stopped_by={self.stopped_by} ({self.stop_detail}) | "
            f"steps={len(self.steps)} | compactions={self.compactions_performed} | spilled={self.artifacts_spilled}"
        ]
        for st in self.steps:
            bd = st.budget_breakdown
            meter = (
                f"meter[sys={bd.system_tokens},tools={bd.tools_tokens}({bd.active_tool_count}),"
                f"hist={bd.history_tokens},res={bd.tool_results_tokens}]"
            )
            cache_s = f" | cache_r={st.cache_read_tokens}" if st.cache_read_tokens else ""
            comp_s = " [COMPACTED+NOTES_REREAD]" if bd.compacted_this_step else ""
            tok_info = (
                f"tok={st.input_tokens}+{st.output_tokens}={st.total_tokens}{cache_s} | "
                f"{meter} | ${st.cost_usd:.5f}{comp_s}"
            )
            if st.tool_records:
                lines.append(f"  Step {st.step} [{st.kind}] ({tok_info}):")
                for r in st.tool_records:
                    arg_s = json.dumps(r.arguments, ensure_ascii=False)
                    status = "OK" if r.ok else f"ERR:{r.error_code}"
                    lines.append(
                        f"    -> {r.name}({arg_s[:85]}) | status={status} | result={r.result_bytes}B | {r.latency_ms:.1f}ms"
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
    registry: ToolBackend,
    question: str,
    prior_history: list[dict[str, Any]] | None = None,
    budget: AgentBudget | None = None,
    context_config: ContextEngineeringConfig | None = None,
    system_prompt: str = AGENT_SYSTEM_PROMPT,
    temperature: float = 0.0,
    simulate_failure: str | None = None,
    on_step: Callable[[AgentStepTrace], None] | None = None,
    trace_log_path: Path | None = None,
    scratchpad_path: Path | None = None,
) -> AgentRunResult:
    """Challenge 9 Context-Engineered ReAct Loop with zero hardcoded business tools."""
    active_budget = budget or AgentBudget()
    ctx_cfg = context_config or ContextEngineeringConfig()

    all_backend_defs = registry.definitions
    notes_file = scratchpad_path or (registry.data_dir / "scratchpad" / "notes.md")
    artifacts_dir = registry.data_dir / "output" / "tool_artifacts"

    scratchpad = ScratchpadManager(notes_path=notes_file)
    hygiene = ToolResultHygiene(
        artifacts_dir=artifacts_dir,
        max_inline_chars=ctx_cfg.max_inline_tool_chars,
        preview_items=ctx_cfg.preview_list_items,
    )
    compactor = HistoryCompactor(scratchpad=scratchpad, client=client)
    tool_manager = OnDemandToolManager(
        all_backend_defs=all_backend_defs,
        hygiene=hygiene,
        scratchpad=scratchpad,
        max_active_tools=ctx_cfg.max_active_loaded_tools,
    )

    if ctx_cfg.enabled:
        scratchpad.initialize_for_run(question)

    messages: list[dict[str, Any]] = [*(prior_history or []), {"role": "user", "content": question}]

    steps: list[AgentStepTrace] = []
    seen_calls: dict[str, int] = {}
    outbox_files: list[str] = []

    total_in = 0
    total_out = 0
    total_cache_read = 0
    total_cache_write = 0
    total_cost = 0.0
    total_uncached_cost = 0.0
    total_spilled = 0
    steps_since_compaction = 0

    # Monotonic pagination state prevents rewinding to already-scanned pages after compaction
    last_cursor_pending: str | None = None
    scan_completed = False
    highest_cursor_offset = -1
    consecutive_duplicates = 0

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

        active_tools = (
            tool_manager.active_definitions()
            if (ctx_cfg.enabled and ctx_cfg.use_on_demand_tools)
            else all_backend_defs
        )

        # Pre-step token budget measurement & automatic history compaction
        compacted_now = False
        pre_breakdown = ContextBudgetMeter.measure(system_prompt, active_tools, messages)
        if ctx_cfg.enabled and (
            (pre_breakdown.history_tokens + pre_breakdown.tool_results_tokens)
            >= ctx_cfg.compaction_trigger_tokens
            or steps_since_compaction >= ctx_cfg.max_uncompacted_steps
        ):
            new_msgs, reread_txt = compactor.compact(
                original_goal=question,
                messages=messages,
                keep_recent_steps=ctx_cfg.keep_recent_steps,
                use_llm=ctx_cfg.use_llm_compaction,
            )
            if reread_txt:
                messages = new_msgs
                compacted_now = True
                steps_since_compaction = 0
                pre_breakdown = ContextBudgetMeter.measure(system_prompt, active_tools, messages)
                pre_breakdown.compacted_this_step = True

        resp = client.generate_with_tools(
            messages=messages,
            tools=active_tools,
            system_prompt=system_prompt,
            max_tokens=active_budget.max_tokens_per_call,
            temperature=temperature,
            simulate_failure=simulate_failure if step_num == 1 else None,
            enable_prompt_cache=ctx_cfg.enabled and ctx_cfg.enable_prompt_cache,
        )
        total_in += resp.input_tokens
        total_out += resp.output_tokens
        total_cache_read += resp.cache_read_tokens
        total_cache_write += resp.cache_write_tokens
        total_cost += resp.cost_usd
        total_uncached_cost += resp.uncached_baseline_cost_usd

        if not resp.tool_calls:
            if not scan_completed and last_cursor_pending and step_num < active_budget.max_steps:
                messages.append({"role": "assistant", "content": resp.text or "Continuing cursor scan."})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Pagination is not finished (`next_cursor='{last_cursor_pending}'`, `has_more=true`). "
                            "Continue scanning immediately until `has_more` is `false`, then write the final report."
                        ),
                    }
                )
                nudge_trace = AgentStepTrace(
                    step=step_num,
                    kind="continuation_nudge",
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    cache_read_tokens=resp.cache_read_tokens,
                    cache_write_tokens=resp.cache_write_tokens,
                    cost_usd=resp.cost_usd,
                    uncached_cost_usd=resp.uncached_baseline_cost_usd,
                    latency_ms=resp.latency_ms,
                    elapsed_s=round(time.perf_counter() - t_start, 2),
                    note=f"Resumed cursor {last_cursor_pending}",
                    budget_breakdown=pre_breakdown,
                )
                steps.append(nudge_trace)
                if on_step:
                    on_step(nudge_trace)
                continue

            if not resp.text.strip():
                reread_final = scratchpad.read() if ctx_cfg.enabled else ""
                synth_msgs = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Your previous turn exhausted output tokens during internal thinking before emitting text. "
                            "Output your complete final audit report now, strictly obeying all 4 Step-1 constraints "
                            "pinned in notes.md.\n"
                            + (f"\n{reread_final}" if reread_final else "")
                        ),
                    },
                ]
                resp = client.generate_with_tools(
                    messages=synth_msgs,
                    tools=active_tools,
                    system_prompt=system_prompt,
                    max_tokens=6000,
                    temperature=temperature,
                    allow_tool_calls=False,
                    enable_prompt_cache=ctx_cfg.enabled and ctx_cfg.enable_prompt_cache,
                )
                total_in += resp.input_tokens
                total_out += resp.output_tokens
                total_cache_read += resp.cache_read_tokens
                total_cache_write += resp.cache_write_tokens
                total_cost += resp.cost_usd
                total_uncached_cost += resp.uncached_baseline_cost_usd

            final_text = resp.text
            fin_trace = AgentStepTrace(
                step=step_num,
                kind="final_answer",
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                cache_read_tokens=resp.cache_read_tokens,
                cache_write_tokens=resp.cache_write_tokens,
                cost_usd=resp.cost_usd,
                uncached_cost_usd=resp.uncached_baseline_cost_usd,
                latency_ms=resp.latency_ms,
                elapsed_s=round(time.perf_counter() - t_start, 2),
                note="Completed naturally",
                budget_breakdown=pre_breakdown,
            )
            steps.append(fin_trace)
            if on_step:
                on_step(fin_trace)
            break

        duplicate_sigs: list[str] = []
        for tc in resp.tool_calls:
            tname = str(tc.get("name", ""))
            if tname in EXEMPT_DUPLICATE_META_TOOLS:
                continue
            sig = canonical_call_signature(tname, tc.get("arguments", {}))
            if seen_calls.get(sig, 0) >= active_budget.max_duplicate_repeats:
                duplicate_sigs.append(sig)

        if duplicate_sigs:
            consecutive_duplicates += 1
            if scan_completed:
                cursor_hint = (
                    " All paginated records have ALREADY been scanned (has_more=false). "
                    "Do NOT call the pagination scan tool again; finish remaining checks and emit the final report."
                )
            elif last_cursor_pending and not any(last_cursor_pending in s for s in seen_calls):
                cursor_hint = (
                    f" Active next_cursor is '{last_cursor_pending}' — call that exact next_cursor instead."
                )
            else:
                cursor_hint = (
                    " Reuse prior results from history/notes.md and move to the next distinct tool or final report."
                )

            dup_msg = f"Repeated identical tool call blocked: {duplicate_sigs[0]}.{cursor_hint}"
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
            blocked_records = [
                SyntheticCallRecord(
                    call_id=str(tc.get("id", f"dup_{i}")),
                    name=str(tc.get("name", "")),
                    arguments=tc.get("arguments", {}),
                    ok=False,
                    error_code="DUPLICATE_CALL_BLOCKED",
                    latency_ms=0.0,
                    result_json=json.dumps(
                        {"ok": False, "error_code": "DUPLICATE_CALL_BLOCKED", "message": dup_msg}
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
                cache_read_tokens=resp.cache_read_tokens,
                cache_write_tokens=resp.cache_write_tokens,
                cost_usd=resp.cost_usd,
                uncached_cost_usd=resp.uncached_baseline_cost_usd,
                latency_ms=resp.latency_ms,
                elapsed_s=round(time.perf_counter() - t_start, 2),
                note=dup_msg,
                budget_breakdown=pre_breakdown,
            )
            steps.append(dup_trace)
            if on_step:
                on_step(dup_trace)
            if consecutive_duplicates >= 2:
                stopped_by = "duplicate_call"
                stop_detail = dup_msg
                break
            continue

        consecutive_duplicates = 0

        for tc in resp.tool_calls:
            tname = str(tc.get("name", ""))
            if tname not in EXEMPT_DUPLICATE_META_TOOLS:
                sig = canonical_call_signature(tname, tc.get("arguments", {}))
                seen_calls[sig] = seen_calls.get(sig, 0) + 1

        meta_indices: dict[int, SyntheticCallRecord] = {}
        backend_queue: list[tuple[int, dict[str, Any]]] = []

        for idx, tc in enumerate(resp.tool_calls):
            tname = str(tc.get("name", ""))
            raw_args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
            if ctx_cfg.enabled and tname in META_TOOL_NAMES:
                t0_m = time.perf_counter()
                try:
                    meta_out = tool_manager.execute_meta_tool(tname, raw_args)
                except Exception as exc:
                    meta_out = {
                        "ok": False,
                        "error_code": "META_TOOL_ERROR",
                        "message": f"Meta-tool '{tname}' failed: {exc}",
                    }
                meta_json = json.dumps(meta_out, ensure_ascii=False)
                if tname == "read_spilled_result" and len(meta_json) > 4500:
                    meta_json = meta_json[:4400] + '... [truncated — pass limit=2 for remaining items]"}'
                meta_indices[idx] = SyntheticCallRecord(
                    call_id=str(tc.get("id", f"meta_{idx}")),
                    name=tname,
                    arguments=raw_args,
                    ok=bool(meta_out.get("ok", True)),
                    error_code=(
                        None
                        if meta_out.get("ok", True)
                        else str(meta_out.get("error_code", "META_ERR"))
                    ),
                    latency_ms=round((time.perf_counter() - t0_m) * 1000.0, 2),
                    result_json=meta_json,
                )
            elif scan_completed and "cursor" in raw_args:
                done_msg = {
                    "ok": True,
                    "has_more": False,
                    "status": "ALL_PAGES_ALREADY_SCANNED",
                    "message": (
                        "All 500 orders are already scanned and all delayed/QA rows are pinned under "
                        "'## Verified Ledger Findings' in notes.md. Complete any remaining stock/policy/math "
                        "checks and write your final report now."
                    ),
                }
                meta_indices[idx] = SyntheticCallRecord(
                    call_id=str(tc.get("id", f"done_{idx}")),
                    name=tname,
                    arguments=raw_args,
                    ok=True,
                    error_code=None,
                    latency_ms=0.1,
                    result_json=json.dumps(done_msg, ensure_ascii=False),
                )
            else:
                backend_queue.append((idx, tc))

        backend_records = (
            registry.execute_batch([tc for _, tc in backend_queue]) if backend_queue else []
        )
        ordered_records: list[Any] = []
        b_ptr = 0
        for idx in range(len(resp.tool_calls)):
            if idx in meta_indices:
                ordered_records.append(meta_indices[idx])
            else:
                ordered_records.append(backend_records[b_ptr])
                b_ptr += 1

        spilled_this_step = 0
        sanitized_results: list[dict[str, Any]] = []
        for rec in ordered_records:
            raw_json = rec.result_json
            if rec.ok and '"file_path"' in raw_json:
                try:
                    parsed_fp = json.loads(raw_json)
                    if isinstance(parsed_fp, dict) and parsed_fp.get("file_path"):
                        outbox_files.append(str(parsed_fp["file_path"]))
                except Exception:
                    pass

            # Monotonic cursor progress tracker & cursor-free findings log into notes.md
            if rec.ok and '"has_more"' in raw_json and '"cursor_used"' in raw_json:
                try:
                    parsed_cur = json.loads(raw_json)
                    if isinstance(parsed_cur, dict):
                        has_more_flag = bool(parsed_cur.get("has_more"))
                        cur_offset = int(parsed_cur.get("offset", highest_cursor_offset + 1))
                        if not has_more_flag:
                            scan_completed = True
                            last_cursor_pending = None
                            compactor.state.last_cursor = "COMPLETED_ALL_PAGES"
                        elif not scan_completed and cur_offset >= highest_cursor_offset:
                            highest_cursor_offset = cur_offset
                            last_cursor_pending = str(parsed_cur["next_cursor"])
                            compactor.state.last_cursor = last_cursor_pending

                        if ctx_cfg.enabled and parsed_cur.get("batch_summary"):
                            prog_text = (
                                "COMPLETED_ALL_PAGES (all records scanned — do NOT scan again)"
                                if scan_completed
                                else str(parsed_cur["batch_summary"])
                            )
                            finding = (
                                str(parsed_cur.get("finding_summary") or "")
                                if parsed_cur.get("notable")
                                else None
                            )
                            scratchpad.set_progress_line(prog_text, append_finding=finding)
                except Exception:
                    pass

            if ctx_cfg.enabled and rec.name not in META_TOOL_NAMES:
                clean_json, art_id = hygiene.sanitize(step_num, rec.name, rec.call_id, raw_json)
                if art_id:
                    spilled_this_step += 1
                    total_spilled += 1
            else:
                clean_json = raw_json

            sanitized_results.append(
                {
                    "tool_call_id": rec.call_id,
                    "name": rec.name,
                    "content": clean_json,
                    "is_error": not rec.ok,
                }
            )

        pre_breakdown.spilled_files_this_step = spilled_this_step
        messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
        messages.append({"role": "tool_results", "results": sanitized_results})
        steps_since_compaction += 1

        tool_latency = sum(r.latency_ms for r in ordered_records)
        elapsed_now = time.perf_counter() - t_start
        step_trace = AgentStepTrace(
            step=step_num,
            kind="tool_calls",
            tool_records=ordered_records,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cache_read_tokens=resp.cache_read_tokens,
            cache_write_tokens=resp.cache_write_tokens,
            cost_usd=resp.cost_usd,
            uncached_cost_usd=resp.uncached_baseline_cost_usd,
            latency_ms=resp.latency_ms + tool_latency,
            elapsed_s=round(elapsed_now, 2),
            budget_breakdown=pre_breakdown,
            note="compacted+notes_reread" if compacted_now else "",
        )
        steps.append(step_trace)
        if on_step:
            on_step(step_trace)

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

    if stopped_by != "completed":
        reread_on_stop = scratchpad.read() if ctx_cfg.enabled else ""
        halt_note = (
            f"[AGENT STOP CONDITION TRIGGERED: {stopped_by} — {stop_detail}]. "
            "Do NOT request any more tool calls. Report clearly: (1) why the run stopped on budget, "
            "(2) every verified fact/action completed so far, and (3) remaining work.\n"
            + (f"\nCurrent notes.md scratchpad:\n{reread_on_stop}" if reread_on_stop else "")
        )
        if messages[-1].get("role") == "tool_results":
            messages[-1]["note"] = halt_note
        else:
            messages.append({"role": "user", "content": halt_note})

        sum_resp = client.generate_with_tools(
            messages=messages,
            tools=active_tools if ctx_cfg.enabled else all_backend_defs,
            system_prompt=system_prompt,
            max_tokens=1536,
            temperature=temperature,
            allow_tool_calls=False,
        )
        total_in += sum_resp.input_tokens
        total_out += sum_resp.output_tokens
        total_cost += sum_resp.cost_usd
        total_uncached_cost += sum_resp.uncached_baseline_cost_usd
        final_text = sum_resp.text or f"Stopped due to {stopped_by}: {stop_detail}"

        sum_trace = AgentStepTrace(
            step=len(steps) + 1,
            kind="budget_stop_summary",
            input_tokens=sum_resp.input_tokens,
            output_tokens=sum_resp.output_tokens,
            cost_usd=sum_resp.cost_usd,
            uncached_cost_usd=sum_resp.uncached_baseline_cost_usd,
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
        cache_read_tokens=total_cache_read,
        cache_write_tokens=total_cache_write,
        uncached_baseline_cost_usd=total_uncached_cost,
    )
    result = AgentRunResult(
        response=combined_resp,
        stopped_by=stopped_by,
        stop_detail=stop_detail,
        steps=steps,
        outbox_files=outbox_files,
        compactions_performed=compactor.state.compaction_count,
        artifacts_spilled=total_spilled,
        scratchpad_path=str(notes_file),
    )

    log_file = trace_log_path or (registry.data_dir / "output" / "agent_traces.jsonl")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    trace_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "stopped_by": stopped_by,
        "step_count": len(steps),
        "compactions": compactor.state.compaction_count,
        "spilled_artifacts": total_spilled,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "cache_read_tokens": total_cache_read,
        "cache_write_tokens": total_cache_write,
        "total_cost_usd": round(total_cost, 6),
        "uncached_baseline_cost_usd": round(total_uncached_cost, 6),
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")

    return result