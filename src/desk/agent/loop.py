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
    compose_startup_prompt,
)
from desk.harness.hooks import ApprovalCallback, AskPolicy, HarnessHooks
from desk.harness.permissions import PermissionEngine, PermissionMode
from desk.harness.sandbox import CodeSandbox
from desk.harness.session_log import CheckpointState, SessionJournal
from desk.harness.skills import SkillRegistry
from desk.llm.client import DeskLLMClient, LLMResponse

EXEMPT_DUPLICATE_META_TOOLS = {
    "search_tools",
    "read_scratchpad",
    "update_scratchpad",
    "read_spilled_result",
    "load_skill",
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


AGENT_SYSTEM_PROMPT = """You are Desk, the governed customer-operations agent for Meridian Supply Co.
Use search_tools to load domain tools on demand, load_skill when matching a listed skill, and run_python_sandbox for isolated CSV/data scripts. Cite [file.md#chunk] on policies and cite verified MS-XXXXX order IDs on every drafted customer order email."""


@dataclass
class HarnessConfig:
    enabled: bool = True
    permission_mode: PermissionMode = "ask-on-write"
    on_ask: AskPolicy = "halt"
    approval_callback: ApprovalCallback | None = None
    agents_md_path: Path | None = None
    skills_dir: Path | None = None
    enable_sandbox: bool = True
    enable_verify_before_finish: bool = True
    max_verify_repairs: int = 2
    run_id: str | None = None
    mcp_config_path: str = ""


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
    kind: str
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
    run_id: str = ""
    session_log_path: str = ""
    verification_repairs: int = 0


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
    harness_config: HarnessConfig | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    simulate_failure: str | None = None,
    on_step: Callable[[AgentStepTrace], None] | None = None,
    trace_log_path: Path | None = None,
    scratchpad_path: Path | None = None,
    resume_checkpoint: CheckpointState | None = None,
) -> AgentRunResult:
    """Challenge 10 Governed Harness + Context-Engineered Loop."""
    active_budget = budget or AgentBudget()
    ctx_cfg = context_config or ContextEngineeringConfig()
    h_cfg = harness_config or HarnessConfig(enabled=False)

    project_root = Path.cwd()
    agents_md = h_cfg.agents_md_path or (project_root / "AGENTS.md")
    skills_dir = h_cfg.skills_dir or (project_root / "skills")

    skill_reg = SkillRegistry(skills_dir) if h_cfg.enabled else None
    sandbox = (
        CodeSandbox(data_dir=registry.data_dir, skills_root=skills_dir)
        if (h_cfg.enabled and h_cfg.enable_sandbox)
        else None
    )
    perm_engine = PermissionEngine(mode=h_cfg.permission_mode if h_cfg.enabled else "auto")
    hooks = HarnessHooks(
        permission_engine=perm_engine,
        audit_log_path=registry.data_dir / "output" / "audit_log.jsonl",
        on_ask=h_cfg.on_ask if h_cfg.enabled else "defer",
        approval_callback=h_cfg.approval_callback,
    )

    effective_sys_prompt = (
        system_prompt
        if system_prompt is not None
        else (
            compose_startup_prompt(agents_md, skill_reg, AGENT_SYSTEM_PROMPT)
            if h_cfg.enabled
            else AGENT_SYSTEM_PROMPT
        )
    )

    sessions_dir = registry.data_dir / "output" / "sessions"
    journal = SessionJournal(
        sessions_dir=sessions_dir,
        run_id=(resume_checkpoint.run_id if resume_checkpoint else h_cfg.run_id),
    )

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
        skill_registry=skill_reg,
        sandbox=sandbox,
    )

    if resume_checkpoint is not None:
        question = resume_checkpoint.question
        messages = list(resume_checkpoint.messages)
        seen_calls = dict(resume_checkpoint.seen_calls)
        outbox_files = list(resume_checkpoint.outbox_files)
        tool_manager.restore_active_order(resume_checkpoint.active_tools_order)
        scratchpad.restore_text(resume_checkpoint.scratchpad_text)
        last_cursor_pending = resume_checkpoint.last_cursor_pending
        scan_completed = resume_checkpoint.scan_completed
        highest_cursor_offset = resume_checkpoint.highest_cursor_offset
        compactor.state.compaction_count = resume_checkpoint.compaction_count
        compactor.state.purged_step_count = resume_checkpoint.purged_step_count
        compactor.state.decisions_and_actions = list(resume_checkpoint.decisions_and_actions)
        compactor.state.verified_ids = set(resume_checkpoint.verified_ids)
        total_in = resume_checkpoint.total_in
        total_out = resume_checkpoint.total_out
        total_cache_read = resume_checkpoint.total_cache_read
        total_cache_write = resume_checkpoint.total_cache_write
        total_cost = resume_checkpoint.total_cost
        total_uncached_cost = resume_checkpoint.total_uncached_cost
        total_spilled = resume_checkpoint.total_spilled
        step_num = resume_checkpoint.last_step
    else:
        if ctx_cfg.enabled:
            scratchpad.initialize_for_run(question)
        messages = [*(prior_history or []), {"role": "user", "content": question}]
        seen_calls = {}
        outbox_files = []
        last_cursor_pending = None
        scan_completed = False
        highest_cursor_offset = -1
        total_in = 0
        total_out = 0
        total_cache_read = 0
        total_cache_write = 0
        total_cost = 0.0
        total_uncached_cost = 0.0
        total_spilled = 0
        step_num = 0
        if h_cfg.enabled:
            journal.record_start(
                question=question,
                permission_mode=h_cfg.permission_mode,
                mcp_config_path=h_cfg.mcp_config_path,
                context_enabled=ctx_cfg.enabled,
                use_on_demand_tools=ctx_cfg.use_on_demand_tools,
                max_steps=active_budget.max_steps,
            )

    steps: list[AgentStepTrace] = []
    steps_since_compaction = 0
    consecutive_duplicates = 0
    verify_repairs_used = 0

    t_start = time.perf_counter()
    stopped_by = "completed"
    stop_detail = "Model finished naturally with verified answer."
    final_text = ""

    while True:
        step_num += 1
        elapsed_before = time.perf_counter() - t_start
        if elapsed_before >= active_budget.wall_timeout_seconds:
            stopped_by = "wall_timeout"
            stop_detail = f"Wall-clock {elapsed_before:.2f}s exceeded timeout {active_budget.wall_timeout_seconds:.2f}s"
            break

        if ctx_cfg.enabled and ctx_cfg.use_on_demand_tools:
            active_tools = tool_manager.active_definitions(include_search_meta=True)
        elif h_cfg.enabled:
            active_tools = tool_manager.active_definitions(include_search_meta=False)
        else:
            active_tools = all_backend_defs

        compacted_now = False
        pre_breakdown = ContextBudgetMeter.measure(effective_sys_prompt, active_tools, messages)
        if ctx_cfg.enabled and (
            (pre_breakdown.history_tokens + pre_breakdown.tool_results_tokens) >= ctx_cfg.compaction_trigger_tokens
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
                pre_breakdown = ContextBudgetMeter.measure(effective_sys_prompt, active_tools, messages)
                pre_breakdown.compacted_this_step = True

        resp = client.generate_with_tools(
            messages=messages,
            tools=active_tools,
            system_prompt=effective_sys_prompt,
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
                continue

            if not resp.text.strip():
                reread_final = scratchpad.read() if ctx_cfg.enabled else ""
                synth_msgs = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Emit your complete final report now obeying all constraints.\n"
                            + (f"\n{reread_final}" if reread_final else "")
                        ),
                    },
                ]
                resp = client.generate_with_tools(
                    messages=synth_msgs,
                    tools=active_tools,
                    system_prompt=effective_sys_prompt,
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

            # Challenge 10 Mandatory Self-Verification & Verify-Before-Finish Hook
            if h_cfg.enabled and h_cfg.enable_verify_before_finish:
                vres = hooks.on_stop_verify(
                    run_id=journal.run_id,
                    final_text=resp.text,
                    outbox_files=outbox_files,
                    data_dir=registry.data_dir,
                )
                if not vres.ok and verify_repairs_used < h_cfg.max_verify_repairs:
                    verify_repairs_used += 1
                    messages.append({"role": "assistant", "content": resp.text or "(unverified draft attempt)"})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[HARNESS VERIFY-BEFORE-FINISH FAILED — DO NOT STOP YET]\n"
                                + "\n".join(f"- {iss}" for iss in vres.issues)
                                + "\nFix every verification issue above using the appropriate tools before finishing."
                            ),
                        }
                    )
                    v_trace = AgentStepTrace(
                        step=step_num,
                        kind="verify_repair",
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        cache_read_tokens=resp.cache_read_tokens,
                        cache_write_tokens=resp.cache_write_tokens,
                        cost_usd=resp.cost_usd,
                        uncached_cost_usd=resp.uncached_baseline_cost_usd,
                        latency_ms=resp.latency_ms,
                        elapsed_s=round(time.perf_counter() - t_start, 2),
                        note=f"Verify failed: {vres.issues[0][:80]}",
                        budget_breakdown=pre_breakdown,
                    )
                    steps.append(v_trace)
                    if on_step:
                        on_step(v_trace)
                    continue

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
                note="Verified & completed",
                budget_breakdown=pre_breakdown,
            )
            steps.append(fin_trace)
            if on_step:
                on_step(fin_trace)
            break

        duplicate_sigs: list[str] = []
        for tc in resp.tool_calls:
            tname = str(tc.get("name", ""))
            if tname in EXEMPT_DUPLICATE_META_TOOLS or (
                scan_completed and isinstance(tc.get("arguments"), dict) and "cursor" in tc["arguments"]
            ):
                continue
            sig = canonical_call_signature(tname, tc.get("arguments", {}))
            if seen_calls.get(sig, 0) >= active_budget.max_duplicate_repeats:
                duplicate_sigs.append(sig)

        if duplicate_sigs:
            consecutive_duplicates += 1
            if scan_completed:
                cursor_hint = " All paginated records are already scanned. Proceed to final checks and report."
            elif last_cursor_pending and not any(last_cursor_pending in s for s in seen_calls):
                cursor_hint = f" Active next_cursor is '{last_cursor_pending}' — call that next_cursor."
            else:
                cursor_hint = " Reuse prior results from history/notes.md and proceed."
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
                    result_json=json.dumps({"ok": False, "error_code": "DUPLICATE_CALL_BLOCKED", "message": dup_msg}),
                )
                for i, tc in enumerate(resp.tool_calls, start=1)
            ]
            messages.append(
                {
                    "role": "tool_results",
                    "results": [
                        {"tool_call_id": r.call_id, "name": r.name, "content": r.result_json, "is_error": True}
                        for r in blocked_records
                    ],
                }
            )
            if consecutive_duplicates >= 2:
                stopped_by = "duplicate_call"
                stop_detail = dup_msg
                break
            continue

        consecutive_duplicates = 0

        # Pre-tool permission gate + meta-tool / backend dispatch
        indexed_records: dict[int, Any] = {}
        decisions_by_idx: dict[int, Any] = {}
        backend_queue: list[tuple[int, dict[str, Any]]] = []
        permission_gate_halted = False
        permission_halt_reason = ""

        for idx, tc in enumerate(resp.tool_calls):
            tname = str(tc.get("name", ""))
            call_id = str(tc.get("id", f"call_{idx}"))
            raw_args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}

            if h_cfg.enabled:
                pre_out = hooks.pre_tool(
                    run_id=journal.run_id,
                    step=step_num,
                    call_id=call_id,
                    tool_name=tname,
                    arguments=raw_args,
                )
                decisions_by_idx[idx] = pre_out.decision
                if not pre_out.proceed:
                    indexed_records[idx] = SyntheticCallRecord(
                        call_id=call_id,
                        name=tname,
                        arguments=raw_args,
                        ok=False,
                        error_code=pre_out.error_code,
                        latency_ms=0.0,
                        result_json=pre_out.synthetic_error_json,
                    )
                    if pre_out.halt_run:
                        permission_gate_halted = True
                        permission_halt_reason = f"{tname}: {pre_out.decision.reason} [{pre_out.decision.rule_id}]"
                    continue
            else:
                decisions_by_idx[idx] = perm_engine.evaluate(tname, raw_args)

            if tname not in EXEMPT_DUPLICATE_META_TOOLS:
                sig = canonical_call_signature(tname, raw_args)
                seen_calls[sig] = seen_calls.get(sig, 0) + 1

            if (ctx_cfg.enabled or h_cfg.enabled) and tname in META_TOOL_NAMES:
                t0_m = time.perf_counter()
                try:
                    meta_out = tool_manager.execute_meta_tool(tname, raw_args)
                except Exception as exc:
                    meta_out = {"ok": False, "error_code": "META_TOOL_ERROR", "message": str(exc)}
                meta_json = json.dumps(meta_out, ensure_ascii=False)
                if tname == "read_spilled_result" and len(meta_json) > 4500:
                    meta_json = meta_json[:4400] + '... [truncated]"}'
                indexed_records[idx] = SyntheticCallRecord(
                    call_id=call_id,
                    name=tname,
                    arguments=raw_args,
                    ok=bool(meta_out.get("ok", True)),
                    error_code=None if meta_out.get("ok", True) else str(meta_out.get("error_code", "META_ERR")),
                    latency_ms=round((time.perf_counter() - t0_m) * 1000.0, 2),
                    result_json=meta_json,
                )
            elif scan_completed and "cursor" in raw_args:
                indexed_records[idx] = SyntheticCallRecord(
                    call_id=call_id,
                    name=tname,
                    arguments=raw_args,
                    ok=True,
                    error_code=None,
                    latency_ms=0.1,
                    result_json=json.dumps({"ok": True, "has_more": False, "status": "ALL_PAGES_ALREADY_SCANNED"}),
                )
            else:
                # If an earlier call in the same batch triggered a hard permission halt, block remaining writes too
                if permission_gate_halted:
                    indexed_records[idx] = SyntheticCallRecord(
                        call_id=call_id,
                        name=tname,
                        arguments=raw_args,
                        ok=False,
                        error_code="SKIPPED_ON_PERMISSION_HALT",
                        latency_ms=0.0,
                        result_json=json.dumps({"ok": False, "error_code": "SKIPPED_ON_PERMISSION_HALT"}),
                    )
                else:
                    backend_queue.append((idx, tc))

        backend_records = registry.execute_batch([tc for _, tc in backend_queue]) if backend_queue else []
        b_ptr = 0
        ordered_records: list[Any] = []
        for idx in range(len(resp.tool_calls)):
            if idx in indexed_records:
                rec = indexed_records[idx]
            else:
                rec = backend_records[b_ptr]
                b_ptr += 1
            ordered_records.append(rec)
            if h_cfg.enabled:
                hooks.post_tool(journal.run_id, step_num, rec, decisions_by_idx[idx])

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
                                "COMPLETED_ALL_PAGES (all records scanned)"
                                if scan_completed
                                else str(parsed_cur["batch_summary"])
                            )
                            finding = str(parsed_cur.get("finding_summary") or "") if parsed_cur.get("notable") else None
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
            kind="permission_gate" if permission_gate_halted else "tool_calls",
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
            note=permission_halt_reason if permission_gate_halted else ("compacted+notes_reread" if compacted_now else ""),
        )
        steps.append(step_trace)

        if h_cfg.enabled:
            journal.record_step(
                step=step_num,
                messages=messages,
                seen_calls=seen_calls,
                active_tools_order=tool_manager.active_order,
                outbox_files=outbox_files,
                scratchpad_text=scratchpad.read(),
                scan_completed=scan_completed,
                highest_cursor_offset=highest_cursor_offset,
                last_cursor_pending=last_cursor_pending,
                compaction_state=compactor.state,
                totals={
                    "total_in": total_in,
                    "total_out": total_out,
                    "total_cache_read": total_cache_read,
                    "total_cache_write": total_cache_write,
                    "total_cost": total_cost,
                    "total_uncached_cost": total_uncached_cost,
                    "total_spilled": total_spilled,
                },
            )

        if on_step:
            on_step(step_trace)

        if permission_gate_halted:
            stopped_by = "permission_gate"
            stop_detail = permission_halt_reason
            break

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
            f"[HARNESS STOP CONDITION: {stopped_by} — {stop_detail}]. "
            "Do NOT emit tool calls. Summarize clearly why execution stopped, what was verified, "
            "and what human approval or remaining action is required.\n"
            + (f"\nCurrent notes.md:\n{reread_on_stop}" if reread_on_stop else "")
        )
        if messages[-1].get("role") == "tool_results":
            messages[-1]["note"] = halt_note
        else:
            messages.append({"role": "user", "content": halt_note})

        sum_resp = client.generate_with_tools(
            messages=messages,
            tools=active_tools if ctx_cfg.enabled else all_backend_defs,
            system_prompt=effective_sys_prompt,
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
            step=step_num + 1,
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

    if h_cfg.enabled:
        journal.record_finish(stopped_by=stopped_by, stop_detail=stop_detail, final_text=final_text)

    total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    all_calls = [
        {"name": r.name, "arguments": r.arguments, "ok": r.ok, "error_code": r.error_code, "result_bytes": r.result_bytes}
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
        run_id=journal.run_id,
        session_log_path=str(journal.log_path),
        verification_repairs=verify_repairs_used,
    )

    log_file = trace_log_path or (registry.data_dir / "output" / "agent_traces.jsonl")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    trace_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": journal.run_id,
        "question": question,
        "stopped_by": stopped_by,
        "step_count": len(steps),
        "verification_repairs": verify_repairs_used,
        "compactions": compactor.state.compaction_count,
        "spilled_artifacts": total_spilled,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "cache_read_tokens": total_cache_read,
        "total_cost_usd": round(total_cost, 6),
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")

    return result


def resume_agent_loop(
    client: DeskLLMClient,
    registry: ToolBackend,
    run_id: str,
    sessions_dir: Path | None = None,
    budget: AgentBudget | None = None,
    harness_config: HarnessConfig | None = None,
    on_step: Callable[[AgentStepTrace], None] | None = None,
) -> AgentRunResult:
    """Reconstruct exact crashed/interrupted run state from JSONL journal and finish execution."""
    s_dir = sessions_dir or (registry.data_dir / "output" / "sessions")
    ckpt = SessionJournal.load_checkpoint(s_dir, run_id)
    active_budget = budget or AgentBudget(max_steps=max(ckpt.max_steps, ckpt.last_step + 12))
    ctx_cfg = ContextEngineeringConfig(
        enabled=ckpt.context_enabled,
        use_on_demand_tools=ckpt.use_on_demand_tools,
        enable_prompt_cache=ckpt.context_enabled,
    )
    h_cfg = harness_config or HarnessConfig(
        enabled=True,
        permission_mode=ckpt.permission_mode,  # type: ignore[arg-type]
        on_ask="interactive",
        run_id=ckpt.run_id,
        mcp_config_path=ckpt.mcp_config_path,
    )
    return run_agent_loop(
        client=client,
        registry=registry,
        question=ckpt.question,
        budget=active_budget,
        context_config=ctx_cfg,
        harness_config=h_cfg,
        on_step=on_step,
        resume_checkpoint=ckpt,
    )