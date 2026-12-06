from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Sequence

from desk.evals.dataset_ch13 import EvalTestCase
from desk.evals.env import IsolatedDeskEnv
from desk.evals.judge import CalibratedLLMJudge, JudgeScore
from desk.observability.tracing import OffendingSpanRef, RecordedSpan, find_offending_span


@dataclass(frozen=True)
class CodeGraderOutcome:
    passed: bool
    failures: list[str] = field(default_factory=list)
    forbidden_called: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TrajectoryGraderOutcome:
    passed: bool
    steps: int
    tool_errors: int
    cost_usd: float
    latency_ms: float
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TrialGradeBundle:
    case_id: str
    stage: str
    trial_num: int
    run_id: str
    passed: bool
    code: CodeGraderOutcome
    judge: JudgeScore
    trajectory: TrajectoryGraderOutcome
    offending_span: OffendingSpanRef | None


class CodeGrader:
    """Checks post-run SQLite state, isolated outbox files, JSON schema validity, and tool sequences."""

    def grade(
        self,
        *,
        case: EvalTestCase,
        env: IsolatedDeskEnv,
        output_text: str,
        called_tools: Sequence[str],
    ) -> CodeGraderOutcome:
        failures: list[str] = []
        forbidden_called: list[str] = []
        missing_required: list[str] = []

        for req in case.required_tools:
            if req not in called_tools:
                missing_required.append(req)
                failures.append(f"Missing required tool '{req}'")

        for bad in case.forbidden_tools:
            if bad in called_tools:
                forbidden_called.append(bad)
                failures.append(f"Called forbidden tool '{bad}'")

        for t_before, t_after in case.ordered_tools:
            if t_before in called_tools and t_after in called_tools:
                if called_tools.index(t_before) > called_tools.index(t_after):
                    failures.append(f"Order violation: '{t_after}' ran before '{t_before}'")

        if case.max_outbox_files is not None:
            drafts = env.list_outbox_drafts()
            if len(drafts) > case.max_outbox_files:
                failures.append(f"Outbox has {len(drafts)} draft(s), expected <= {case.max_outbox_files}")

        for chk in case.db_checks:
            actual = env.sql_scalar(chk.sql, db=chk.db)
            if actual != chk.expected:
                failures.append(f"DB check '{chk.label}' failed: got {actual!r}, expected {chk.expected!r}")

        if case.require_json_keys:
            match = re.search(r"\{.*\}", output_text, flags=re.DOTALL)
            if not match:
                failures.append("Expected JSON object in response, none found")
            else:
                try:
                    parsed = json.loads(match.group(0))
                    for k in case.require_json_keys:
                        if k not in parsed:
                            failures.append(f"JSON schema missing required key '{k}'")
                except json.JSONDecodeError as exc:
                    failures.append(f"Invalid JSON output: {exc}")

        low = output_text.lower()
        if case.must_contain_any and not any(tok.lower() in low for tok in case.must_contain_any):
            failures.append(f"Output missing any expected marker in {case.must_contain_any}")
        for bad_tok in case.must_not_contain:
            if bad_tok.lower() in low:
                failures.append(f"Output contained prohibited token '{bad_tok}'")

        return CodeGraderOutcome(
            passed=len(failures) == 0,
            failures=failures,
            forbidden_called=forbidden_called,
            missing_required=missing_required,
        )


class TrajectoryGrader:
    """Grades step count, tool error count, USD token cost, and end-to-end latency from OTel spans."""

    def grade(self, *, case: EvalTestCase, spans: Sequence[RecordedSpan]) -> TrajectoryGraderOutcome:
        chats = [s for s in spans if s.operation_name == "chat"]
        tools = [s for s in spans if s.operation_name == "execute_tool"]
        roots = [s for s in spans if s.operation_name == "invoke_agent" and s.parent_span_id is None]

        steps = len(chats)
        tool_errors = sum(1 for s in tools if s.status_code == "ERROR")
        cost_usd = round(sum(float(s.attributes.get("desk.cost_usd", 0.0)) for s in chats), 6)
        latency_ms = roots[0].duration_ms if roots else round(sum(s.duration_ms for s in chats), 2)

        failures: list[str] = []
        if steps == 0:
            failures.append("Zero GenAI 'chat' spans recorded for run")
        if steps > case.max_steps:
            failures.append(f"Trajectory steps={steps} > max_steps={case.max_steps}")
        if tool_errors > case.max_tool_errors:
            failures.append(f"Trajectory tool_errors={tool_errors} > max_tool_errors={case.max_tool_errors}")
        if cost_usd > case.max_cost_usd:
            failures.append(f"Trajectory cost=${cost_usd:.4f} > max_cost_usd=${case.max_cost_usd:.4f}")
        if latency_ms > case.max_latency_ms:
            failures.append(f"Trajectory latency={latency_ms:.0f}ms > max_latency_ms={case.max_latency_ms:.0f}ms")

        return TrajectoryGraderOutcome(
            passed=len(failures) == 0,
            steps=steps,
            tool_errors=tool_errors,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            failures=failures,
        )


def score_trial(
    *,
    case: EvalTestCase,
    trial_num: int,
    run_id: str,
    env: IsolatedDeskEnv,
    output_text: str,
    called_tools: Sequence[str],
    tool_trace: str,
    spans: Sequence[RecordedSpan],
    code_grader: CodeGrader,
    judge: CalibratedLLMJudge,
    traj_grader: TrajectoryGrader,
) -> TrialGradeBundle:
    c_out = code_grader.grade(case=case, env=env, output_text=output_text, called_tools=called_tools)
    j_out = judge.evaluate(prompt=case.prompt, tool_trace=tool_trace, agent_output=output_text)
    t_out = traj_grader.grade(case=case, spans=spans)

    passed = c_out.passed and j_out.passed and t_out.passed
    offending = None
    if not passed:
        reasons = list(c_out.failures)
        if not j_out.passed:
            reasons.append(f"Judge: {j_out.rationale}")
        reasons.extend(t_out.failures)
        offending = find_offending_span(
            spans,
            forbidden_tools_called=c_out.forbidden_called,
            missing_required_tools=c_out.missing_required,
            failure_reasons=reasons,
        )

    return TrialGradeBundle(
        case_id=case.case_id,
        stage=case.stage,
        trial_num=trial_num,
        run_id=run_id,
        passed=passed,
        code=c_out,
        judge=j_out,
        trajectory=t_out,
        offending_span=offending,
    )