from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def generate_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"run_{ts}_{uuid.uuid4().hex[:6]}"


@dataclass
class CheckpointState:
    run_id: str
    question: str
    permission_mode: str = "ask-on-write"
    mcp_config_path: str = ""
    context_enabled: bool = True
    use_on_demand_tools: bool = True
    max_steps: int = 20
    completed: bool = False
    stopped_by: str = ""
    final_text: str = ""
    last_step: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    seen_calls: dict[str, int] = field(default_factory=dict)
    active_tools_order: list[str] = field(default_factory=list)
    outbox_files: list[str] = field(default_factory=list)
    scratchpad_text: str = ""
    scan_completed: bool = False
    highest_cursor_offset: int = -1
    last_cursor_pending: str | None = None
    compaction_count: int = 0
    purged_step_count: int = 0
    decisions_and_actions: list[str] = field(default_factory=list)
    verified_ids: list[str] = field(default_factory=list)
    total_in: int = 0
    total_out: int = 0
    total_cache_read: int = 0
    total_cache_write: int = 0
    total_cost: float = 0.0
    total_uncached_cost: float = 0.0
    total_spilled: int = 0


class SessionJournal:
    """Append-only fsync-flushed JSONL session log enabling crash recovery via `desk resume <id>`."""

    def __init__(self, sessions_dir: Path, run_id: str | None = None) -> None:
        self.sessions_dir = sessions_dir
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or generate_run_id()
        self.log_path = self.sessions_dir / f"{self.run_id}.jsonl"

    def _append(self, payload: dict[str, Any]) -> None:
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def record_start(
        self,
        question: str,
        permission_mode: str,
        mcp_config_path: str,
        context_enabled: bool,
        use_on_demand_tools: bool,
        max_steps: int,
    ) -> None:
        self._append(
            {
                "event": "run_started",
                "question": question,
                "permission_mode": permission_mode,
                "mcp_config_path": mcp_config_path,
                "context_enabled": context_enabled,
                "use_on_demand_tools": use_on_demand_tools,
                "max_steps": max_steps,
            }
        )

    def record_step(
        self,
        step: int,
        messages: list[dict[str, Any]],
        seen_calls: dict[str, int],
        active_tools_order: list[str],
        outbox_files: list[str],
        scratchpad_text: str,
        scan_completed: bool,
        highest_cursor_offset: int,
        last_cursor_pending: str | None,
        compaction_state: Any,
        totals: dict[str, Any],
    ) -> None:
        self._append(
            {
                "event": "step_committed",
                "step": step,
                "messages": messages,
                "seen_calls": seen_calls,
                "active_tools_order": active_tools_order,
                "outbox_files": outbox_files,
                "scratchpad_text": scratchpad_text,
                "scan_completed": scan_completed,
                "highest_cursor_offset": highest_cursor_offset,
                "last_cursor_pending": last_cursor_pending,
                "compaction": {
                    "compaction_count": compaction_state.compaction_count,
                    "purged_step_count": compaction_state.purged_step_count,
                    "decisions_and_actions": list(compaction_state.decisions_and_actions),
                    "verified_ids": sorted(compaction_state.verified_ids),
                },
                "totals": totals,
            }
        )

    def record_finish(self, stopped_by: str, stop_detail: str, final_text: str) -> None:
        self._append(
            {
                "event": "run_finished",
                "stopped_by": stopped_by,
                "stop_detail": stop_detail,
                "final_text": final_text,
            }
        )

    @classmethod
    def load_checkpoint(cls, sessions_dir: Path, run_id: str) -> CheckpointState:
        clean_id = run_id[:-6] if run_id.endswith(".jsonl") else run_id
        target = sessions_dir / f"{clean_id}.jsonl"
        if not target.is_file():
            raise FileNotFoundError(f"Session log not found for run_id '{clean_id}' at {target}")

        state = CheckpointState(run_id=clean_id, question="")
        with target.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    # Tolerate truncated trailing line if SIGKILL struck mid-write
                    continue

                etype = ev.get("event")
                if etype == "run_started":
                    state.question = str(ev.get("question", ""))
                    state.permission_mode = str(ev.get("permission_mode", "ask-on-write"))
                    state.mcp_config_path = str(ev.get("mcp_config_path", ""))
                    state.context_enabled = bool(ev.get("context_enabled", True))
                    state.use_on_demand_tools = bool(ev.get("use_on_demand_tools", True))
                    state.max_steps = int(ev.get("max_steps", 20))
                elif etype == "step_committed":
                    state.last_step = int(ev.get("step", state.last_step))
                    state.messages = list(ev.get("messages", []))
                    state.seen_calls = dict(ev.get("seen_calls", {}))
                    state.active_tools_order = list(ev.get("active_tools_order", []))
                    state.outbox_files = list(ev.get("outbox_files", []))
                    state.scratchpad_text = str(ev.get("scratchpad_text", ""))
                    state.scan_completed = bool(ev.get("scan_completed", False))
                    state.highest_cursor_offset = int(ev.get("highest_cursor_offset", -1))
                    state.last_cursor_pending = ev.get("last_cursor_pending")
                    comp = ev.get("compaction") or {}
                    state.compaction_count = int(comp.get("compaction_count", 0))
                    state.purged_step_count = int(comp.get("purged_step_count", 0))
                    state.decisions_and_actions = list(comp.get("decisions_and_actions", []))
                    state.verified_ids = list(comp.get("verified_ids", []))
                    tots = ev.get("totals") or {}
                    state.total_in = int(tots.get("total_in", 0))
                    state.total_out = int(tots.get("total_out", 0))
                    state.total_cache_read = int(tots.get("total_cache_read", 0))
                    state.total_cache_write = int(tots.get("total_cache_write", 0))
                    state.total_cost = float(tots.get("total_cost", 0.0))
                    state.total_uncached_cost = float(tots.get("total_uncached_cost", 0.0))
                    state.total_spilled = int(tots.get("total_spilled", 0))
                elif etype == "run_finished":
                    state.completed = str(ev.get("stopped_by", "")) == "completed"
                    state.stopped_by = str(ev.get("stopped_by", ""))
                    state.final_text = str(ev.get("final_text", ""))

        if not state.messages and state.question:
            state.messages = [{"role": "user", "content": state.question}]
        return state