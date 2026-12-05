from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from desk.llm.client import DeskLLMClient, estimate_token_count

ID_EXTRACT_RE = re.compile(
    r"\b(?:MS-\d{5}|MS-[A-Z]{3}-\d{4}|POL-[A-Z]{3}-\d{4}|TIER-\d+|UN\d{4})\b"
)


def compose_startup_prompt(
    agents_md_path: Path | None,
    skill_registry: Any | None,
    fallback_prompt: str,
) -> str:
    """Assemble lean startup system prompt from AGENTS.md + 1-line skill summaries."""
    base = fallback_prompt
    if agents_md_path is not None and agents_md_path.is_file():
        base = agents_md_path.read_text(encoding="utf-8").strip()
    if skill_registry is not None:
        return f"{base}\n\n{skill_registry.render_startup_index()}"
    return base


@dataclass
class StepTokenBreakdown:
    system_tokens: int = 0
    tools_tokens: int = 0
    history_tokens: int = 0
    tool_results_tokens: int = 0
    active_tool_count: int = 0
    compacted_this_step: bool = False
    spilled_files_this_step: int = 0

    @property
    def total_estimated_input(self) -> int:
        return self.system_tokens + self.tools_tokens + self.history_tokens + self.tool_results_tokens


@dataclass(frozen=True)
class ContextEngineeringConfig:
    enabled: bool = True
    use_on_demand_tools: bool = True
    enable_prompt_cache: bool = True
    max_inline_tool_chars: int = 1200
    preview_list_items: int = 4
    compaction_trigger_tokens: int = 4200
    max_uncompacted_steps: int = 8
    keep_recent_steps: int = 2
    use_llm_compaction: bool = False
    max_active_loaded_tools: int = 12


class ContextBudgetMeter:
    @staticmethod
    def measure(
        system_prompt: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> StepTokenBreakdown:
        sys_tok = estimate_token_count(system_prompt)
        tools_tok = estimate_token_count(json.dumps(tools, ensure_ascii=False)) if tools else 0

        hist_tok = 0
        res_tok = 0
        for msg in messages:
            role = msg.get("role")
            if role == "tool_results":
                for r in msg.get("results", []):
                    res_tok += 6 + estimate_token_count(str(r.get("content", "")))
                if msg.get("note"):
                    hist_tok += estimate_token_count(str(msg["note"]))
            elif role == "assistant" and msg.get("tool_calls"):
                if msg.get("content"):
                    hist_tok += estimate_token_count(str(msg["content"]))
                hist_tok += estimate_token_count(json.dumps(msg["tool_calls"], ensure_ascii=False))
            else:
                hist_tok += 4 + estimate_token_count(str(msg.get("content", "")))

        return StepTokenBreakdown(
            system_tokens=sys_tok,
            tools_tokens=tools_tok,
            history_tokens=hist_tok,
            tool_results_tokens=res_tok,
            active_tool_count=len(tools),
        )


class ToolResultHygiene:
    def __init__(self, artifacts_dir: Path, max_inline_chars: int = 1200, preview_items: int = 4) -> None:
        self.artifacts_dir = artifacts_dir
        self.max_inline_chars = max_inline_chars
        self.preview_items = preview_items
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def sanitize(self, step: int, tool_name: str, call_id: str, raw_json: str) -> tuple[str, str | None]:
        if len(raw_json) <= self.max_inline_chars:
            return raw_json, None

        safe_call = re.sub(r"[^a-zA-Z0-9_-]", "_", call_id)[:24]
        safe_tool = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_name)[:28]
        artifact_id = f"step{step:02d}_{safe_tool}_{safe_call}.json"
        artifact_path = self.artifacts_dir / artifact_id
        artifact_path.write_text(raw_json, encoding="utf-8")

        compact_summary = self._summarize_json_payload(raw_json, artifact_id, str(artifact_path))
        return json.dumps(compact_summary, ensure_ascii=False), artifact_id

    def _summarize_json_payload(self, raw_json: str, artifact_id: str, artifact_path: str) -> dict[str, Any]:
        try:
            data = json.loads(raw_json)
        except Exception:
            return {
                "ok": True,
                "spilled_to_disk": True,
                "artifact_id": artifact_id,
                "file_handle": artifact_path,
                "total_chars": len(raw_json),
                "preview": raw_json[: self.max_inline_chars - 250] + "...",
            }

        if not isinstance(data, dict):
            return {
                "ok": True,
                "spilled_to_disk": True,
                "artifact_id": artifact_id,
                "file_handle": artifact_path,
                "preview": data[: self.preview_items] if isinstance(data, list) else str(data)[:500],
            }

        summary: dict[str, Any] = {
            "ok": data.get("ok", True),
            "spilled_to_disk": True,
            "artifact_id": artifact_id,
            "file_handle": artifact_path,
            "original_bytes": len(raw_json.encode("utf-8")),
        }

        list_key: str | None = None
        for k, v in data.items():
            if isinstance(v, list) and list_key is None:
                list_key = k
            elif not isinstance(v, (list, dict)):
                summary[k] = v
            elif isinstance(v, dict):
                summary[k] = v

        if list_key is not None:
            items = data[list_key]
            total_len = len(items)
            head_items = []
            for entry in items[: self.preview_items]:
                if isinstance(entry, dict):
                    trimmed = {
                        ek: (ev[:220] + "..." if isinstance(ev, str) and len(ev) > 220 else ev)
                        for ek, ev in entry.items()
                    }
                    head_items.append(trimmed)
                else:
                    head_items.append(entry)
            summary["list_field"] = list_key
            summary["total_items"] = total_len
            summary["showing_range"] = f"0..{min(self.preview_items, total_len) - 1} of {total_len}"
            summary[f"{list_key}_preview"] = head_items
            summary["pagination_hint"] = (
                f"Call read_spilled_result(artifact_id='{artifact_id}', offset={self.preview_items}, limit=10) to page further."
            )
        else:
            summary["preview"] = raw_json[:600] + "..."
        return summary

    def read_spilled_page(self, artifact_id: str, offset: int = 0, limit: int = 10) -> dict[str, Any]:
        clean_id = (artifact_id or "").strip()
        safe_name = Path(clean_id).name if clean_id else ""
        target = (self.artifacts_dir / safe_name) if safe_name else None

        if not safe_name or target is None or not target.is_file():
            recent = sorted(p.name for p in self.artifacts_dir.glob("*.json"))[-8:]
            return {
                "ok": False,
                "error_code": "ARTIFACT_NOT_FOUND",
                "message": f"Artifact '{artifact_id}' missing. Available: {recent}",
            }

        raw = target.read_text(encoding="utf-8")
        capped_limit = min(max(1, limit), 25)
        start = max(0, offset)

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    if isinstance(v, list):
                        slice_items = v[start : start + capped_limit]
                        return {
                            "ok": True,
                            "artifact_id": safe_name,
                            "field": k,
                            "offset": start,
                            "limit": capped_limit,
                            "total_items": len(v),
                            "has_more": (start + capped_limit) < len(v),
                            "items": slice_items,
                        }
        except Exception:
            pass

        char_start = start * 400
        chunk = raw[char_start : char_start + capped_limit * 400]
        return {
            "ok": True,
            "artifact_id": safe_name,
            "char_offset": char_start,
            "has_more": (char_start + len(chunk)) < len(raw),
            "content_slice": chunk,
        }


class ScratchpadManager:
    def __init__(self, notes_path: Path) -> None:
        self.notes_path = notes_path
        self.notes_path.parent.mkdir(parents=True, exist_ok=True)

    def initialize_for_run(self, goal_prompt: str) -> None:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        content = (
            f"# Desk Run Scratchpad (notes.md)\n"
            f"_Initialized: {now_iso}_\n\n"
            f"## Pinned Goal & Step-1 Constraints\n"
            f"{goal_prompt.strip()}\n\n"
            f"## Active Cursor Progress\n"
            f"- Not started.\n\n"
            f"## Verified Ledger Findings\n"
            f"- Scanning in progress.\n\n"
            f"## Working Notes & Tallies\n"
            f"- Run initialized.\n"
        )
        self.notes_path.write_text(content, encoding="utf-8")

    def restore_text(self, text: str) -> None:
        if text.strip():
            self.notes_path.write_text(text, encoding="utf-8")

    def read(self) -> str:
        if not self.notes_path.exists():
            return ""
        return self.notes_path.read_text(encoding="utf-8").strip()

    def _split_sections(self) -> tuple[str, str, list[str], list[str]]:
        existing = self.read()
        prog_m = "## Active Cursor Progress"
        find_m = "## Verified Ledger Findings"
        notes_m = "## Working Notes & Tallies"

        if prog_m in existing and find_m in existing and notes_m in existing:
            head, r1 = existing.split(prog_m, 1)
            prog_txt, r2 = r1.split(find_m, 1)
            find_txt, notes_txt = r2.split(notes_m, 1)
            findings = [
                ln.strip()
                for ln in find_txt.strip().splitlines()
                if ln.strip() and "Scanning in progress." not in ln and "None recorded yet." not in ln
            ]
            notes = [ln.strip() for ln in notes_txt.strip().splitlines() if ln.strip()]
            return head.rstrip(), prog_txt.strip(), findings, notes

        return existing.rstrip(), "- Active", [], ["- Run initialized."]

    def _write_sections(self, head: str, prog_line: str, findings: list[str], notes: list[str]) -> str:
        while len(notes) > 1 and len("\n".join(notes)) > 450:
            notes.pop(0)
        find_body = "\n".join(findings) if findings else "- None recorded yet."
        notes_body = "\n".join(notes) if notes else "- None."
        updated = (
            f"{head}\n\n"
            f"## Active Cursor Progress\n{prog_line}\n\n"
            f"## Verified Ledger Findings\n{find_body}\n\n"
            f"## Working Notes & Tallies\n{notes_body}\n"
        )
        self.notes_path.write_text(updated, encoding="utf-8")
        return updated

    def update(self, note: str, mode: str = "append") -> dict[str, Any]:
        clean_note = " ".join(note.strip().split())[:220]
        if not clean_note:
            return {"ok": False, "error_code": "EMPTY_NOTE", "message": "Scratchpad note cannot be empty."}
        head, prog_line, findings, notes = self._split_sections()
        if mode.strip().lower() == "replace_notes":
            notes = [f"- {clean_note}"]
        else:
            notes.append(f"- {clean_note}")
        updated = self._write_sections(head, prog_line, findings, notes)
        return {"ok": True, "notes_path": str(self.notes_path), "chars": len(updated), "status": "scratchpad_updated"}

    def set_progress_line(self, progress_text: str, append_finding: str | None = None) -> None:
        head, _, findings, notes = self._split_sections()
        if append_finding:
            clean_f = " ".join(append_finding.strip().split())[:220]
            entry = f"- {clean_f}"
            if entry not in findings:
                findings.append(entry)
        self._write_sections(head, f"- {progress_text.strip()[:220]}", findings, notes)


@dataclass
class RollingCompactionState:
    compaction_count: int = 0
    purged_step_count: int = 0
    decisions_and_actions: list[str] = field(default_factory=list)
    verified_ids: set[str] = field(default_factory=set)
    spilled_artifacts: list[str] = field(default_factory=list)
    last_cursor: str = ""
    open_items: str = "Continue executing remaining workflow steps until objective is complete."


class HistoryCompactor:
    def __init__(self, scratchpad: ScratchpadManager, client: DeskLLMClient | None = None) -> None:
        self.scratchpad = scratchpad
        self.client = client
        self.state = RollingCompactionState()

    def compact(
        self,
        original_goal: str,
        messages: list[dict[str, Any]],
        keep_recent_steps: int = 2,
        use_llm: bool = False,
    ) -> tuple[list[dict[str, Any]], str]:
        tail_msg_count = max(2, keep_recent_steps * 2)
        if len(messages) <= 1 + tail_msg_count:
            return messages, ""

        cut_idx = len(messages) - tail_msg_count
        while cut_idx > 1 and messages[cut_idx].get("role") != "assistant":
            cut_idx -= 1
        if cut_idx <= 1:
            return messages, ""

        evicted = messages[1:cut_idx]
        recent_tail = messages[cut_idx:]

        step_summaries: list[str] = []
        for m in evicted:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    tname = str(tc.get("name", ""))
                    targs = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                    targs_clean = re.sub(r"CUR_\d+_[0-9a-f]+", "<scanned_page>", targs[:90])
                    step_summaries.append(f"{tname}({targs_clean})")
                    for match in ID_EXTRACT_RE.findall(targs):
                        self.state.verified_ids.add(match)
            elif role == "tool_results":
                for r in m.get("results", []):
                    raw_c = str(r.get("content", ""))
                    for match in ID_EXTRACT_RE.findall(raw_c):
                        self.state.verified_ids.add(match)
                    try:
                        parsed = json.loads(raw_c)
                        if isinstance(parsed, dict) and parsed.get("artifact_id"):
                            aid = str(parsed["artifact_id"])
                            if aid not in self.state.spilled_artifacts:
                                self.state.spilled_artifacts.append(aid)
                    except Exception:
                        pass

        self.state.compaction_count += 1
        self.state.purged_step_count += len(evicted) // 2

        if use_llm and self.client is not None and step_summaries:
            digest_prompt = (
                f"Original Goal:\n{original_goal}\n\n"
                f"Newly evicted tool actions:\n" + "\n".join(step_summaries[-16:]) + "\n\n"
                "Summarize completed decisions, key counts/IDs, and remaining open items in 4 bullet lines."
            )
            resp = self.client.ask(
                question=digest_prompt,
                system_prompt="Produce an ultra-compact factual state summary preserving exact IDs, counts, and open items.",
                max_tokens=240,
            )
            self.state.decisions_and_actions.append(resp.text.strip())
        elif step_summaries:
            condensed = "; ".join(step_summaries[-6:])
            self.state.decisions_and_actions.append(
                f"Compaction #{self.state.compaction_count}: completed {len(evicted) // 2} steps ({condensed[:240]})"
            )

        if len(self.state.decisions_and_actions) > 4:
            self.state.decisions_and_actions = self.state.decisions_and_actions[-4:]

        reread_notes = self.scratchpad.read()
        sorted_ids = sorted(self.state.verified_ids)
        ids_display = ", ".join(sorted_ids[-15:])
        decisions_block = "\n".join(f"- {d[:180]}" for d in self.state.decisions_and_actions)

        compacted_header = (
            f"=== RE-READ SCRATCHPAD (notes.md) POST-COMPACTION #{self.state.compaction_count} ===\n"
            f"{reread_notes}\n\n"
            f"=== COMPACTED WORKSPACE SUMMARY (Purged Steps: {self.state.purged_step_count}) ===\n"
            f"Recent Completed Steps:\n{decisions_block}\n"
            f"Recent Verified IDs: {ids_display or 'None'}\n"
            f"Latest Cursor: {self.state.last_cursor or 'N/A'}\n"
            f"Open Items: {self.state.open_items}\n"
            f"===================================================="
        )
        return [{"role": "user", "content": compacted_header}, *recent_tail], reread_notes


META_TOOL_NAMES = {
    "search_tools",
    "read_spilled_result",
    "update_scratchpad",
    "read_scratchpad",
    "load_skill",
    "run_python_sandbox",
}


class OnDemandToolManager:
    """Exposes workspace & harness meta-tools and loads MCP tool schemas only when searched."""

    def __init__(
        self,
        all_backend_defs: list[dict[str, Any]],
        hygiene: ToolResultHygiene,
        scratchpad: ScratchpadManager,
        max_active_tools: int = 12,
        skill_registry: Any | None = None,
        sandbox: Any | None = None,
    ) -> None:
        self._catalog: dict[str, dict[str, Any]] = {t["name"]: t for t in all_backend_defs}
        self._active_order: list[str] = []
        self.hygiene = hygiene
        self.scratchpad = scratchpad
        self.max_active_tools = max_active_tools
        self.skill_registry = skill_registry
        self.sandbox = sandbox

    @property
    def active_order(self) -> list[str]:
        return list(self._active_order)

    def restore_active_order(self, names: list[str]) -> None:
        self._active_order = [n for n in names if n in self._catalog]

    def meta_definitions(self) -> list[dict[str, Any]]:
        defs: list[dict[str, Any]] = [
            {
                "name": "search_tools",
                "description": (
                    f"Search Desk's catalog of {len(self._catalog)} MCP tools (orders, stock, catalog, "
                    "math, policies, email drafts, refunds, cancellations, cleanup, customer memory) "
                    "and load matching schemas into your active session."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Keywords for tools needed."},
                        "top_k": {"type": "integer", "description": "Max tools to activate (default 6)."},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_spilled_result",
                "description": "Paginate through a large tool output JSON file spilled to disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "artifact_id": {"type": "string"},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["artifact_id"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "update_scratchpad",
                "description": "Append or update running tallies, verified IDs, or pinned constraints in notes.md.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "note": {"type": "string"},
                        "mode": {"type": "string"},
                    },
                    "required": ["note"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "read_scratchpad",
                "description": "Read the current contents of notes.md working scratchpad from disk.",
                "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            },
        ]

        if self.skill_registry is not None:
            defs.append(
                {
                    "name": "load_skill",
                    "description": (
                        "Load the full SKILL.md playbook and bundled helper scripts for a modular skill "
                        "listed in your startup summary (e.g. 'delay-apology' or 'monthly-order-report')."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "skill_name": {"type": "string", "description": "Exact skill name from startup index."}
                        },
                        "required": ["skill_name"],
                        "additionalProperties": False,
                    },
                }
            )

        if self.sandbox is not None:
            defs.append(
                {
                    "name": "run_python_sandbox",
                    "description": (
                        "Execute Python data-analysis code inside a network-isolated container/sandbox mounting "
                        "ONLY a single ephemeral /workspace directory (e.g. 'catalog.csv' or skill scripts)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": {"type": "string", "description": "Standalone Python script printing results to stdout."},
                            "mount_files": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Files to copy into /workspace (e.g. ['catalog.csv']).",
                            },
                        },
                        "required": ["code"],
                        "additionalProperties": False,
                    },
                }
            )
        return defs

    def active_definitions(self, include_search_meta: bool = True) -> list[dict[str, Any]]:
        metas = self.meta_definitions()
        if not include_search_meta:
            metas = [m for m in metas if m["name"] != "search_tools"]
            return [*metas, *self._catalog.values()]
        loaded = [self._catalog[name] for name in self._active_order if name in self._catalog]
        return [*metas, *loaded]

    def activate_by_search(self, query: str, top_k: int = 6) -> dict[str, Any]:
        q_tokens = [tok for tok in re.findall(r"[a-z0-9_]+", query.lower()) if len(tok) > 1]
        scored: list[tuple[float, str]] = []
        for name, tdef in self._catalog.items():
            name_low = name.lower()
            desc_low = str(tdef.get("description", "")).lower()
            score = 0.0
            for tok in q_tokens:
                if tok in name_low:
                    score += 12.0
                elif tok[:4] in name_low and len(tok) >= 4:
                    score += 6.0
                if tok in desc_low:
                    score += 4.0
            if score > 0.0:
                scored.append((score, name))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        k = min(max(1, top_k), 8)
        chosen = [name for _, name in scored[:k]]
        for name in chosen:
            if name in self._active_order:
                self._active_order.remove(name)
            self._active_order.append(name)
        while len(self._active_order) > self.max_active_tools:
            self._active_order.pop(0)

        return {
            "ok": True,
            "query": query,
            "activated_tools": [
                {"name": n, "description": self._catalog[n].get("description", "")[:140]}
                for n in chosen
            ],
            "active_loaded_count": len(self._active_order),
            "catalog_total": len(self._catalog),
        }

    def execute_meta_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "search_tools":
            return self.activate_by_search(query=str(args.get("query", "")), top_k=int(args.get("top_k", 6) or 6))
        if name == "read_spilled_result":
            return self.hygiene.read_spilled_page(
                artifact_id=str(args.get("artifact_id", "")),
                offset=int(args.get("offset", 0) or 0),
                limit=int(args.get("limit", 10) or 10),
            )
        if name == "update_scratchpad":
            return self.scratchpad.update(note=str(args.get("note", "")), mode=str(args.get("mode", "append") or "append"))
        if name == "read_scratchpad":
            return {"ok": True, "notes_md": self.scratchpad.read()}
        if name == "load_skill" and self.skill_registry is not None:
            return self.skill_registry.load_skill(str(args.get("skill_name", "")))
        if name == "run_python_sandbox" and self.sandbox is not None:
            raw_mounts = args.get("mount_files")
            mounts = [str(x) for x in raw_mounts] if isinstance(raw_mounts, list) else ["catalog.csv"]
            res = self.sandbox.execute_python(code=str(args.get("code", "")), mount_files=mounts)
            return res.to_dict()
        return {"ok": False, "error_code": "UNKNOWN_META_TOOL", "message": f"Unknown meta tool '{name}'."}