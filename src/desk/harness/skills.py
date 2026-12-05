from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


@dataclass(frozen=True)
class SkillEntry:
    name: str
    summary: str
    folder: Path
    skill_md_path: Path
    scripts: list[str] = field(default_factory=list)


class SkillRegistry:
    """Discovers modular skills/ folders dynamically; injects 1-line summaries until triggered."""

    def __init__(self, skills_root: Path) -> None:
        self.skills_root = skills_root

    def discover(self) -> dict[str, SkillEntry]:
        entries: dict[str, SkillEntry] = {}
        if not self.skills_root.exists() or not self.skills_root.is_dir():
            return entries

        for sub in sorted(self.skills_root.iterdir()):
            if not sub.is_dir():
                continue
            md_path = sub / "SKILL.md"
            if not md_path.is_file():
                continue
            raw = md_path.read_text(encoding="utf-8").strip()
            name = sub.name
            summary = f"Workflow skill '{name}'."

            m = FRONTMATTER_RE.match(raw)
            if m:
                fm_text = m.group(1)
                for ln in fm_text.splitlines():
                    if ":" in ln:
                        k, v = ln.split(":", 1)
                        k_clean = k.strip().lower()
                        v_clean = v.strip().strip("\"'")
                        if k_clean == "name" and v_clean:
                            name = v_clean
                        elif k_clean in {"summary", "description"} and v_clean:
                            summary = v_clean
            else:
                first_para = next(
                    (ln.lstrip("# ").strip() for ln in raw.splitlines() if ln.strip()),
                    summary,
                )
                summary = first_para[:140]

            scripts_dir = sub / "scripts"
            script_files = (
                [p.name for p in sorted(scripts_dir.glob("*.py")) if p.is_file()]
                if scripts_dir.is_dir()
                else []
            )
            entries[name] = SkillEntry(
                name=name,
                summary=summary,
                folder=sub,
                skill_md_path=md_path,
                scripts=script_files,
            )
        return entries

    def list_summaries(self) -> list[dict[str, Any]]:
        discovered = self.discover()
        return [
            {"name": e.name, "summary": e.summary, "scripts": e.scripts}
            for e in discovered.values()
        ]

    def render_startup_index(self) -> str:
        discovered = self.discover()
        if not discovered:
            return "## Available Modular Skills\n- None currently installed in `skills/`."
        lines = [
            "## Available Modular Skills (1-Line Summaries — call `load_skill(skill_name)` for full playbook)"
        ]
        for entry in discovered.values():
            lines.append(f"- `{entry.name}`: {entry.summary}")
        return "\n".join(lines)

    def load_skill(self, skill_name: str) -> dict[str, Any]:
        clean = skill_name.strip().lower()
        discovered = self.discover()
        if clean not in discovered:
            return {
                "ok": False,
                "error_code": "SKILL_NOT_FOUND",
                "message": (
                    f"Skill '{skill_name}' is not installed in skills/. "
                    f"Available skills: {sorted(discovered.keys())}"
                ),
            }

        entry = discovered[clean]
        raw = entry.skill_md_path.read_text(encoding="utf-8").strip()
        m = FRONTMATTER_RE.match(raw)
        body = m.group(2).strip() if m else raw
        script_refs = [f"skill:{entry.name}/{s}" for s in entry.scripts]
        return {
            "ok": True,
            "skill_name": entry.name,
            "summary": entry.summary,
            "instructions_markdown": body,
            "bundled_scripts": script_refs,
            "sandbox_hint": (
                f"Pass {script_refs} in mount_files to run_python_sandbox if needed."
                if script_refs
                else ""
            ),
        }