"This script is for the Meridian Hackathon 2026 Challenge 1." 
"It runs three experiments to test Desk's behavior and appends the results to NOTES.md."

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 3


def run_desk_ask(prompt: str) -> tuple[str, float]:
    env = os.environ.copy()
    src_path = str(ROOT_DIR / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "desk", "ask", prompt],
        cwd=ROOT_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed_s = time.perf_counter() - t0
    combined = (proc.stdout or "").strip()
    if proc.returncode != 0:
        combined += f"\n[STDERR]: {(proc.stderr or '').strip()}"
    return combined, elapsed_s


def summarize_long_output(text: str) -> str:
    lines = text.splitlines()
    if len(lines) <= 7:
        return text
    head = "\n".join(lines[:5])
    tail = lines[-1]
    return f"{head}\n... [truncated in notes] ...\n{tail}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(" Running Challenge 1 'Break it' Experiments \n")

    print(" Statelessness test ")
    out_ravi_1, t_ravi_1 = run_desk_ask("My name is Ravi.")
    out_ravi_2, t_ravi_2 = run_desk_ask("What is my name?")

    print(" Blank-terminal latency test ")
    long_prompt = (
        "Write a detailed 500-word industrial guide for B2B plant maintenance engineers "
        "comparing brass ball valves, stainless gate valves, and cast-iron submersible sump pumps, "
        "covering pressure ratings, corrosion modes, seal materials, and inspection schedules."
    )
    out_long, t_long = run_desk_ask(long_prompt)
    long_preview = summarize_long_output(out_long)

    print(" Proprietary policy hallucination test ")
    out_policy, t_policy = run_desk_ask("What is Meridian's return window for opened items?")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_lines = [
        "## Challenge 1 — One Call (`ch01`)",
        f"_Executed: {timestamp}_",
        "",
        "### Break It 1: No Memory Between Calls (Statelessness)",
        f'- **Call 1 (`desk ask "My name is Ravi."` — {t_ravi_1:.2f}s):**',
        f"{FENCE}text",
        out_ravi_1,
        FENCE,
        f'- **Call 2 (`desk ask "What is my name?"` — {t_ravi_2:.2f}s):**',
        f"{FENCE}text",
        out_ravi_2,
        FENCE,
        "- **Finding:** Every HTTP call is stateless. Without resending message history, Call 2 has zero memory of Call 1 (fixed in Challenge 2).",
        "",
        "### Break It 2: Blank-Terminal Wait Time (No Streaming)",
        "- **Prompt:** 500-word industrial valve & pump engineering comparison.",
        f"- **Blank-terminal wait before first character appeared:** **{t_long:.2f} seconds**.",
        f"{FENCE}text",
        long_preview,
        FENCE,
        "- **Finding:** Blocking `invoke_model` / `chat.completions.create` holds output until generation completes, leaving the terminal frozen (fixed via token streaming in Challenge 2).",
        "",
        "### Break It 3: Unsourced Policy Hallucination / Guessing",
        f'- **Prompt:** `"What is Meridian\'s return window for opened items?"` ({t_policy:.2f}s)',
        f"{FENCE}text",
        out_policy,
        FENCE,
        "- **Finding:** Desk cannot read `data/policies/returns_2026.md` yet (actual policy: 30 calendar days with a 10% restocking fee, superseding the 2024 15-day / 25% rule). It either invents generic B2B terms or admits it lacks Meridian policy access (fixed via RAG in Challenges 4–5).",
        "",
        "---",
        "",
    ]
    report = "\n".join(report_lines)

    existing = NOTES_PATH.read_text(encoding="utf-8").strip() if NOTES_PATH.exists() else ""
    if not existing:
        existing = "# Meridian Desk — Engineering & Break-It Notes"

    NOTES_PATH.write_text(f"{existing}\n\n{report}", encoding="utf-8")
    print(f"\nDone! Challenge 1 findings written to {NOTES_PATH}")


if __name__ == "__main__":
    main()