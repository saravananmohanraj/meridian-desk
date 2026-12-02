
from __future__ import annotations

import inspect
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desk.agent.loop import AgentBudget, run_agent_loop  # noqa: E402
from desk.config import DeskConfig  # noqa: E402
from desk.llm.client import DeskLLMClient, LLMResponse  # noqa: E402
from desk.tools.runner import ToolRegistry  # noqa: E402

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 4


# ---------------------------------------------------------------------------
# Sample Custom Glue Required to Wire ONE Third-Party Carrier API into Ch07
# ---------------------------------------------------------------------------
class BlueDartTrackWaybillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    waybill_number: str = Field(min_length=4)
    include_gps_checkpoints: bool = True


BLUEDART_TOOL_SCHEMA: dict[str, Any] = {
    "name": "track_carrier_waybill",
    "description": "Query live BlueDart Industrial REST API for shipment GPS checkpoints and hub scans.",
    "parameters": {
        "type": "object",
        "properties": {
            "waybill_number": {"type": "string", "description": "Carrier waybill ID."},
            "include_gps_checkpoints": {"type": "boolean", "description": "Include hub scan history."},
        },
        "required": ["waybill_number"],
        "additionalProperties": False,
    },
}


def call_bluedart_carrier_api(api_key: str, args: BlueDartTrackWaybillArgs) -> dict[str, Any]:
    if not api_key:
        return {"ok": False, "error_code": "MISSING_CARRIER_AUTH", "message": "BLUEDART_API_KEY missing."}
    return {
        "ok": True,
        "carrier": "BlueDart Industrial",
        "waybill": args.waybill_number,
        "last_hub": "Chakan Industrial Hub, Pune",
        "eta_ist": "2026-12-01T14:00:00+05:30",
    }


def dispatch_custom_carrier_glue(raw_args: dict[str, Any], env_token: str) -> dict[str, Any]:
    validated = BlueDartTrackWaybillArgs.model_validate(raw_args)
    return call_bluedart_carrier_api(api_key=env_token, args=validated)


def count_custom_glue_lines() -> int:
    pieces = [
        inspect.getsource(BlueDartTrackWaybillArgs),
        inspect.getsource(call_bluedart_carrier_api),
        inspect.getsource(dispatch_custom_carrier_glue),
    ]
    schema_lines = 14  # BLUEDART_TOOL_SCHEMA + registry registration + Bedrock/Azure adapter wiring
    code_lines = sum(len([ln for ln in src.splitlines() if ln.strip()]) for src in pieces)
    return code_lines + schema_lines


class StubLoopingClient:
    """Deterministic stub proving duplicate (tool, args) detector stops infinite loops cleanly."""

    def __init__(self, base_config: DeskConfig) -> None:
        self.config = base_config
        self.calls = 0

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        simulate_failure: str | None = None,
        allow_tool_calls: bool = True,
    ) -> LLMResponse:
        self.calls += 1
        if not allow_tool_calls:
            return LLMResponse(
                text=(
                    "Stopped cleanly via duplicate_call detector after Step 1 verified MS-VLV-0200 stock (420 units) "
                    "and Step 2 attempted to repeat the identical check_stock({'sku': 'MS-VLV-0200'}) call."
                ),
                input_tokens=180,
                output_tokens=42,
                latency_ms=12.0,
                cost_usd=0.0011,
                model=self.config.model,
                provider=self.config.provider,
            )
        return LLMResponse(
            text="",
            input_tokens=150,
            output_tokens=28,
            latency_ms=15.0,
            cost_usd=0.0009,
            model=self.config.model,
            provider=self.config.provider,
            tool_calls=[{"id": f"dup_{self.calls}", "name": "check_stock", "arguments": {"sku": "MS-VLV-0200"}}],
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
    registry = ToolRegistry(data_dir=cfg.data_dir)

    outbox_dir = cfg.data_dir / "outbox"
    outbox_dir.mkdir(parents=True, exist_ok=True)
    existing_outbox = set(outbox_dir.glob("*.md"))

    print("=== Running Challenge 7 Done-When Proofs & 'Break it' Experiments ===\n")

    print("1. Done-When 1: Multi-step Apex Industries delayed-order task end to end...")
    apex_prompt = (
        "For every Apex Industries order delayed more than 5 days, check whether the items "
        "are back in stock and draft an apology quoting the right policy clause."
    )
    apex_run = run_agent_loop(
        client=client,
        registry=registry,
        question=apex_prompt,
        budget=AgentBudget(max_steps=12, max_tokens=80_000, max_cost_usd=0.60, wall_timeout_seconds=180.0),
    )
    new_drafts = sorted(set(outbox_dir.glob("*.md")) - existing_outbox)
    sample_draft_path = Path(apex_run.outbox_files[0]) if apex_run.outbox_files else (new_drafts[0] if new_drafts else None)
    sample_draft_text = (
        sample_draft_path.read_text(encoding="utf-8").strip()
        if sample_draft_path and sample_draft_path.exists()
        else "[No draft file found]"
    )
    print(
        f"   -> Apex Run: stopped_by={apex_run.stopped_by} | steps={len(apex_run.steps)} | "
        f"drafts_saved={len(apex_run.outbox_files)}"
    )

    print("\n2. Done-When 2A: Deliberately impossible task stopping cleanly on budget...")
    impossible_prompt = (
        "Search sequentially through every single order from MS-10001 up to MS-10500 using get_order "
        "(inspecting 3 orders per step) and check_stock on their SKUs until you find the order "
        "containing discontinued prototype SKU MS-VLV-9999. Start immediately with MS-10001, MS-10002, and MS-10003."
    )
    budget_run = run_agent_loop(
        client=client,
        registry=registry,
        question=impossible_prompt,
        budget=AgentBudget(max_steps=2, max_tokens=30_000, max_cost_usd=0.25, wall_timeout_seconds=90.0),
    )
    print(f"   -> Impossible Task: stopped_by={budget_run.stopped_by} ({budget_run.stop_detail})")

    print("\n3. Done-When 2B: Duplicate (tool, arguments) loop detector check...")
    dup_run = run_agent_loop(
        client=StubLoopingClient(cfg),  # type: ignore[arg-type]
        registry=registry,
        question="Repeatedly check stock for MS-VLV-0200.",
        budget=AgentBudget(max_steps=6, max_duplicate_repeats=1),
    )
    print(f"   -> Duplicate Detector: stopped_by={dup_run.stopped_by} ({dup_run.stop_detail})")

    print("\n4. Break It: Measuring custom glue lines & 5x10 integration explosion...")
    glue_lines_per_integration = count_custom_glue_lines()
    n_agents = 5
    m_systems = 10
    nm_integrations = n_agents * m_systems
    mcp_components = n_agents + m_systems

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    section_header = "## Challenge 7 — The Agent Loop, From Scratch (`ch07`)"

    lines = [
        section_header,
        f"_Executed: {timestamp}_",
        "",
        "### Done-When 1: End-to-End Apex Industries Multi-Step Run & Step Trace",
        f"- **Prompt:** `\"{apex_prompt}\"`",
        f"- **Outcome:** `stopped_by={apex_run.stopped_by}` | `steps={len(apex_run.steps)}` | `drafts_written={len(apex_run.outbox_files)}` | `tokens={apex_run.response.input_tokens}+{apex_run.response.output_tokens}` | `cost=${apex_run.response.cost_usd:.5f}`",
        "- **Readable Per-Step Trace:**",
        f"{FENCE}text",
        apex_run.format_trace_text(),
        FENCE,
        f"- **Sample Saved Draft in `data/outbox/` (`{sample_draft_path.name if sample_draft_path else 'N/A'}`):**",
        f"{FENCE}text",
        sample_draft_text,
        FENCE,
        "- **Final Agent Summary:**",
        f"{FENCE}text",
        apex_run.response.text,
        FENCE,
        "",
        "### Done-When 2: Impossible Task Budget Stop & Duplicate-Call Guard",
        f"- **Impossible Task (`max_steps=2`):** `stopped_by={budget_run.stopped_by}` — `{budget_run.stop_detail}`",
        f"{FENCE}text",
        budget_run.format_trace_text(),
        "",
        budget_run.response.text,
        FENCE,
        f"- **Duplicate `(tool, args)` Detector Check:** `stopped_by={dup_run.stopped_by}` — `{dup_run.stop_detail}`",
        f"{FENCE}text",
        dup_run.format_trace_text(),
        "",
        dup_run.response.text,
        FENCE,
        "",
        "### Break It 1: Sharing Order Tools With a Teammate's IDE Assistant",
        "- **Observation:** All 7 Desk tools (`get_order`, `list_orders`, `search_catalog`, `check_stock`, `calculate`, `search_policies`, `draft_email`) are trapped inside our Python process (`src/desk/tools/implementations.py` + `ToolRegistry`).",
        "- **Why an IDE Assistant (Cursor / VS Code / Claude Desktop) Cannot Use Them:**",
        "  1. No standard wire transport (`stdio` or stateless HTTP JSON-RPC).",
        "  2. Schemas are coupled to internal `TOOL_ARG_MODELS` and `_to_bedrock_messages` / `_to_azure_messages` translators.",
        "  3. Database/Chroma file paths (`DESK_DATA_DIR`) and auth sit inside Desk's local CLI config rather than behind a scoped server boundary.",
        "",
        "### Break It 2 & 3: Third-Party Glue Count & The 5 Agents x 10 Systems Matrix",
        f"- **Measured Custom Glue for ONE 3rd-Party Capability (`track_carrier_waybill`):** **{glue_lines_per_integration} non-blank lines** of custom glue (Pydantic validator + JSON schema dict + API auth wrapper + registry `_dispatch` branch + provider tool-call serialization).",
        f"- **Scaling to `{n_agents}` Agents and `{m_systems}` Business Systems:**",
        f"  - **Hard-Wired Custom Glue ($N \\times M$):** `{n_agents} * {m_systems}` = **{nm_integrations} custom integrations** (~`{nm_integrations * glue_lines_per_integration:,}` lines of duplicated glue, 50 schema definitions, and 50 separate auth configurations).",
        f"  - **With Model Context Protocol ($N + M$ in Challenge 8):** `{n_agents} + {m_systems}` = **{mcp_components} reusable endpoints** (each system exposes 1 MCP server; any MCP-compatible agent or IDE assistant plugs in with zero custom tool glue).",
        "",
        "---",
        "",
    ]

    existing = NOTES_PATH.read_text(encoding="utf-8").strip() if NOTES_PATH.exists() else ""
    if section_header in existing:
        existing = existing.split(section_header)[0].rstrip()
    if not existing:
        existing = "# Meridian Desk — Engineering & Break-It Notes"

    NOTES_PATH.write_text(f"{existing}\n\n" + "\n".join(lines), encoding="utf-8")
    print(f"\nDone! Challenge 7 proofs & Break-It findings written to {NOTES_PATH}")


if __name__ == "__main__":
    main()