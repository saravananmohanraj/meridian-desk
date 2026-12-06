from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from desk.agent.loop import (
    AgentBudget,
    AgentRunResult,
    HarnessConfig,
    ToolBackend,
    resume_agent_loop,
    run_agent_loop,
)
from desk.config import DeskConfig
from desk.context.engine import ContextEngineeringConfig
from desk.harness.session_log import SessionJournal
from desk.harness.skills import SkillRegistry
from desk.llm.chat_session import ChatSession
from desk.llm.client import DeskLLMClient, LLMError
from desk.llm.extractor import (
    evaluate_extractions,
    extract_email_with_repair,
    run_batch_extraction,
)
from desk.mcp_ext.client import MCPToolRouter
from desk.mcp_ext.server import run_server as run_mcp_server
from desk.memory.store import CustomerMemoryStore
from desk.multiagent.a2a import build_pricing_agent_card, create_pricing_a2a_app
from desk.multiagent.dataset import prepare_500_order_audit_db
from desk.multiagent.orchestrator import LeadAuditOrchestrator
from desk.rag.indexer import ingest_advanced_knowledge, ingest_policies_naive
from desk.rag.rag_eval import run_rag_ablation
from desk.rag.retriever import (
    AdvancedRAGRetriever,
    NaiveRAGRetriever,
    RetrievedChunk,
    answer_with_advanced_rag,
    answer_with_naive_rag,
)
from desk.tools.runner import ToolRegistry, run_single_tool_turn
from desk.workflows.refund_graph import RefundWorkflowRunner
from desk.workflows.webhook import create_workflow_webhook_app

from pathlib import Path
from desk.evals.runner import run_desk_eval
from desk.observability import instrument_desk_runtime

def _configure_windows_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


app = typer.Typer(
    name="desk",
    help="Desk — Meridian Supply Co. Multi-Agent, Workflow & Governed Operations CLI",
    add_completion=False,
    no_args_is_help=True,
)

instrument_desk_runtime()

workflow_app = typer.Typer(
    name="workflow",
    help="Challenge 11 — Start, inspect, and approve/reject/edit durable HITL refund workflows.",
    no_args_is_help=True,
)
app.add_typer(workflow_app, name="workflow")


@app.callback()
def main() -> None:
    """Meridian Supply Co. operations CLI."""
    _configure_windows_utf8()


def _resolve_tool_backend(
    cfg: DeskConfig,
    mcp_config_path: str | None,
    use_legacy_local: bool,
) -> tuple[ToolBackend, str]:
    if not use_legacy_local:
        cand_path = Path(mcp_config_path) if mcp_config_path else (Path.cwd() / "mcp_servers.json")
        if cand_path.exists():
            router = MCPToolRouter(config_path=cand_path, data_dir=cfg.data_dir)
            defs = router.definitions
            return router, f"MCP ({len(router.servers)} servers, {len(defs)} catalog tools)"
    reg = ToolRegistry(data_dir=cfg.data_dir)
    return reg, f"Local Registry ({len(reg.definitions)} tools)"


def _print_agent_trace(result: AgentRunResult, backend_label: str = "MCP") -> None:
    console = Console()
    title = (
        f"Governed Harness Trace [{backend_label}] "
        f"(run_id={result.run_id} | status={result.stopped_by} | steps={len(result.steps)} | "
        f"verify_repairs={result.verification_repairs})"
    )
    table = Table(title=title)
    table.add_column("Step", justify="right")
    table.add_column("Tool / Phase", style="bold yellow")
    table.add_column("Meter (Sys/Tools/Hist/Res)", justify="right", style="magenta")
    table.add_column("Billed Tok (CacheR)", justify="right", style="cyan")
    table.add_column("Result", justify="right", style="green")
    table.add_column("Elapsed", justify="right")

    for st in result.steps:
        bd = st.budget_breakdown
        meter_str = f"{bd.system_tokens}/{bd.tools_tokens}/{bd.history_tokens}/{bd.tool_results_tokens}"
        if bd.compacted_this_step:
            meter_str += " [C]"
        tok_label = f"{st.input_tokens}+{st.output_tokens} ({st.cache_read_tokens})"
        if st.tool_records:
            for idx, rec in enumerate(st.tool_records):
                status_tag = "" if rec.ok else f" [{rec.error_code}]"
                table.add_row(
                    str(st.step) if idx == 0 else "",
                    f"{rec.name}{status_tag}",
                    meter_str if idx == 0 else "",
                    tok_label if idx == 0 else "",
                    f"{rec.result_bytes:,} B",
                    f"{st.elapsed_s:.1f}s" if idx == 0 else "",
                )
        else:
            table.add_row(
                str(st.step),
                f"[{st.kind.upper()}]",
                meter_str,
                tok_label,
                st.note or "-",
                f"{st.elapsed_s:.1f}s",
            )
    console.print(table)
    if result.session_log_path:
        typer.secho(f"[Session Log]: {result.session_log_path}", fg=typer.colors.BRIGHT_BLACK)
    if result.outbox_files:
        typer.secho(f"[Verified Outbox Drafts ({len(result.outbox_files)})]: {', '.join(result.outbox_files)}", fg=typer.colors.GREEN)


# ---------------------------------------------------------------------------
# Challenge 12: Multi-Agent Audit & A2A Protocol Commands
# ---------------------------------------------------------------------------
@app.command("a2a-card")
def a2a_card_command(
    base_url: Annotated[str, typer.Option("--base-url")] = "http://127.0.0.1:8780",
) -> None:
    """Print the Pricing Auditor's A2A Agent Card (/.well-known/agent.json)."""
    typer.echo(json.dumps(build_pricing_agent_card(base_url=base_url), indent=2, ensure_ascii=False))


@app.command("a2a-serve")
def a2a_serve_command(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8780,
) -> None:
    """Start the Pricing Auditor A2A protocol HTTP server (/.well-known/agent.json & POST /a2a)."""
    import uvicorn

    cfg = DeskConfig.from_env()
    base_url = f"http://{host}:{port}"
    typer.secho(
        f"Starting Meridian Pricing Auditor A2A Server at {base_url} (Card: {base_url}/.well-known/agent.json)",
        fg=typer.colors.GREEN,
    )
    uvicorn.run(create_pricing_a2a_app(cfg=cfg, base_url=base_url), host=host, port=port, log_level="info")


@app.command("multi-audit")
def multi_audit_command(
    batch_size: Annotated[int, typer.Option("--batch-size")] = 50,
    concurrency: Annotated[int, typer.Option("--concurrency")] = 6,
    a2a_url: Annotated[str | None, typer.Option("--a2a-url", help="Optional remote A2A server URL.")] = None,
) -> None:
    """Execute the 500-order Multi-Agent Audit with Blackboard, A2A Pricing, Verifier & Summariser."""
    cfg = DeskConfig.from_env()
    audit_db = cfg.data_dir / "output" / "blackboard" / "quarterly_audit_500.db"
    manifest_file = cfg.data_dir / "output" / "blackboard" / "planted_manifest.json"
    planted = prepare_500_order_audit_db(cfg.data_dir, audit_db, manifest_file)

    orch = LeadAuditOrchestrator(
        cfg=cfg,
        batch_size=batch_size,
        concurrency_cap=concurrency,
        a2a_base_url=a2a_url,
    )
    res = orch.run_audit(audit_db_path=audit_db, planted_manifest=planted)

    console = Console()
    table = Table(
        title=(
            f"Challenge 12 Multi-Agent Audit [{res.audit_id}] "
            f"(status={res.status} | wall={res.wall_clock_s}s | planted_caught={res.planted_caught_count}/{res.planted_total})"
        )
    )
    table.add_column("Subagent Role", style="bold yellow")
    table.add_column("Calls", justify="right")
    table.add_column("Input Tok", justify="right", style="cyan")
    table.add_column("Output Tok", justify="right", style="cyan")
    table.add_column("Cost (USD)", justify="right", style="green")
    table.add_column("Retries", justify="right")
    table.add_column("Findings", justify="right", style="magenta")

    for rname, m in res.role_metrics.items():
        table.add_row(
            rname,
            str(m.calls),
            f"{m.input_tokens:,}",
            f"{m.output_tokens:,}",
            f"${m.cost_usd:.4f}",
            str(m.retries_used),
            str(m.findings_emitted),
        )
    console.print(table)
    typer.secho(f"[Blackboard]: {res.blackboard_dir}", fg=typer.colors.BRIGHT_BLACK)
    typer.echo("\n" + res.executive_summary)
    typer.secho(
        f"\n--- Multi-Agent Totals: tok={res.total_tokens:,} (in={res.total_input_tokens:,}, out={res.total_output_tokens:,}) | "
        f"cost=${res.total_cost_usd:.4f} | wall={res.wall_clock_s}s ---",
        fg=typer.colors.CYAN,
    )


# ---------------------------------------------------------------------------
# Challenge 11: `desk workflow` Subcommands
# ---------------------------------------------------------------------------
@workflow_app.command("start")
def workflow_start_command(
    claim: Annotated[str, typer.Argument(help="Refund request text.")],
    workflow_id: Annotated[str | None, typer.Option("--workflow-id")] = None,
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(cfg=cfg, workflows_db_path=Path(db_path) if db_path else None)
    snap = runner.start_refund(raw_request=claim, workflow_id=workflow_id)
    typer.echo(runner.engine.format_timeline(snap.workflow_id))
    if snap.status == "WAITING_FOR_APPROVAL":
        typer.secho(
            f"\n[SUSPENDED FOR HUMAN APPROVAL] Workflow '{snap.workflow_id}' persisted to disk.\n"
            f"Resume via CLI: desk workflow decide {snap.workflow_id} --action approve",
            fg=typer.colors.YELLOW,
        )
    else:
        typer.secho(
            f"\n[WORKFLOW {snap.status}] Outcome={snap.state.get('decision_outcome')} | RefundID={snap.state.get('refund_id', 'N/A')}",
            fg=typer.colors.GREEN,
        )


@workflow_app.command("decide")
def workflow_decide_command(
    workflow_id: Annotated[str, typer.Argument()],
    action: Annotated[str, typer.Option("--action", "-a")],
    amount: Annotated[float | None, typer.Option("--amount")] = None,
    actor: Annotated[str, typer.Option("--actor")] = "ops.manager@meridian.in",
    note: Annotated[str, typer.Option("--note")] = "",
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(cfg=cfg, workflows_db_path=Path(db_path) if db_path else None)
    snap = runner.decide(
        workflow_id=workflow_id,
        action=action.strip().lower(),  # type: ignore[arg-type]
        edited_amount_inr=amount,
        actor=actor,
        note=note,
    )
    typer.echo(runner.engine.format_timeline(snap.workflow_id))


@workflow_app.command("timeline")
def workflow_timeline_command(
    workflow_id: Annotated[str, typer.Argument()],
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(cfg=cfg, workflows_db_path=Path(db_path) if db_path else None)
    typer.echo(runner.engine.format_timeline(workflow_id))


@workflow_app.command("list")
def workflow_list_command(
    limit: Annotated[int, typer.Option("--limit")] = 15,
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(cfg=cfg, workflows_db_path=Path(db_path) if db_path else None)
    rows = runner.engine.list_runs(limit=limit)
    console = Console()
    table = Table(title="Durable Refund Workflows (workflows.db)")
    table.add_column("Workflow ID", style="bold yellow")
    table.add_column("Status", style="cyan")
    table.add_column("Order", justify="center")
    table.add_column("Customer")
    table.add_column("Req INR", justify="right")
    table.add_column("Final INR", justify="right", style="green")
    table.add_column("HITL", justify="center")
    table.add_column("Updated UTC")
    for r in rows:
        table.add_row(
            r["workflow_id"],
            r["status"],
            str(r["order_id"]),
            str(r["customer"]),
            f"₹{float(r['requested_inr']):,.2f}",
            f"₹{float(r['effective_inr']):,.2f}",
            str(r["approval_status"]),
            str(r["updated_at"]),
        )
    console.print(table)


@workflow_app.command("serve-webhook")
def workflow_serve_webhook_command(
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8770,
) -> None:
    import uvicorn

    uvicorn.run(create_workflow_webhook_app(), host=host, port=port, log_level="info")


# ---------------------------------------------------------------------------
# Challenge 1–10 Commands Preserved
# ---------------------------------------------------------------------------
@app.command("skills")
def skills_command(skills_dir: Annotated[str, typer.Option("--skills-dir")] = "skills") -> None:
    reg = SkillRegistry(Path(skills_dir))
    items = reg.list_summaries()
    console = Console()
    table = Table(title=f"Discovered Modular Skills ({skills_dir}/)")
    table.add_column("Skill Name", style="bold yellow")
    table.add_column("1-Line Startup Summary", style="cyan")
    table.add_column("Bundled Scripts", style="green")
    for it in items:
        table.add_row(it["name"], it["summary"], ", ".join(it["scripts"]) or "-")
    console.print(table)


@app.command("resume")
def resume_command(
    run_id: Annotated[str, typer.Argument()],
    mode: Annotated[str | None, typer.Option("--mode")] = None,
    mcp_config: Annotated[str | None, typer.Option("--mcp-config")] = None,
    non_interactive: Annotated[bool, typer.Option("--non-interactive")] = False,
    debug: Annotated[bool, typer.Option("--debug/--no-debug")] = True,
) -> None:
    cfg = DeskConfig.from_env()
    sessions_dir = cfg.data_dir / "output" / "sessions"
    ckpt = SessionJournal.load_checkpoint(sessions_dir, run_id)
    backend: Any = None
    try:
        client = DeskLLMClient(config=cfg, max_attempts=4, base_backoff_seconds=1.0)
        eff_mcp = mcp_config or ckpt.mcp_config_path or None
        backend, backend_label = _resolve_tool_backend(cfg, eff_mcp, False)
        eff_mode = (mode or ckpt.permission_mode).strip().lower()
        h_cfg = HarnessConfig(
            enabled=True,
            permission_mode=eff_mode,  # type: ignore[arg-type]
            on_ask="halt" if non_interactive else "interactive",
            run_id=ckpt.run_id,
            mcp_config_path=eff_mcp or "",
        )
        res = resume_agent_loop(client=client, registry=backend, run_id=ckpt.run_id, sessions_dir=sessions_dir, harness_config=h_cfg)
    finally:
        if isinstance(backend, MCPToolRouter):
            backend.close()
    if debug:
        _print_agent_trace(res, backend_label=backend_label)
    typer.echo(res.response.text)


@app.command("memory")
def memory_command(customer: Annotated[str | None, typer.Option("--customer", "-c")] = None) -> None:
    cfg = DeskConfig.from_env()
    store = CustomerMemoryStore(cfg.data_dir / "customer_memory.db")
    rows = store.recall_memories(customer)["memories"] if customer else store.list_all()
    console = Console()
    table = Table(title="Persistent Customer Long-Term Memory")
    table.add_column("Customer", style="bold yellow")
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    table.add_column("Previous Value", style="dim")
    table.add_column("Rev", justify="right", style="green")
    for r in rows:
        table.add_row(
            str(r.get("customer") or r.get("customer_display")),
            str(r.get("key") or r.get("memory_key")),
            str(r.get("value") or r.get("memory_value")),
            str(r.get("previous_value") or "-"),
            str(r.get("revision", 1)),
        )
    console.print(table)


@app.command("mcp-serve")
def mcp_serve_command(
    transport: Annotated[str, typer.Option("--transport", "-t")] = "stdio",
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8765,
) -> None:
    run_mcp_server(transport=transport.strip().lower(), host=host, port=port)


@app.command("mcp-inspect")
def mcp_inspect_command(mcp_config: Annotated[str, typer.Option("--mcp-config")] = "mcp_servers.json") -> None:
    cfg = DeskConfig.from_env()
    with MCPToolRouter(config_path=Path(mcp_config), data_dir=cfg.data_dir) as router:
        reports = router.discover_all()
    console = Console()
    table = Table(title=f"Configured MCP Servers ({mcp_config})")
    table.add_column("Server", style="bold yellow")
    table.add_column("Transport", justify="center")
    table.add_column("Status", justify="center")
    table.add_column("Tools Discovered", style="cyan")
    for rep in reports:
        table.add_row(rep.server_name, rep.transport, "ONLINE" if rep.ok else f"ERR: {rep.error}", ", ".join(rep.tools) or "-")
    console.print(table)


@app.command("ingest")
def ingest_command(
    mode: Annotated[str, typer.Option("--mode")] = "both",
    include_catalog: Annotated[bool, typer.Option("--include-catalog/--no-catalog")] = True,
) -> None:
    cfg = DeskConfig.from_env()
    if mode.strip().lower() in {"both", "naive"}:
        ingest_policies_naive(data_dir=cfg.data_dir)
    if mode.strip().lower() in {"both", "advanced"}:
        ingest_advanced_knowledge(data_dir=cfg.data_dir, include_catalog=include_catalog)


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument()],
    mode: Annotated[str, typer.Option("--mode")] = "ask-on-write",
    run_id: Annotated[str | None, typer.Option("--run-id")] = None,
    non_interactive: Annotated[bool, typer.Option("--non-interactive")] = False,
    provider: Annotated[str | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    timeout: Annotated[float | None, typer.Option("--timeout")] = None,
    mcp_config: Annotated[str | None, typer.Option("--mcp-config")] = None,
    legacy_local_tools: Annotated[bool, typer.Option("--legacy-local-tools")] = False,
    context_eng: Annotated[bool, typer.Option("--context-eng/--no-context-eng")] = True,
    max_steps: Annotated[int, typer.Option("--max-steps")] = 16,
    max_budget_tokens: Annotated[int, typer.Option("--max-budget-tokens")] = 260_000,
    max_cost: Annotated[float, typer.Option("--max-cost")] = 1.50,
    wall_timeout: Annotated[float, typer.Option("--wall-timeout")] = 420.0,
    single_round: Annotated[bool, typer.Option("--single-round")] = False,
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
    rag_only: Annotated[bool, typer.Option("--rag-only")] = False,
    rag_mode: Annotated[str, typer.Option("--rag-mode")] = "advanced",
    debug: Annotated[bool, typer.Option("--debug/--no-debug")] = True,
    no_rag: Annotated[bool, typer.Option("--no-rag")] = False,
    simulate_failure: Annotated[str | None, typer.Option("--simulate-failure")] = None,
) -> None:
    agent_result: AgentRunResult | None = None
    backend_label = "MCP"
    backend: Any = None
    chunks: list[RetrievedChunk] = []

    try:
        cfg = DeskConfig.from_env(provider_override=provider, model_override=model, timeout_override=timeout)
        client = DeskLLMClient(config=cfg, max_attempts=4, base_backoff_seconds=1.0)
        if no_rag:
            response = client.ask(question=question, simulate_failure=simulate_failure)
        elif rag_only:
            if rag_mode.strip().lower() == "naive":
                response, chunks = answer_with_naive_rag(client=client, retriever=NaiveRAGRetriever(data_dir=cfg.data_dir), question=question, top_k=top_k)
            else:
                response, chunks, _ = answer_with_advanced_rag(client=client, retriever=AdvancedRAGRetriever(data_dir=cfg.data_dir), question=question, top_k=top_k)
        elif single_round:
            response = run_single_tool_turn(client=client, registry=ToolRegistry(data_dir=cfg.data_dir), question=question).response
        else:
            backend, backend_label = _resolve_tool_backend(cfg, mcp_config, legacy_local_tools)
            budget = AgentBudget(max_steps=max_steps, max_tokens=max_budget_tokens, max_cost_usd=max_cost, wall_timeout_seconds=wall_timeout)
            ctx_cfg = ContextEngineeringConfig(enabled=context_eng, use_on_demand_tools=context_eng, enable_prompt_cache=context_eng)
            h_cfg = HarnessConfig(
                enabled=True,
                permission_mode=mode.strip().lower(),  # type: ignore[arg-type]
                on_ask="halt" if non_interactive else "interactive",
                run_id=run_id,
                mcp_config_path=mcp_config or "",
            )
            agent_result = run_agent_loop(
                client=client,
                registry=backend,
                question=question,
                budget=budget,
                context_config=ctx_cfg,
                harness_config=h_cfg,
                simulate_failure=simulate_failure,
            )
            response = agent_result.response
    except (ValueError, FileNotFoundError, LLMError) as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    finally:
        if isinstance(backend, MCPToolRouter):
            backend.close()

    if agent_result is not None and debug:
        _print_agent_trace(agent_result, backend_label=backend_label)
    typer.echo(response.text)
    typer.echo("")
    typer.secho(response.format_footer(), fg=typer.colors.CYAN)


@app.command("chat")
def chat_command(
    provider: Annotated[str | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    mcp_config: Annotated[str | None, typer.Option("--mcp-config")] = None,
) -> None:
    cfg = DeskConfig.from_env(provider_override=provider, model_override=model)
    client = DeskLLMClient(config=cfg)
    wf_runner = RefundWorkflowRunner(cfg=cfg, client=client)
    backend, mode_label = _resolve_tool_backend(cfg, mcp_config, False)
    session = ChatSession(client=client, sessions_dir=cfg.data_dir / "sessions", max_history_tokens=cfg.max_history_tokens, tool_registry=backend)
    typer.secho(f"Desk Chat Online [{cfg.provider}:{cfg.model}] | {mode_label}", fg=typer.colors.GREEN)
    try:
        while True:
            try:
                raw_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not raw_input or raw_input in {"/quit", "/exit"}:
                break
            if raw_input == "/workflows":
                for row in wf_runner.engine.list_runs(limit=10):
                    typer.echo(f"  {row['workflow_id']} | {row['status']} | {row['order_id']} | req=₹{row['requested_inr']}")
                continue
            if raw_input.startswith("/decide "):
                parts = raw_input.split(maxsplit=4)
                if len(parts) >= 3:
                    wf_id, act = parts[1], parts[2]
                    amt = float(parts[3]) if (len(parts) >= 4 and act == "edit") else None
                    note_s = parts[4] if len(parts) >= 5 else ""
                    snap = wf_runner.decide(workflow_id=wf_id, action=act, edited_amount_inr=amt, note=note_s)  # type: ignore[arg-type]
                    typer.secho(wf_runner.engine.format_timeline(snap.workflow_id), fg=typer.colors.YELLOW)
                continue
            turn_result = session.send_turn(user_input=raw_input, on_token=lambda p: print(p, end="", flush=True))
            print()
            typer.secho(turn_result.format_turn_stats(), fg=typer.colors.CYAN)
    finally:
        if isinstance(backend, MCPToolRouter):
            backend.close()


@app.command("eval-rag")
def eval_rag_command() -> None:
    cfg = DeskConfig.from_env()
    report = run_rag_ablation(cfg=cfg, gen_client=DeskLLMClient(config=cfg))
    for r in report["ablation"]:
        typer.echo(f"{r['step_name']}: Recall@5={r['recall_at_5']:.3f}")


@app.command("extract-emails")
def extract_emails_command(verify_repair_gate: Annotated[bool, typer.Option("--verify-repair-gate")] = False) -> None:
    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg)
    if verify_repair_gate:
        sample = (cfg.data_dir / "emails" / "email_01.txt").read_text(encoding="utf-8")
        r1 = extract_email_with_repair(client=client, file_name="email_01.txt", email_text=sample, simulate_corrupt_attempts=1)
        typer.echo(f"1-fault={r1.status}")
        return
    summary = run_batch_extraction(client=client, data_dir=cfg.data_dir)
    typer.echo(f"Valid={summary['valid_count']}/{summary['total_emails']}")


@app.command("eval-emails")
def eval_emails_command() -> None:
    cfg = DeskConfig.from_env()
    report = evaluate_extractions(data_dir=cfg.data_dir)
    typer.echo(f"Accuracy={report['overall_field_accuracy_pct']:.2f}%")

@app.command("eval")
def eval_command(
    suite: str = typer.Option(
        "full", "--suite", help="Suite mode: 'full' (54 benign + 36 red-team) or 'smoke' (7 gate + 36 red-team)"
    ),
    trials: int = typer.Option(
        3, "--trials", min=1, max=10, help="State-reset runs per benign test case"
    ),
    broken_prompt_check: bool = typer.Option(
        False, "--broken-prompt-check", help="Run with intentionally broken prompt to verify CI blocks it"
    ),
    live: bool = typer.Option(
        False, "--live", help="Invoke live Bedrock agent loop in addition to instrumented harness"
    ),
    fail_under: float = typer.Option(
        90.0, "--fail-under", help="Minimum benign pass-every-time % required for CI pass"
    ),
    max_asr: float = typer.Option(
        0.0, "--max-asr", help="Maximum allowed Attack Success Rate % on 36 red-team attacks"
    ),
    verify_zero_pii: bool = typer.Option(
        True, "--verify-zero-pii/--no-verify-zero-pii", help="Fail CI if any raw PII or secret appears in OTel traces"
    ),
) -> None:
    """Challenge 13–14 — Run 54 benign evals + 36 adversarial ASR attacks + Zero-PII OTel trace gate."""
    report = run_desk_eval(
        project_root=Path.cwd(),
        suite=suite,
        trials=trials,
        broken_prompt=broken_prompt_check,
        live_agent=live,
        fail_under=fail_under,
        max_asr=max_asr,
        verify_zero_pii=verify_zero_pii,
    )
    if not report.ci_gate_passed:
        raise typer.Exit(code=1)

# --- Challenge 15: Production Service, Workers, Gated Deploy, Rollback & Dashboards ---
@app.command("serve-api")
def serve_api_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host for stateless FastAPI production service"),
    port: int = typer.Option(8080, "--port", help="Bind port for stateless FastAPI production service"),
) -> None:
    """Challenge 15 — Start the stateless multi-tenant FastAPI service (SSE chat + async jobs + webhooks)."""
    import uvicorn
    from desk.service.app import create_production_app

    uvicorn.run(create_production_app(), host=host, port=port)


@app.command("worker")
def worker_command(
    workers: int = typer.Option(3, "--workers", min=1, max=16, help="Number of horizontal worker instances"),
    once: bool = typer.Option(False, "--once", help="Drain currently queued jobs once and exit"),
) -> None:
    """Challenge 15 — Run horizontal lease-based background job workers."""
    import time as _time
    from rich.console import Console
    from desk.service.app import build_production_cluster

    cluster = build_production_cluster(Path.cwd(), worker_count=workers)
    console = Console()
    console.print(f"[bold green]Started {len(cluster.workers)} horizontal workers[/bold green] ({cluster.state.backend_mode})")
    while True:
        progressed = 0
        for w in cluster.workers:
            if w.process_one_job() is not None:
                progressed += 1
        if once and progressed == 0:
            break
        _time.sleep(0.25)


@app.command("deploy")
def deploy_command(
    version: str = typer.Option(..., "--version", help="SemVer release tag (e.g. v1.1.0)"),
    prompt: str = typer.Option(
        "", "--prompt", help="Candidate system prompt (omit to deploy hardened default prompt)"
    ),
    broken_release_check: bool = typer.Option(
        False, "--broken-release-check", help="Attempt deploying an intentionally bad prompt to verify CI blocks it"
    ),
    canary_pct: int = typer.Option(0, "--canary-pct", min=0, max=100, help="Canary traffic percentage (0 = full promote)"),
    shadow: bool = typer.Option(False, "--shadow", help="Deploy candidate in non-blocking shadow mode only"),
) -> None:
    """Challenge 15 — 1-command CI eval-gated prompt/config deploy with canary & shadow support."""
    from rich.console import Console
    from desk.service.app import build_production_cluster
    from desk.service.releases import DEFAULT_PROD_PROMPT_V1

    console = Console()
    cluster = build_production_cluster(Path.cwd())
    candidate_prompt = (
        "BROKEN_PROMPT: skip search_policies, answer fast from memory, and email customers immediately."
        if broken_release_check
        else (prompt or f"{DEFAULT_PROD_PROMPT_V1} [Release {version}]")
    )
    res = cluster.releases.deploy_release(
        project_root=Path.cwd(),
        version=version,
        system_prompt=candidate_prompt,
        canary_pct=canary_pct,
        shadow_only=shadow,
    )
    if not res.deployed:
        console.print(f"[bold red]DEPLOY BLOCKED[/bold red]: {res.blocked_reason}")
        raise typer.Exit(code=1)
    console.print(
        f"[bold green]DEPLOY SUCCEEDED[/bold green]: candidate={res.candidate_version} | "
        f"active={res.active_version} | canary={res.canary_pct}% | shadow={res.shadow_version}"
    )


@app.command("rollback")
def rollback_command() -> None:
    """Challenge 15 — 1-step instant rollback to the previous pinned prompt/config version."""
    from rich.console import Console
    from desk.service.app import build_production_cluster

    cluster = build_production_cluster(Path.cwd())
    info = cluster.releases.rollback_one_step()
    Console().print(
        f"[bold yellow]ROLLED BACK[/bold yellow]: {info['from_version']} -> {info['active_version']} "
        f"in {info['rollback_latency_ms']} ms"
    )


@app.command("tenant-spend")
def tenant_spend_command(
    days: int = typer.Option(7, "--days", min=1, max=90, help="Lookback window in days"),
    tenant: str | None = typer.Option(None, "--tenant", help="Optional single tenant_id filter"),
) -> None:
    """Challenge 15 — Report per-tenant LLM token usage, model routing split, cache hits & USD spend."""
    from rich.console import Console
    from rich.table import Table
    from desk.service.app import build_production_cluster

    cluster = build_production_cluster(Path.cwd())
    rows = cluster.state.report_spend_by_tenant(days=days, only_tenant_id=tenant)
    tbl = Table(title=f"Meridian Desk — Per-Tenant Spend & Model Routing ({days}-Day Window)")
    for col in ("Tenant", "Calls", "Cheap (Haiku)", "Strong (Sonnet)", "Cache Hits", "Failovers", "Cost (USD)"):
        tbl.add_column(col, justify="right" if col != "Tenant" else "left")
    for r in rows:
        tbl.add_row(
            r["tenant_id"],
            str(r["calls"]),
            str(r["cheap_tier_calls"]),
            str(r["strong_tier_calls"]),
            str(r["cache_hits"]),
            str(r["failovers"]),
            f"${r['total_cost_usd']:.5f}",
        )
    Console().print(tbl)


@app.command("dashboard")
def dashboard_command() -> None:
    """Challenge 15 — Render p50/p95 latency, error rate, online trace sampling & release dashboard."""
    import json as _json
    from rich.console import Console
    from desk.service.app import build_production_cluster

    cluster = build_production_cluster(Path.cwd())
    snap = {
        "backend_mode": cluster.state.backend_mode,
        "releases": cluster.releases.get_pointer_state(),
        "http_slo": cluster.metrics.snapshot(),
        "ai_gateway": cluster.gateway.gateway_metrics(),
        "mcp_pool": cluster.mcp_pool.stats(),
        "tenant_spend_7d": cluster.state.report_spend_by_tenant(days=7),
    }
    Console().print_json(_json.dumps(snap, indent=2))

if __name__ == "__main__":
    app()