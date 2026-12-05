from __future__ import annotations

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


def _configure_windows_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


app = typer.Typer(
    name="desk",
    help="Desk — Meridian Supply Co. Governed Agent & Durable Workflow CLI",
    add_completion=False,
    no_args_is_help=True,
)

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
# Challenge 11: `desk workflow` Subcommands
# ---------------------------------------------------------------------------
@workflow_app.command("start")
def workflow_start_command(
    claim: Annotated[str, typer.Argument(help="Refund request text (order ID, amount in INR, reason, email).")],
    workflow_id: Annotated[str | None, typer.Option("--workflow-id", help="Optional explicit workflow_id.")] = None,
    db_path: Annotated[str | None, typer.Option("--db-path", help="Custom SQLite path for workflows.db.")] = None,
) -> None:
    """Start a durable refund state-graph workflow (suspends non-blockingly if human approval is needed)."""
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(
        cfg=cfg,
        workflows_db_path=Path(db_path) if db_path else None,
    )
    snap = runner.start_refund(raw_request=claim, workflow_id=workflow_id)
    typer.echo(runner.engine.format_timeline(snap.workflow_id))
    if snap.status == "WAITING_FOR_APPROVAL":
        typer.secho(
            f"\n[SUSPENDED FOR HUMAN APPROVAL] Workflow '{snap.workflow_id}' persisted to disk and worker exited cleanly.\n"
            f"Resume via CLI: desk workflow decide {snap.workflow_id} --action approve\n"
            f"Or edit amount: desk workflow decide {snap.workflow_id} --action edit --amount 4500 --note \"Adjusted\"",
            fg=typer.colors.YELLOW,
        )
    else:
        typer.secho(
            f"\n[WORKFLOW {snap.status}] Outcome={snap.state.get('decision_outcome')} | "
            f"RefundID={snap.state.get('refund_id', 'N/A')} | Outbox={snap.state.get('outbox_file', 'N/A')}",
            fg=typer.colors.GREEN,
        )


@workflow_app.command("decide")
def workflow_decide_command(
    workflow_id: Annotated[str, typer.Argument(help="Suspended workflow_id to resume.")],
    action: Annotated[str, typer.Option("--action", "-a", help="Decision: approve | reject | edit.")],
    amount: Annotated[float | None, typer.Option("--amount", help="Edited refund amount in INR (when --action edit).")] = None,
    actor: Annotated[str, typer.Option("--actor", help="Approving manager identity.")] = "ops.manager@meridian.in",
    note: Annotated[str, typer.Option("--note", help="Approval/rejection/edit note.")] = "",
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    """Resume a suspended HITL refund workflow with approve, reject, or edit amount."""
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(
        cfg=cfg,
        workflows_db_path=Path(db_path) if db_path else None,
    )
    snap = runner.decide(
        workflow_id=workflow_id,
        action=action.strip().lower(),  # type: ignore[arg-type]
        edited_amount_inr=amount,
        actor=actor,
        note=note,
    )
    typer.echo(runner.engine.format_timeline(snap.workflow_id))
    typer.secho(
        f"\n[RESUMED -> {snap.status}] Effective=₹{float(snap.state.get('effective_amount_inr', 0.0)):,.2f} | "
        f"RefundID={snap.state.get('refund_id', 'N/A')} | Outbox={snap.state.get('outbox_file', 'N/A')}",
        fg=typer.colors.GREEN,
    )


@workflow_app.command("timeline")
def workflow_timeline_command(
    workflow_id: Annotated[str, typer.Argument(help="Workflow ID to inspect.")],
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    """Print the full state-transition timeline and idempotency audit for any workflow run."""
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(
        cfg=cfg,
        workflows_db_path=Path(db_path) if db_path else None,
    )
    typer.echo(runner.engine.format_timeline(workflow_id))


@workflow_app.command("list")
def workflow_list_command(
    limit: Annotated[int, typer.Option("--limit")] = 15,
    db_path: Annotated[str | None, typer.Option("--db-path")] = None,
) -> None:
    """List recent durable workflow runs and pending HITL approvals."""
    cfg = DeskConfig.from_env()
    runner = RefundWorkflowRunner(
        cfg=cfg,
        workflows_db_path=Path(db_path) if db_path else None,
    )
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
    """Start the HTTP webhook server for async HITL workflow decisions."""
    import uvicorn

    typer.secho(
        f"Starting Meridian Workflow Webhook Server on http://{host}:{port}/webhooks/workflows/<id>/decision",
        fg=typer.colors.GREEN,
    )
    uvicorn.run(create_workflow_webhook_app(), host=host, port=port, log_level="info")


# ---------------------------------------------------------------------------
# Challenge 1–10 Commands Preserved
# ---------------------------------------------------------------------------
@app.command("skills")
def skills_command(
    skills_dir: Annotated[str, typer.Option("--skills-dir")] = "skills",
) -> None:
    """List modular skills discovered on disk and their 1-line startup summaries."""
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
    run_id: Annotated[str, typer.Argument(help="Run ID to resume from data/output/sessions/<run_id>.jsonl.")],
    mode: Annotated[str | None, typer.Option("--mode")] = None,
    mcp_config: Annotated[str | None, typer.Option("--mcp-config")] = None,
    non_interactive: Annotated[bool, typer.Option("--non-interactive")] = False,
    debug: Annotated[bool, typer.Option("--debug/--no-debug")] = True,
) -> None:
    """Resume a crashed or halted agent run from its append-only JSONL session log."""
    cfg = DeskConfig.from_env()
    sessions_dir = cfg.data_dir / "output" / "sessions"
    ckpt = SessionJournal.load_checkpoint(sessions_dir, run_id)
    typer.secho(f"Resuming '{ckpt.run_id}' from committed step {ckpt.last_step}...", fg=typer.colors.YELLOW)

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
    typer.echo("")
    typer.secho(res.response.format_footer(), fg=typer.colors.CYAN)


@app.command("memory")
def memory_command(
    customer: Annotated[str | None, typer.Option("--customer", "-c")] = None,
) -> None:
    """Inspect persistent per-customer long-term memory records."""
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
    """Start the meridian-ops MCP server."""
    run_mcp_server(transport=transport.strip().lower(), host=host, port=port)


@app.command("mcp-inspect")
def mcp_inspect_command(
    mcp_config: Annotated[str, typer.Option("--mcp-config")] = "mcp_servers.json",
) -> None:
    """Connect to configured MCP servers and display discovered capabilities."""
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
    """Ingest Meridian policies and catalog idempotently into ChromaDB."""
    cfg = DeskConfig.from_env()
    if mode.strip().lower() in {"both", "naive"}:
        ingest_policies_naive(data_dir=cfg.data_dir)
    if mode.strip().lower() in {"both", "advanced"}:
        ingest_advanced_knowledge(data_dir=cfg.data_dir, include_catalog=include_catalog)


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Task or question to send to Desk.")],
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
    """Execute a governed operations task with Permissions, Sandbox, Skills & JSONL Resume."""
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
    """Start an interactive conversation with Desk (includes /workflows and /decide HITL resume)."""
    cfg = DeskConfig.from_env(provider_override=provider, model_override=model)
    client = DeskLLMClient(config=cfg)
    wf_runner = RefundWorkflowRunner(cfg=cfg, client=client)
    backend, mode_label = _resolve_tool_backend(cfg, mcp_config, False)
    session = ChatSession(client=client, sessions_dir=cfg.data_dir / "sessions", max_history_tokens=cfg.max_history_tokens, tool_registry=backend)
    typer.secho(
        f"Desk Chat Online [{cfg.provider}:{cfg.model}] | {mode_label}\n"
        "Commands: /workflows | /decide <wf_id> <approve|reject|edit> [amount] | /quit",
        fg=typer.colors.GREEN,
    )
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
                if len(parts) < 3:
                    typer.secho("Usage: /decide <workflow_id> <approve|reject|edit> [amount] [note]", fg=typer.colors.RED)
                    continue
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
        if isinstance(tool_backend := backend, MCPToolRouter):
            tool_backend.close()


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


if __name__ == "__main__":
    app()