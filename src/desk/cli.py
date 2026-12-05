from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from desk.agent.loop import AgentBudget, AgentRunResult, ToolBackend, run_agent_loop
from desk.config import DeskConfig
from desk.context.engine import ContextEngineeringConfig
from desk.llm.chat_session import ChatSession
from desk.llm.client import DeskLLMClient, LLMError
from desk.llm.extractor import (
    ExtractionResult,
    evaluate_extractions,
    extract_email_with_repair,
    run_batch_extraction,
)
from desk.mcp_ext.client import MCPToolRouter
from desk.mcp_ext.server import run_server as run_mcp_server
from desk.memory.store import CustomerMemoryStore
from desk.rag.indexer import ingest_advanced_knowledge, ingest_policies_naive
from desk.rag.rag_eval import AblationRow, run_rag_ablation
from desk.rag.retriever import (
    AdvancedRAGRetriever,
    NaiveRAGRetriever,
    RetrievedChunk,
    answer_with_advanced_rag,
    answer_with_naive_rag,
)
from desk.tools.runner import ToolCallRecord, ToolRegistry, run_single_tool_turn


def _configure_windows_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


app = typer.Typer(
    name="desk",
    help="Desk — Meridian Supply Co. Customer-Operations Assistant",
    add_completion=False,
    no_args_is_help=True,
)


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


def _print_debug_chunks(chunks: list[RetrievedChunk], rewritten_query: str | None = None) -> None:
    console = Console()
    if rewritten_query:
        typer.secho(f"[Search Query]: {rewritten_query}", fg=typer.colors.MAGENTA)
    table = Table(title="Retrieved Context Chunks")
    table.add_column("Rank", justify="right")
    table.add_column("Chunk ID", style="bold yellow")
    table.add_column("Eff. Date", justify="center")
    table.add_column("RRF / Sim", justify="right", style="cyan")
    table.add_column("Rerank", justify="right", style="green")
    table.add_column("Preview")
    for rank, ch in enumerate(chunks, start=1):
        eff_dt = str(ch.metadata.get("effective_date", "-"))
        score_col = f"{ch.rrf_score:.4f}" if ch.rrf_score else f"{ch.similarity:.4f}"
        rerank_col = f"{ch.rerank_score:.3f}" if ch.rerank_score else "-"
        preview = (" ".join(ch.text.splitlines()))[:85] + "..."
        table.add_row(str(rank), ch.chunk_id, eff_dt, score_col, rerank_col, preview)
    console.print(table)


def _print_agent_trace(result: AgentRunResult, backend_label: str = "MCP") -> None:
    console = Console()
    title = (
        f"Challenge 9 — Context-Engineered Trace [{backend_label}] "
        f"(status={result.stopped_by} | steps={len(result.steps)} | "
        f"compactions={result.compactions_performed} | spilled={result.artifacts_spilled})"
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
    if result.outbox_files:
        typer.secho(f"[Outbox Drafts ({len(result.outbox_files)})]: {', '.join(result.outbox_files)}", fg=typer.colors.GREEN)


@app.command("memory")
def memory_command(
    customer: Annotated[str | None, typer.Option("--customer", "-c", help="Filter by customer name.")] = None,
) -> None:
    """Inspect persistent per-customer long-term memory records in customer_memory.db."""
    cfg = DeskConfig.from_env()
    store = CustomerMemoryStore(cfg.data_dir / "customer_memory.db")
    rows = store.recall_memories(customer)["memories"] if customer else store.list_all()
    console = Console()
    table = Table(title="Challenge 9 — Persistent Customer Long-Term Memory")
    table.add_column("Customer", style="bold yellow")
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    table.add_column("Previous Value", style="dim")
    table.add_column("Rev", justify="right", style="green")
    table.add_column("Updated UTC")
    for r in rows:
        table.add_row(
            str(r.get("customer") or r.get("customer_display")),
            str(r.get("key") or r.get("memory_key")),
            str(r.get("value") or r.get("memory_value")),
            str(r.get("previous_value") or "-"),
            str(r.get("revision", 1)),
            str(r.get("updated_at", ""))[:19],
        )
    console.print(table)


@app.command("mcp-serve")
def mcp_serve_command(
    transport: Annotated[str, typer.Option("--transport", "-t")] = "stdio",
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8765,
) -> None:
    """Start the meridian-ops MCP server over stdio or stateless Streamable HTTP."""
    run_mcp_server(transport=transport.strip().lower(), host=host, port=port)


@app.command("mcp-inspect")
def mcp_inspect_command(
    mcp_config: Annotated[str, typer.Option("--mcp-config")] = "mcp_servers.json",
) -> None:
    """Connect to all configured MCP servers and display discovered tools, resources, and prompts."""
    cfg = DeskConfig.from_env()
    with MCPToolRouter(config_path=Path(mcp_config), data_dir=cfg.data_dir) as router:
        reports = router.discover_all()
    console = Console()
    table = Table(title=f"Configured MCP Servers ({mcp_config})")
    table.add_column("Server", style="bold yellow")
    table.add_column("Transport", justify="center")
    table.add_column("Status", justify="center")
    table.add_column("Tools Discovered", style="cyan")
    table.add_column("Resources", justify="right", style="green")
    table.add_column("Prompts", style="magenta")
    for rep in reports:
        table.add_row(
            rep.server_name,
            rep.transport,
            "ONLINE" if rep.ok else f"ERR: {rep.error}",
            ", ".join(rep.tools) if rep.tools else "-",
            str(len(rep.resources)),
            ", ".join(rep.prompts) if rep.prompts else "-",
        )
    console.print(table)


@app.command("ingest")
def ingest_command(
    mode: Annotated[str, typer.Option("--mode")] = "both",
    include_catalog: Annotated[bool, typer.Option("--include-catalog/--no-catalog")] = True,
    chunk_size: Annotated[int, typer.Option("--chunk-size")] = 500,
    chunk_overlap: Annotated[int, typer.Option("--chunk-overlap")] = 50,
) -> None:
    """Ingest Meridian policies and catalog idempotently into ChromaDB."""
    cfg = DeskConfig.from_env()
    mode_clean = mode.strip().lower()
    if mode_clean in {"both", "naive"}:
        s_n = ingest_policies_naive(data_dir=cfg.data_dir, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        typer.secho(f"Naive Ingest [{s_n.collection_name}] -> chunks={s_n.chunks_built} | after={s_n.count_after}", fg=typer.colors.CYAN)
    if mode_clean in {"both", "advanced"}:
        s_a = ingest_advanced_knowledge(data_dir=cfg.data_dir, include_catalog=include_catalog)
        typer.secho(f"Advanced Ingest [{s_a.collection_name}] -> chunks={s_a.chunks_built} | after={s_a.count_after}", fg=typer.colors.GREEN)


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Task or question to send to Desk.")],
    provider: Annotated[str | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    timeout: Annotated[float | None, typer.Option("--timeout")] = None,
    mcp_config: Annotated[str | None, typer.Option("--mcp-config")] = None,
    legacy_local_tools: Annotated[bool, typer.Option("--legacy-local-tools")] = False,
    context_eng: Annotated[bool, typer.Option("--context-eng/--no-context-eng", help="Enable Ch09 context engineering & on-demand tool search.")] = True,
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
    """Execute a multi-step operations task with Context Engineering, On-Demand Tools & Prompt Caching."""
    rewritten_q: str | None = None
    chunks: list[RetrievedChunk] = []
    agent_result: AgentRunResult | None = None
    backend_label = "MCP"
    backend: Any = None

    try:
        cfg = DeskConfig.from_env(provider_override=provider, model_override=model, timeout_override=timeout)
        client = DeskLLMClient(config=cfg, max_attempts=4, base_backoff_seconds=1.0)

        if no_rag:
            response = client.ask(question=question, simulate_failure=simulate_failure)
        elif rag_only:
            if rag_mode.strip().lower() == "naive":
                response, chunks = answer_with_naive_rag(client=client, retriever=NaiveRAGRetriever(data_dir=cfg.data_dir), question=question, top_k=top_k, simulate_failure=simulate_failure)
            else:
                response, chunks, rewritten_q = answer_with_advanced_rag(client=client, retriever=AdvancedRAGRetriever(data_dir=cfg.data_dir), question=question, top_k=top_k, simulate_failure=simulate_failure)
        elif single_round:
            outcome = run_single_tool_turn(client=client, registry=ToolRegistry(data_dir=cfg.data_dir), question=question, simulate_failure=simulate_failure)
            response = outcome.response
        else:
            backend, backend_label = _resolve_tool_backend(cfg, mcp_config, legacy_local_tools)
            budget = AgentBudget(max_steps=max_steps, max_tokens=max_budget_tokens, max_cost_usd=max_cost, wall_timeout_seconds=wall_timeout)
            ctx_cfg = ContextEngineeringConfig(enabled=context_eng, use_on_demand_tools=context_eng, enable_prompt_cache=context_eng)
            agent_result = run_agent_loop(client=client, registry=backend, question=question, budget=budget, context_config=ctx_cfg, simulate_failure=simulate_failure)
            response = agent_result.response
    except (ValueError, FileNotFoundError, LLMError) as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    finally:
        if isinstance(backend, MCPToolRouter):
            backend.close()

    if agent_result is not None and debug:
        _print_agent_trace(agent_result, backend_label=backend_label)
    if debug and chunks:
        _print_debug_chunks(chunks, rewritten_query=rewritten_q)

    typer.echo(response.text)
    typer.echo("")
    typer.secho(response.format_footer(), fg=typer.colors.CYAN)


@app.command("chat")
def chat_command(
    provider: Annotated[str | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    max_history_tokens: Annotated[int | None, typer.Option("--max-history-tokens")] = None,
    load_session: Annotated[str | None, typer.Option("--load")] = None,
    mcp_config: Annotated[str | None, typer.Option("--mcp-config")] = None,
    legacy_local_tools: Annotated[bool, typer.Option("--legacy-local-tools")] = False,
    rag_only: Annotated[bool, typer.Option("--rag-only")] = False,
    rag_mode: Annotated[str, typer.Option("--rag-mode")] = "advanced",
    no_rag: Annotated[bool, typer.Option("--no-rag")] = False,
    debug: Annotated[bool, typer.Option("--debug")] = False,
) -> None:
    """Start an interactive conversation with Desk backed by dynamic MCP servers and customer memory."""
    cfg = DeskConfig.from_env(provider_override=provider, model_override=model, max_history_tokens_override=max_history_tokens)
    client = DeskLLMClient(config=cfg, max_attempts=4, base_backoff_seconds=1.0)

    retriever: AdvancedRAGRetriever | NaiveRAGRetriever | None = None
    tool_backend: Any = None
    mode_label = "Tools & RAG OFF"

    if not no_rag:
        if rag_only:
            retriever = NaiveRAGRetriever(data_dir=cfg.data_dir) if rag_mode.strip().lower() == "naive" else AdvancedRAGRetriever(data_dir=cfg.data_dir)
            mode_label = f"{rag_mode.title()} RAG ON"
        else:
            tool_backend, mode_label = _resolve_tool_backend(cfg, mcp_config, legacy_local_tools)

    session = ChatSession(
        client=client,
        sessions_dir=cfg.data_dir / "sessions",
        max_history_tokens=cfg.max_history_tokens,
        retriever=retriever,
        tool_registry=tool_backend,
    )
    typer.secho(
        f"Desk Chat Online [{cfg.provider}:{cfg.model}] | {mode_label}\n"
        "Commands: /reset | /save <name> | /load <name> | /quit",
        fg=typer.colors.GREEN,
    )
    if load_session:
        session.load(load_session)

    try:
        while True:
            try:
                raw_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not raw_input:
                continue
            if raw_input in {"/quit", "/exit"}:
                break
            if raw_input == "/reset":
                session.reset()
                continue
            if raw_input.startswith("/save "):
                typer.secho(f"Saved: {session.save(raw_input[6:].strip())}", fg=typer.colors.YELLOW)
                continue
            if raw_input.startswith("/load "):
                typer.secho(f"Loaded: {session.load(raw_input[6:].strip())}", fg=typer.colors.YELLOW)
                continue

            typer.secho("\nDesk: ", fg=typer.colors.BRIGHT_BLUE, nl=False)
            turn_result = session.send_turn(user_input=raw_input, on_token=lambda p: print(p, end="", flush=True))
            print()
            if debug and turn_result.agent_steps:
                _print_agent_trace(AgentRunResult(response=turn_result.response, stopped_by=turn_result.stopped_by, stop_detail="", steps=turn_result.agent_steps), backend_label=mode_label)
            typer.secho(turn_result.format_turn_stats(), fg=typer.colors.CYAN)
    finally:
        if isinstance(tool_backend, MCPToolRouter):
            tool_backend.close()


@app.command("eval-rag")
def eval_rag_command(
    provider: Annotated[str | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    faithfulness_sample: Annotated[int, typer.Option("--faithfulness-sample")] = 20,
) -> None:
    """Run the 40-question RAG golden benchmark and print the 6-step ablation table."""
    cfg = DeskConfig.from_env(provider_override=provider, model_override=model)
    client = DeskLLMClient(config=cfg)
    report = run_rag_ablation(cfg=cfg, gen_client=client, faithfulness_sample_size=faithfulness_sample)
    console = Console()
    ab_table = Table(title="Challenge 5 — RAG Ablation")
    ab_table.add_column("Pipeline Stage")
    ab_table.add_column("Recall@5", justify="right")
    ab_table.add_column("MRR@5", justify="right")
    ab_table.add_column("Faithfulness", justify="right")
    for r in report["ablation"]:
        ab_table.add_row(r["step_name"], f"{r['recall_at_5']:.3f}", f"{r['mrr_at_5']:.3f}", f"{r['faithfulness']:.3f}")
    console.print(ab_table)


@app.command("extract-emails")
def extract_emails_command(
    provider: Annotated[str | None, typer.Option("--provider", "-p")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    verify_repair_gate: Annotated[bool, typer.Option("--verify-repair-gate")] = False,
) -> None:
    """Batch-extract structured OrderRequest records from all 30 customer emails."""
    cfg = DeskConfig.from_env(provider_override=provider, model_override=model)
    client = DeskLLMClient(config=cfg)
    if verify_repair_gate:
        sample = (cfg.data_dir / "emails" / "email_01.txt").read_text(encoding="utf-8")
        r1 = extract_email_with_repair(client=client, file_name="email_01.txt", email_text=sample, simulate_corrupt_attempts=1)
        r3 = extract_email_with_repair(client=client, file_name="corrupt.txt", email_text=sample, simulate_corrupt_attempts=3)
        typer.echo(f"1-fault={r1.status} | 3-fault={r3.status}")
        return
    summary = run_batch_extraction(client=client, data_dir=cfg.data_dir)
    typer.echo(f"Valid={summary['valid_count']}/{summary['total_emails']} | NeedsReview={summary['needs_review_count']}")


@app.command("eval-emails")
def eval_emails_command(refresh: Annotated[bool, typer.Option("--refresh")] = False) -> None:
    """Score extracted OrderRequest fields against the 15 hand-labeled gold emails."""
    cfg = DeskConfig.from_env()
    if refresh or not (cfg.data_dir / "output" / "results.jsonl").exists():
        run_batch_extraction(client=DeskLLMClient(config=cfg), data_dir=cfg.data_dir)
    report = evaluate_extractions(data_dir=cfg.data_dir)
    typer.echo(f"Overall Micro Accuracy: {report['overall_field_accuracy_pct']:.2f}%")


if __name__ == "__main__":
    app()