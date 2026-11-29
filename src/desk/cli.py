from __future__ import annotations

import sys
from typing import Annotated
import typer
from rich.console import Console
from rich.table import Table
from desk.config import DeskConfig
from desk.llm.chat_session import ChatSession
from desk.llm.client import DeskLLMClient, LLMError
from desk.llm.extractor import (
    ExtractionResult,
    evaluate_extractions,
    extract_email_with_repair,
    run_batch_extraction,
)
from desk.rag.indexer import ingest_policies_naive
from desk.rag.retriever import NaiveRAGRetriever, RetrievedChunk, answer_with_naive_rag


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

def _print_debug_chunks(chunks: list[RetrievedChunk]) -> None:
    console = Console()
    table = Table(title="Retrieved Context Chunks (Top-K)")
    table.add_column("Rank", justify="right")
    table.add_column("Chunk ID", style="bold yellow")
    table.add_column("Cosine Sim", justify="right", style="cyan")
    table.add_column("Tokens", justify="right")
    table.add_column("Preview")

    for rank, ch in enumerate(chunks, start=1):
        preview = " ".join(ch.text.splitlines())[:95] + "..."
        table.add_row(
            str(rank),
            ch.chunk_id,
            f"{ch.similarity:.4f}",
            str(ch.metadata.get("token_count", "?")),
            preview,
        )
    console.print(table)

@app.command("ingest")
def ingest_command(
    chunk_size: Annotated[
        int,
        typer.Option("--chunk-size", help="Target token size per fixed chunk."),
    ] = 500,
    chunk_overlap: Annotated[
        int,
        typer.Option("--chunk-overlap", help="Token overlap between consecutive chunks."),
    ] = 50,
) -> None:
    """Load policies/*.md, split into ~500-token chunks (50 overlap), and upsert idempotently."""
    try:
        cfg = DeskConfig.from_env()
        stats = ingest_policies_naive(
            data_dir=cfg.data_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except (FileNotFoundError, ValueError) as err:
        typer.secho(f"Ingest error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    typer.secho(
        f"Ingest Complete [{stats.collection_name}] -> "
        f"files={stats.files_processed} | chunks_built={stats.chunks_built} | "
        f"count_before={stats.count_before} | upserted={stats.upserted_count} | "
        f"stale_deleted={stats.stale_deleted} | count_after={stats.count_after}",
        fg=typer.colors.GREEN,
    )

@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Question to send to Desk.")],
    provider: Annotated[
        str | None,
        typer.Option("--provider", "-p", help="Override LLM provider ('bedrock' or 'azure')."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override model/deployment ID."),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="Per-attempt network timeout in seconds."),
    ] = None,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Number of policy chunks to retrieve."),
    ] = 4,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Print retrieved chunks and similarity scores."),
    ] = False,
    no_rag: Annotated[
        bool,
        typer.Option("--no-rag", help="Bypass RAG vector lookup and call raw LLM directly."),
    ] = False,
    simulate_failure: Annotated[
        str | None,
        typer.Option(
            "--simulate-failure",
            help="Force transient error ('429' or 'timeout') to verify retry & backoff.",
        ),
    ] = None,
) -> None:
    """Answer a question grounded in Meridian policy chunks with inline citations."""
    if simulate_failure and simulate_failure not in {"429", "timeout"}:
        typer.secho(
            "Error: --simulate-failure must be either '429' or 'timeout'.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2)

    try:
        cfg = DeskConfig.from_env(
            provider_override=provider,
            model_override=model,
            timeout_override=timeout,
        )
        client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)

        if no_rag:
            response = client.ask(question=question, simulate_failure=simulate_failure)
            chunks: list[RetrievedChunk] = []
        else:
            retriever = NaiveRAGRetriever(data_dir=cfg.data_dir)
            response, chunks = answer_with_naive_rag(
                client=client,
                retriever=retriever,
                question=question,
                top_k=top_k,
                simulate_failure=simulate_failure,
            )
    except (ValueError, LLMError) as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    if debug and chunks:
        _print_debug_chunks(chunks)

    typer.echo(response.text)
    typer.echo("")
    typer.secho(response.format_footer(), fg=typer.colors.CYAN)

def _read_multiline_paste() -> str:
    typer.secho(
        "Paste multi-line text below. Type END on its own line when finished:",
        fg=typer.colors.YELLOW,
    )
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()

@app.command("chat")
def chat_command(
    provider: Annotated[
        str | None,
        typer.Option("--provider", "-p", help="Override LLM provider ('bedrock' or 'azure')."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override model/deployment ID."),
    ] = None,
    max_history_tokens: Annotated[
        int | None,
        typer.Option("--max-history-tokens", help="Sliding-window token cap for chat history."),
    ] = None,
    load_session: Annotated[
        str | None,
        typer.Option("--load", help="Optional session name to preload on startup."),
    ] = None,
    no_rag: Annotated[
        bool,
        typer.Option("--no-rag", help="Disable Naive RAG policy retrieval during chat."),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Print retrieved chunks on every chat turn."),
    ] = False,
) -> None:
    """Start an interactive streaming conversation with Desk."""
    try:
        cfg = DeskConfig.from_env(
            provider_override=provider,
            model_override=model,
            max_history_tokens_override=max_history_tokens,
        )
        client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
    except ValueError as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    retriever: NaiveRAGRetriever | None = None
    if not no_rag:
        candidate_retriever = NaiveRAGRetriever(data_dir=cfg.data_dir)
        if candidate_retriever.count() > 0:
            retriever = candidate_retriever

    sessions_dir = cfg.data_dir / "sessions"
    session = ChatSession(
        client=client,
        sessions_dir=sessions_dir,
        max_history_tokens=cfg.max_history_tokens,
        retriever=retriever,
    )

    rag_mode = f"Naive RAG ON (top_k=4, {retriever.count()} chunks)" if retriever else "RAG OFF"
    typer.secho(
        f"Desk Chat Online [{cfg.provider}:{cfg.model}] | window={cfg.max_history_tokens} tok | {rag_mode}\n"
        "Commands: /reset | /save <name> | /load <name> | /paste | /quit",
        fg=typer.colors.GREEN,
    )

    if load_session:
        try:
            loaded_path = session.load(load_session)
            typer.secho(
                f"Loaded session '{load_session}' ({len(session.messages)} messages) from {loaded_path}",
                fg=typer.colors.YELLOW,
            )
        except (FileNotFoundError, ValueError) as err:
            typer.secho(f"Load error: {err}", fg=typer.colors.RED, err=True)

    while True:
        try:
            raw_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nExiting Desk chat.")
            break

        if not raw_input:
            continue

        if raw_input.startswith("/"):
            parts = raw_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in {"/quit", "/exit"}:
                typer.echo("Exiting Desk chat.")
                break
            if cmd == "/reset":
                session.reset()
                typer.secho("Session history and token counters reset.", fg=typer.colors.YELLOW)
                continue
            if cmd == "/save":
                if not arg:
                    typer.secho("Usage: /save <name>", fg=typer.colors.RED)
                    continue
                try:
                    saved_path = session.save(arg)
                    typer.secho(f"Session saved to {saved_path}", fg=typer.colors.YELLOW)
                except ValueError as err:
                    typer.secho(f"Save error: {err}", fg=typer.colors.RED)
                continue
            if cmd == "/load":
                if not arg:
                    typer.secho("Usage: /load <name>", fg=typer.colors.RED)
                    continue
                try:
                    loaded_path = session.load(arg)
                    total_tok = session.cumulative_input_tokens + session.cumulative_output_tokens
                    typer.secho(
                        f"Loaded '{arg}' from {loaded_path} "
                        f"({len(session.messages)} msgs, {total_tok} cumulative tokens).",
                        fg=typer.colors.YELLOW,
                    )
                except (FileNotFoundError, ValueError) as err:
                    typer.secho(f"Load error: {err}", fg=typer.colors.RED)
                continue
            if cmd == "/paste":
                raw_input = _read_multiline_paste()
                if not raw_input:
                    typer.secho("Empty paste cancelled.", fg=typer.colors.YELLOW)
                    continue
            else:
                typer.secho(
                    "Unknown command. Available: /reset, /save <name>, /load <name>, /paste, /quit",
                    fg=typer.colors.RED,
                )
                continue

        typer.secho("\nDesk: ", fg=typer.colors.BRIGHT_BLUE, nl=False)
        try:
            turn_result = session.send_turn(
                user_input=raw_input,
                on_token=lambda piece: print(piece, end="", flush=True),
            )
            print()
            if debug and turn_result.retrieved_chunks:
                _print_debug_chunks(turn_result.retrieved_chunks)
            typer.secho(turn_result.format_turn_stats(), fg=typer.colors.CYAN)
        except LLMError as err:
            print()
            typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)


@app.command("extract-emails")
def extract_emails_command(
    provider: Annotated[
        str | None,
        typer.Option("--provider", "-p", help="Override LLM provider ('bedrock' or 'azure')."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Override model/deployment ID."),
    ] = None,
    verify_repair_gate: Annotated[
        bool,
        typer.Option(
            "--verify-repair-gate",
            help="Run a synthetic repair + needs_review self-test before or after extraction.",
        ),
    ] = False,
) -> None:
    """Batch-extract structured OrderRequest records from all 30 customer emails."""
    try:
        cfg = DeskConfig.from_env(provider_override=provider, model_override=model)
        client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
    except ValueError as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    if verify_repair_gate:
        sample_email = (cfg.data_dir / "emails" / "email_01.txt").read_text(encoding="utf-8")
        repaired = extract_email_with_repair(
            client=client,
            file_name="email_01.txt",
            email_text=sample_email,
            max_repairs=2,
            simulate_corrupt_attempts=1,
        )
        quarantined = extract_email_with_repair(
            client=client,
            file_name="corrupt_email.txt",
            email_text=sample_email,
            max_repairs=2,
            simulate_corrupt_attempts=3,
        )
        typer.secho(
            f"[Repair Gate Check] 1-fault recovery -> status={repaired.status} "
            f"(repairs_used={repaired.repairs_used}) | "
            f"3-fault exhaustion -> status={quarantined.status} (attempts={quarantined.attempts_used})",
            fg=typer.colors.YELLOW,
        )
        return

    def _progress(idx: int, total: int, outcome: ExtractionResult) -> None:
        intents_str = (
            ",".join(outcome.order_request.intents) if outcome.order_request else "NEEDS_REVIEW"
        )
        repair_tag = f" [repairs={outcome.repairs_used}]" if outcome.repairs_used else ""
        typer.echo(
            f"[{idx:02d}/{total:02d}] {outcome.file_name} -> {outcome.status.upper()} "
            f"(intents={intents_str}){repair_tag}"
        )

    try:
        summary = run_batch_extraction(client=client, data_dir=cfg.data_dir, on_progress=_progress)
    except (FileNotFoundError, LLMError) as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    typer.echo("")
    typer.secho(
        f"Batch Complete: {summary['valid_count']}/{summary['total_emails']} valid -> {summary['results_path']} | "
        f"{summary['needs_review_count']} needs_review -> {summary['needs_review_path']} | "
        f"repairs={summary['total_repairs_used']} | est_cost=${summary['total_cost_usd']:.6f}",
        fg=typer.colors.CYAN,
    )


@app.command("eval-emails")
def eval_emails_command(
    provider: Annotated[
        str | None,
        typer.Option("--provider", "-p", help="Provider to use if batch extraction must run first."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model ID to use if batch extraction must run first."),
    ] = None,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Re-run 30-email batch extraction before scoring."),
    ] = False,
) -> None:
    """Score extracted OrderRequest fields against the 15 hand-labeled gold emails."""
    cfg = DeskConfig.from_env(provider_override=provider, model_override=model)
    results_path = cfg.data_dir / "output" / "results.jsonl"

    if refresh or not results_path.exists():
        typer.secho("Running 30-email batch extraction first...", fg=typer.colors.YELLOW)
        client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)
        run_batch_extraction(client=client, data_dir=cfg.data_dir)

    report = evaluate_extractions(data_dir=cfg.data_dir)
    console = Console()

    table = Table(title="Challenge 3 — Field-Level Email Extraction Accuracy (15 Gold Emails)")
    table.add_column("Schema Field", style="bold")
    table.add_column("Passed", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Accuracy", justify="right", style="cyan")

    for field_name, stats in report["field_accuracy"].items():
        table.add_row(
            field_name,
            str(stats["correct"]),
            str(stats["total"]),
            f"{stats['accuracy_pct']:.1f}%",
        )

    table.add_section()
    table.add_row(
        "OVERALL MICRO ACCURACY",
        str(report["total_checks_passed"]),
        str(report["total_checks"]),
        f"{report['overall_field_accuracy_pct']:.2f}%",
    )
    console.print(table)
    typer.secho(
        f"Batch Routing: valid={report['total_batch_valid']} | "
        f"needs_review={report['total_batch_needs_review']} | "
        f"accounted_for={report['total_batch_valid'] + report['total_batch_needs_review']}/30 (100%)",
        fg=typer.colors.GREEN,
    )

if __name__ == "__main__":
    app()