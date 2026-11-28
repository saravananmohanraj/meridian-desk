from __future__ import annotations

import sys
from typing import Annotated
import typer
from desk.config import DeskConfig
from desk.llm.client import DeskLLMClient, LLMError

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
    simulate_failure: Annotated[
        str | None,
        typer.Option(
            "--simulate-failure",
            help="Force transient error ('429' or 'timeout') to verify retry & backoff.",
        ),
    ] = None,
) -> None:
    """Send a single stateless question to Desk and print the reply with usage stats."""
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
        response = client.ask(question=question, simulate_failure=simulate_failure)
    except (ValueError, LLMError) as err:
        typer.secho(f"Error: {err}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    typer.echo(response.text)
    typer.echo("")
    typer.secho(response.format_footer(), fg=typer.colors.CYAN)

if __name__ == "__main__":
    app()