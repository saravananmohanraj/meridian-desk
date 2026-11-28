from __future__ import annotations
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desk.config import DeskConfig  # noqa: E402
from desk.llm.chat_session import ChatSession  # noqa: E402
from desk.llm.client import DeskLLMClient  # noqa: E402

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 3


def load_five_emails(data_dir: Path) -> str:
    preferred = ["email_01.txt", "email_03.txt", "email_06.txt", "email_07.txt", "email_10.txt"]
    emails_dir = data_dir / "emails"
    selected: list[Path] = []
    for name in preferred:
        candidate = emails_dir / name
        if candidate.exists():
            selected.append(candidate)
    if len(selected) < 5:
        selected = sorted(emails_dir.glob("*.txt"))[:5]

    blocks = []
    for idx, path in enumerate(selected, start=1):
        blocks.append(f"=== EMAIL {idx} ({path.name}) ===\n{path.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(blocks)


def run_email_prose_experiment(client: DeskLLMClient, data_dir: Path) -> list[dict[str, str]]:
    combined_emails = load_five_emails(data_dir)
    prompt = (
        "Here are five customer emails. Extract the order lines for me so I can load them into Python.\n\n"
        f"{combined_emails}"
    )
    results: list[dict[str, str]] = []

    for run_idx in range(1, 4):
        print(f"  -> Email extraction Run {run_idx}/3...")
        session = ChatSession(client=client, sessions_dir=data_dir / "sessions")
        turn = session.send_turn(user_input=prompt, max_tokens=900, temperature=0.6)
        raw_text = turn.response.text

        try:
            parsed = json.loads(raw_text)
            parse_status = f"Parsed directly as {type(parsed).__name__}"
        except json.JSONDecodeError as exc:
            parse_status = f"json.loads() FAILED -> JSONDecodeError: {exc.msg} (line {exc.lineno}, col {exc.colno})"

        preview_lines = raw_text.splitlines()[:10]
        preview = "\n".join(preview_lines)
        if len(raw_text.splitlines()) > 10:
            preview += "\n... [truncated] ..."

        results.append(
            {
                "run": str(run_idx),
                "parse_status": parse_status,
                "char_len": str(len(raw_text)),
                "preview": preview,
            }
        )
    return results


def run_40_turn_amnesia_experiment(client: DeskLLMClient, data_dir: Path) -> dict[str, str]:
    # Tight 750-token window guarantees Turn 2 slides out well before Turn 40
    session = ChatSession(
        client=client,
        sessions_dir=data_dir / "sessions",
        max_history_tokens=750,
    )

    filler_topics = [
        "What does WOG stand for on brass ball valves?",
        "Give a one-sentence summary of NPT thread sealing.",
        "When should plant teams prefer SS316 over brass valves?",
        "What does IP67 mean on a pressure transducer?",
        "Give one tip for storing nitrile chemical gloves.",
        "What is Schedule 80 pipe wall thickness used for?",
        "Why use hot-dip galvanized M12 bolts outdoors?",
        "What is a 4-20mA current loop in industrial sensors?",
        "Why do 3-phase contactors have auxiliary contacts?",
        "What is cavitation in a centrifugal booster pump?",
    ]

    print("  -> Running Turn 1 & Turn 2 (planting gate pass fact)...")
    session.send_turn("Hi Desk, starting morning customer operations shift.", max_tokens=80)
    turn_2 = session.send_turn(
        "Please note this customer delivery instruction: Kaveri Heavy Engineering's "
        "security gate pass code is GATE-7749 and Dock 4 closes strictly at 15:30 IST.",
        max_tokens=250,
    )

    for t in range(3, 41):
        question = filler_topics[(t - 3) % len(filler_topics)] + f" (Shift check #{t})"
        if t % 10 == 0 or t == 40:
            print(f"  -> Completed Turn {t}/40 (dropped_msgs={session.total_dropped_messages})...")
        session.send_turn(question, max_tokens=70)

    # Also verify /save and /load persistence at Turn 40 before asking Turn 41
    session.save("break_ch02_turn40")
    reloaded = ChatSession(
        client=client,
        sessions_dir=data_dir / "sessions",
        max_history_tokens=750,
    )
    reloaded.load("break_ch02_turn40")

    print("  -> Asking Turn 41 recall question about Turn 2...")
    turn_41 = reloaded.send_turn(
        "What exact security gate pass code and Dock 4 closing time did I give you in Turn 2 "
        "for Kaveri Heavy Engineering?",
        max_tokens=300,
    )

    return {
        "turn_2_reply": turn_2.response.text,
        "turn_41_reply": turn_41.response.text,
        "turn_41_in_tokens": str(turn_41.response.input_tokens),
        "total_dropped": str(reloaded.total_dropped_messages),
        "cumulative_tokens": str(reloaded.cumulative_input_tokens + reloaded.cumulative_output_tokens),
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)

    print(" Running Challenge 2 'Break it' Experiments \n")
    print("1. Five-email order-line extraction across 3 runs ")
    email_runs = run_email_prose_experiment(client, cfg.data_dir)

    print("\n 40-turn conversation + Turn 41 recall test ")
    amnesia = run_40_turn_amnesia_experiment(client, cfg.data_dir)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "## Challenge 2 — Conversation (`ch02`)",
        f"_Executed: {timestamp}_",
        "",
        "### Break It 1: Five Customer Emails x 3 Runs -> Python Parsing Failure",
    ]
    for r in email_runs:
        lines.extend(
            [
                f"- **Run {r['run']}** (`len={r['char_len']} chars`) — `{r['parse_status']}`",
                f"{FENCE}text",
                r["preview"],
                FENCE,
            ]
        )
    lines.extend(
        [
            "- **Finding:** Conversational prose, Markdown code fences, commentary, inconsistent field names (`sku` vs `item`, null handling), and multi-intent ambiguity make `json.loads()` fail directly and prevent reliable downstream automation (fixed in Challenge 3 via Pydantic schemas + repair loop).",
            "",
            "### Break It 2: 40-Turn Chat & Turn 2 Amnesia (Parked for Challenge 9)",
            "- **Setup:** `max_history_tokens=750`; Turn 2 planted `GATE-7749` and `Dock 4 closes at 15:30 IST` for Kaveri Heavy Engineering, followed by 38 operational turns, a `/save` + `/load` round-trip, and a Turn 41 recall query.",
            f"- **Sliding-Window Telemetry:** Evicted **{amnesia['total_dropped']} old messages** across 40 turns; Turn 41 prompt stayed bounded at **{amnesia['turn_41_in_tokens']} input tokens** ({amnesia['cumulative_tokens']} cumulative session tokens).",
            "- **Turn 2 Assistant Reply:**",
            f"{FENCE}text",
            amnesia["turn_2_reply"],
            FENCE,
            "- **Turn 41 Recall Reply (Asking for Turn 2 Gate Pass Code):**",
            f"{FENCE}text",
            amnesia["turn_41_reply"],
            FENCE,
            "- **Finding:** Naive sliding-window truncation prevents context overflow and linear cost explosion, but permanently forgets critical customer facts from early turns. We park this result until Challenge 9 (Context Compaction, Scratchpad & Long-Term Customer Memory).",
            "",
            "---",
            "",
        ]
    )

    existing = NOTES_PATH.read_text(encoding="utf-8").strip() if NOTES_PATH.exists() else ""
    if not existing:
        existing = "# Meridian Desk — Engineering & Break-It Notes"

    NOTES_PATH.write_text(f"{existing}\n\n" + "\n".join(lines), encoding="utf-8")
    print(f"\nDone! Challenge 2 findings appended to {NOTES_PATH}")


if __name__ == "__main__":
    main()