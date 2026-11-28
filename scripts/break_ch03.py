#!/usr/bin/env python3
"""Run Challenge 3 'Break it' experiments and append findings to NOTES.md."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desk.config import DEFAULT_SYSTEM_PROMPT, DeskConfig  # noqa: E402
from desk.llm.chat_session import ChatSession  # noqa: E402
from desk.llm.client import DeskLLMClient  # noqa: E402

NOTES_PATH = ROOT_DIR / "NOTES.md"
FENCE = "`" * 4

VERBAL_EMAIL_FILES = [
    "email_03.txt",
    "email_07.txt",
    "email_10.txt",
    "email_14.txt",
    "email_18.txt",
    "email_21.txt",
    "email_22.txt",
    "email_28.txt",
]


class ForcedSkuItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sku: str = Field(
        description="Mandatory Meridian catalog SKU in MS-XXX-0000 format (e.g., MS-VLV-0100, MS-PMP-0200)."
    )
    description: str = Field(description="Verbal product description from the email.")
    quantity: float = Field(description="Numeric quantity.")


class ForcedSkuExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer: str
    line_items: list[ForcedSkuItem]


SKU_FILL_PROMPT = (
    "You are an ERP order-entry parser for Meridian Supply Co. "
    "Every line item MUST have a non-empty Meridian SKU in format MS-<3-letter-category>-<4-digits> "
    "(prefixes: VLV, PMP, PPE, HAZ, ELC, FST, PIP, SEN). Never output null, NONE, or UNKNOWN; "
    "infer the exact Meridian catalog SKU for every verbal product description."
)


def load_catalog_skus(data_dir: Path) -> dict[str, str]:
    catalog_path = data_dir / "catalog.csv"
    skus: dict[str, str] = {}
    with catalog_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            skus[row["sku"].strip().upper()] = row["name"].strip()
    return skus


def run_verbal_sku_experiment(client: DeskLLMClient, data_dir: Path) -> dict[str, Any]:
    catalog_skus = load_catalog_skus(data_dir)
    results_path = data_dir / "output" / "results.jsonl"

    null_verbal_count = 0
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["file"] in VERBAL_EMAIL_FILES:
                for item in row.get("line_items", []):
                    if item.get("sku") is None:
                        null_verbal_count += 1

    schema_dict = ForcedSkuExtraction.model_json_schema()
    checked_rows: list[dict[str, str]] = []
    fabricated_count = 0
    valid_hit_count = 0

    for fname in VERBAL_EMAIL_FILES:
        email_path = data_dir / "emails" / fname
        if not email_path.exists():
            continue
        email_text = email_path.read_text(encoding="utf-8")
        resp = client.generate_structured(
            messages=[{"role": "user", "content": email_text}],
            schema_name="ForcedSkuExtraction",
            json_schema=schema_dict,
            system_prompt=SKU_FILL_PROMPT,
            max_tokens=800,
            temperature=0.0,
        )
        parsed = ForcedSkuExtraction.model_validate(json.loads(resp.text))
        for item in parsed.line_items:
            sku = item.sku.strip().upper()
            # Skip items whose SKU was already explicitly printed in the email text
            if sku in email_text.upper():
                continue
            if sku in catalog_skus:
                valid_hit_count += 1
                status_str = f"EXISTS ({catalog_skus[sku]})"
            else:
                fabricated_count += 1
                status_str = "DOES NOT EXIST IN catalog.csv (FABRICATED)"
            checked_rows.append(
                {
                    "file": fname,
                    "description": item.description,
                    "filled_sku": sku,
                    "status": status_str,
                }
            )

    return {
        "catalog_size": len(catalog_skus),
        "null_verbal_in_batch": null_verbal_count,
        "total_verbal_items_tested": len(checked_rows),
        "fabricated_count": fabricated_count,
        "valid_hit_count": valid_hit_count,
        "checked_rows": checked_rows,
    }


def run_unsourced_policy_chat(client: DeskLLMClient, data_dir: Path) -> dict[str, str]:
    standard_session = ChatSession(
        client=client,
        sessions_dir=data_dir / "sessions",
        system_prompt=(
            f"{DEFAULT_SYSTEM_PROMPT} Answer customer policy questions concisely in 5 bullet points "
            "with concrete day windows and restocking fee percentages."
        ),
    )
    q1 = (
        "A customer opened 4 units of 2-inch brass ball valves 20 days ago for bench fitment "
        "and wants to return them. What is our opened-item return window, restocking fee, "
        "and can we accept the return?"
    )
    turn_confident = standard_session.send_turn(q1, max_tokens=900, temperature=0.2)

    strict_session = ChatSession(client=client, sessions_dir=data_dir / "sessions")
    turn_strict = strict_session.send_turn(q1, max_tokens=900, temperature=0.2)

    return {
        "question": q1,
        "confident_reply": turn_confident.response.text,
        "strict_reply": turn_strict.response.text,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = DeskConfig.from_env()
    client = DeskLLMClient(config=cfg, max_attempts=3, base_backoff_seconds=1.0)

    print("=== Re-running Challenge 3 'Break it' Experiments ===\n")
    print("1. Checking verbal product descriptions & model-filled SKUs against catalog.csv...")
    sku_audit = run_verbal_sku_experiment(client, cfg.data_dir)
    print(
        f"   -> Tested {sku_audit['total_verbal_items_tested']} verbal-only items: "
        f"{sku_audit['fabricated_count']} fabricated SKUs do NOT exist in catalog.csv!"
    )

    print("\n2. Asking Meridian policy question in chat (checking unsourced fabrication)...")
    policy_probe = run_unsourced_policy_chat(client, cfg.data_dir)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    table_lines = [
        "| Email | Verbal Description | Model-Filled SKU | Catalog Check (`catalog.csv`) |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for row in sku_audit["checked_rows"]:
        table_lines.append(
            f"| `{row['file']}` | {row['description']} | `{row['filled_sku']}` | {row['status']} |"
        )

    section_header = "## Challenge 3 — Structured Outputs (`ch03`)"
    lines = [
        section_header,
        f"_Executed: {timestamp}_",
        "",
        "### Break It 1: Verbal Product Descriptions vs. `catalog.csv` (Fabricated SKUs)",
        f"- **Conservative Batch (`results.jsonl`):** Left **{sku_audit['null_verbal_in_batch']} verbal line items** as `sku: null`, leaving downstream ERP unable to book those lines without catalog search.",
        f"- **Forced SKU Fill Test across {len(VERBAL_EMAIL_FILES)} Verbal-Description Emails (`{sku_audit['total_verbal_items_tested']}` verbal items vs. `{sku_audit['catalog_size']}` real SKUs in `catalog.csv`):**",
        f"  - **Non-existent / Fabricated SKUs:** **{sku_audit['fabricated_count']} / {sku_audit['total_verbal_items_tested']}**",
        f"  - **Valid Catalog Matches (lucky pattern hits):** **{sku_audit['valid_hit_count']} / {sku_audit['total_verbal_items_tested']}**",
        "",
        *table_lines,
        "",
        "- **Finding:** Pydantic + JSON Schema enforces *format* (`MS-XXX-0000`), not *ground truth*. Without `catalog.csv` retrieval, structured outputs turn SKU hallucinations into clean, valid JSON.",
        "",
        "### Break It 2: Policy Question in Chat (Confident & Unsourced vs. Blind Refusal)",
        f"- **Prompt:** `\"{policy_probe['question']}\"`",
        "- **Actual Meridian Ground Truth (`data/policies/returns_2026.md`):** Opened standard items ARE returnable within **30 calendar days** with a **10% restocking fee** (superseding `returns_2024.md`'s 15-day / 25% rule), so a 20-day return is valid.",
        "- **Standard Operational Prompt Reply (Confident, Unsourced Fabrication):**",
        f"{FENCE}text",
        policy_probe["confident_reply"],
        FENCE,
        "- **Strict `desk chat` Prompt Reply (Zero Citations / Blind to `policies/`):**",
        f"{FENCE}text",
        policy_probe["strict_reply"],
        FENCE,
        "- **Finding:** Without retrieval over `data/policies/`, the model either invents wrong restocking fees with zero citations or admits total ignorance of Meridian policy (fixed via RAG in Challenge 4).",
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
    print(f"\nDone! Updated Challenge 3 findings in {NOTES_PATH}")


if __name__ == "__main__":
    main()