from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from pydantic import ValidationError
from desk.llm.client import DeskLLMClient
from desk.llm.schemas import OrderRequest

EXTRACTION_SYSTEM_PROMPT = """You are Desk's structured B2B email intake parser for Meridian Supply Co.
Extract every customer email into the exact OrderRequest schema:

1. customer: Extract the company name from the Customer header or body.
2. intent & intents:
   - Allowed values: "order", "status", "complaint", "return", "other".
   - Put ALL distinct operational intents present in the email inside `intents` in priority order, and set `intent` equal to `intents[0]`.
   - Examples:
     * Complaining about a late order AND asking where it is -> intents=["complaint", "status"], intent="complaint".
     * Returning wrong items AND placing a replacement order -> intents=["return", "order"], intent="return".
     * Asking status on an existing order AND placing a new order -> intents=["status", "order"], intent="status".
     * Complaining about mispricing/defects AND returning an item -> intents=["complaint", "return"], intent="complaint".
     * Asking about credit terms, warranties, or ISO certificates -> intents=["other"], intent="other".
3. line_items:
   - Include ONLY physical products being ordered, returned, or reported damaged.
   - Leave `line_items` empty `[]` when the email only asks for order tracking/status (e.g., MS-10422) or general policy/certificate questions without item quantities.
   - Set `sku` ONLY when an explicit product SKU (format MS-XXX-0000, such as MS-VLV-0200) appears in the email text. If the product is described only in words, set `sku` to null. NEVER put 5-digit order IDs (like MS-10422) into `sku`.
4. requested_date:
   - Convert explicit target delivery dates to ISO `YYYY-MM-DD`, or null if none is requested. (Do not put historical promised dates from status complaints into requested_date.)
5. urgency:
   - "high": urgent/emergency/line-down, stalled shutdowns, overdue/missed promised dates, damaged/hazardous transit issues, defective items, or billing complaints.
   - "medium": standard orders or replacements with a target delivery date, or opened hazmat return questions.
   - "low": routine restock orders far out, simple tracking inquiries without complaint, non-urgent returns, or certificate/policy questions.
6. confidence: Float between 0.0 and 1.0 reflecting extraction certainty.
"""

UNIT_SYNONYMS: dict[str, str] = {
    "unit": "units",
    "units": "units",
    "pc": "units",
    "pcs": "units",
    "piece": "units",
    "pieces": "units",
    "box": "boxes",
    "boxes": "boxes",
    "pack": "packs",
    "packs": "packs",
    "drum": "drums",
    "drums": "drums",
    "sack": "sacks",
    "sacks": "sacks",
    "length": "lengths",
    "lengths": "lengths",
}


def normalize_unit(unit: str) -> str:
    cleaned = unit.strip().lower()
    return UNIT_SYNONYMS.get(cleaned, cleaned)

@dataclass
class ExtractionResult:
    file_name: str
    status: str  # "valid" | "needs_review"
    order_request: OrderRequest | None
    attempts_used: int
    repairs_used: int
    validation_errors: list[str] = field(default_factory=list)
    raw_last_output: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

def extract_email_with_repair(
    client: DeskLLMClient,
    file_name: str,
    email_text: str,
    max_repairs: int = 2,
    system_prompt: str = EXTRACTION_SYSTEM_PROMPT,
    simulate_corrupt_attempts: int = 0,
) -> ExtractionResult:
    """Extract an OrderRequest with up to max_repairs validation re-prompts before needs_review."""
    schema_dict = OrderRequest.model_json_schema()
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": f"Extract the OrderRequest record from this customer email ({file_name}):\n\n{email_text}",
        }
    ]

    total_in = 0
    total_out = 0
    total_cost = 0.0
    total_latency = 0.0
    errors_seen: list[str] = []
    last_raw = ""
    max_total_attempts = 1 + max_repairs

    for attempt_idx in range(max_total_attempts):
        if attempt_idx < simulate_corrupt_attempts:
            raw_text = json.dumps(
                {
                    "customer": "Simulated Bad Payload",
                    "intent": "order",
                    "intents": ["return"],  # Intentional mismatch to trigger validator repair
                    "line_items": [{"sku": "MS-10422", "description": "Bad SKU", "quantity": -5, "unit": "units"}],
                    "requested_date": "12/99/2026",
                    "urgency": "high",
                    "confidence": 1.5,
                }
            )
        else:
            resp = client.generate_structured(
                messages=messages,
                schema_name="OrderRequest",
                json_schema=schema_dict,
                system_prompt=system_prompt,
                max_tokens=1024,
                temperature=0.0,
            )
            raw_text = resp.text
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            total_cost += resp.cost_usd
            total_latency += resp.latency_ms

        last_raw = raw_text

        try:
            parsed_json = json.loads(raw_text)
            validated = OrderRequest.model_validate(parsed_json)
            return ExtractionResult(
                file_name=file_name,
                status="valid",
                order_request=validated,
                attempts_used=attempt_idx + 1,
                repairs_used=attempt_idx,
                validation_errors=errors_seen,
                raw_last_output=last_raw,
                input_tokens=total_in,
                output_tokens=total_out,
                cost_usd=total_cost,
                latency_ms=total_latency,
            )
        except (json.JSONDecodeError, ValidationError) as err:
            err_text = str(err)
            errors_seen.append(f"Attempt {attempt_idx + 1}: {err_text}")

            if attempt_idx < max_repairs:
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output failed OrderRequest schema validation with the following error(s):\n"
                            f"{err_text}\n\n"
                            "Fix every validation error above and emit a corrected OrderRequest JSON object."
                        ),
                    }
                )

    return ExtractionResult(
        file_name=file_name,
        status="needs_review",
        order_request=None,
        attempts_used=max_total_attempts,
        repairs_used=max_repairs,
        validation_errors=errors_seen,
        raw_last_output=last_raw,
        input_tokens=total_in,
        output_tokens=total_out,
        cost_usd=total_cost,
        latency_ms=total_latency,
    )

def run_batch_extraction(
    client: DeskLLMClient,
    data_dir: Path,
    max_repairs: int = 2,
    on_progress: Any | None = None,
) -> dict[str, Any]:
    emails_dir = data_dir / "emails"
    output_dir = data_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "results.jsonl"
    review_path = output_dir / "needs_review.jsonl"

    email_files = sorted(emails_dir.glob("*.txt"))
    if not email_files:
        raise FileNotFoundError(f"No email .txt files found in {emails_dir}")

    valid_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    total_repairs = 0
    total_cost = 0.0
    total_in = 0
    total_out = 0

    for idx, email_path in enumerate(email_files, start=1):
        email_text = email_path.read_text(encoding="utf-8")
        outcome = extract_email_with_repair(
            client=client,
            file_name=email_path.name,
            email_text=email_text,
            max_repairs=max_repairs,
        )
        total_repairs += outcome.repairs_used
        total_cost += outcome.cost_usd
        total_in += outcome.input_tokens
        total_out += outcome.output_tokens

        if outcome.status == "valid" and outcome.order_request is not None:
            record = {
                "file": outcome.file_name,
                **outcome.order_request.model_dump(),
                "_meta": {
                    "attempts_used": outcome.attempts_used,
                    "repairs_used": outcome.repairs_used,
                    "input_tokens": outcome.input_tokens,
                    "output_tokens": outcome.output_tokens,
                    "cost_usd": round(outcome.cost_usd, 6),
                    "latency_ms": round(outcome.latency_ms, 1),
                },
            }
            valid_rows.append(record)
        else:
            review_rows.append(
                {
                    "file": outcome.file_name,
                    "status": "needs_review",
                    "attempts_used": outcome.attempts_used,
                    "validation_errors": outcome.validation_errors,
                    "raw_last_output": outcome.raw_last_output,
                }
            )

        if on_progress:
            on_progress(idx, len(email_files), outcome)

    with results_path.open("w", encoding="utf-8") as f_res:
        for row in valid_rows:
            f_res.write(json.dumps(row, ensure_ascii=False) + "\n")

    with review_path.open("w", encoding="utf-8") as f_rev:
        for row in review_rows:
            f_rev.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total_emails": len(email_files),
        "valid_count": len(valid_rows),
        "needs_review_count": len(review_rows),
        "total_repairs_used": total_repairs,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": round(total_cost, 6),
        "results_path": str(results_path),
        "needs_review_path": str(review_path),
    }

def evaluate_extractions(data_dir: Path) -> dict[str, Any]:
    gold_path = data_dir / "evals" / "email_gold_15.jsonl"
    results_path = data_dir / "output" / "results.jsonl"
    review_path = data_dir / "output" / "needs_review.jsonl"

    if not gold_path.exists():
        raise FileNotFoundError(f"Gold evaluation file missing: {gold_path}")
    if not results_path.exists():
        raise FileNotFoundError(
            f"Extraction output missing: {results_path}. Run 'uv run desk extract-emails' first."
        )

    gold_by_file: dict[str, dict[str, Any]] = {}
    for line in gold_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gold_by_file[rec["file"]] = rec

    pred_by_file: dict[str, dict[str, Any]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            # Re-validate every stored row against OrderRequest schema
            payload = {k: v for k, v in rec.items() if k not in {"file", "_meta"}}
            OrderRequest.model_validate(payload)
            pred_by_file[rec["file"]] = rec

    review_files: set[str] = set()
    if review_path.exists():
        for line in review_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                review_files.add(json.loads(line)["file"])

    counters = {
        "customer": [0, 0],
        "primary_intent": [0, 0],
        "multi_intents_exact": [0, 0],
        "requested_date": [0, 0],
        "urgency": [0, 0],
        "line_item_count": [0, 0],
        "line_item_sku": [0, 0],
        "line_item_quantity": [0, 0],
        "line_item_unit": [0, 0],
    }
    mismatches: list[dict[str, Any]] = []

    for fname, gold in sorted(gold_by_file.items()):
        pred = pred_by_file.get(fname)
        for field_key in (
            "customer",
            "primary_intent",
            "multi_intents_exact",
            "requested_date",
            "urgency",
            "line_item_count",
        ):
            counters[field_key][1] += 1

        if pred is None:
            mismatches.append({"file": fname, "issue": "Landed in needs_review or missing from results.jsonl"})
            for _ in gold.get("line_items", []):
                counters["line_item_sku"][1] += 1
                counters["line_item_quantity"][1] += 1
                counters["line_item_unit"][1] += 1
            continue

        if pred["customer"].strip().lower() == gold["customer"].strip().lower():
            counters["customer"][0] += 1
        else:
            mismatches.append({"file": fname, "field": "customer", "gold": gold["customer"], "pred": pred["customer"]})

        if pred["intent"] == gold["primary_intent"]:
            counters["primary_intent"][0] += 1
        else:
            mismatches.append(
                {"file": fname, "field": "primary_intent", "gold": gold["primary_intent"], "pred": pred["intent"]}
            )

        if set(pred["intents"]) == set(gold["intents"]) and pred["intents"][0] == gold["intents"][0]:
            counters["multi_intents_exact"][0] += 1
        else:
            mismatches.append(
                {"file": fname, "field": "intents", "gold": gold["intents"], "pred": pred["intents"]}
            )

        if pred["requested_date"] == gold["requested_date"]:
            counters["requested_date"][0] += 1
        else:
            mismatches.append(
                {"file": fname, "field": "requested_date", "gold": gold["requested_date"], "pred": pred["requested_date"]}
            )

        if pred["urgency"] == gold["urgency"]:
            counters["urgency"][0] += 1
        else:
            mismatches.append({"file": fname, "field": "urgency", "gold": gold["urgency"], "pred": pred["urgency"]})

        gold_items = gold.get("line_items", [])
        pred_items = pred.get("line_items", [])
        if len(pred_items) == len(gold_items):
            counters["line_item_count"][0] += 1
        else:
            mismatches.append(
                {"file": fname, "field": "line_item_count", "gold": len(gold_items), "pred": len(pred_items)}
            )

        for idx, g_item in enumerate(gold_items):
            counters["line_item_sku"][1] += 1
            counters["line_item_quantity"][1] += 1
            counters["line_item_unit"][1] += 1

            if idx >= len(pred_items):
                continue
            p_item = pred_items[idx]

            if p_item.get("sku") == g_item.get("sku"):
                counters["line_item_sku"][0] += 1
            else:
                mismatches.append(
                    {"file": fname, "field": f"item[{idx}].sku", "gold": g_item.get("sku"), "pred": p_item.get("sku")}
                )

            if abs(float(p_item.get("quantity", -1)) - float(g_item.get("quantity", 0))) < 1e-6:
                counters["line_item_quantity"][0] += 1
            else:
                mismatches.append(
                    {
                        "file": fname,
                        "field": f"item[{idx}].quantity",
                        "gold": g_item.get("quantity"),
                        "pred": p_item.get("quantity"),
                    }
                )

            if normalize_unit(str(p_item.get("unit", ""))) == normalize_unit(str(g_item.get("unit", ""))):
                counters["line_item_unit"][0] += 1
            else:
                mismatches.append(
                    {"file": fname, "field": f"item[{idx}].unit", "gold": g_item.get("unit"), "pred": p_item.get("unit")}
                )

    field_scores: dict[str, dict[str, Any]] = {}
    total_correct = 0
    total_checks = 0
    for field_name, (correct, total) in counters.items():
        acc = (correct / total * 100.0) if total else 100.0
        field_scores[field_name] = {
            "correct": correct,
            "total": total,
            "accuracy_pct": round(acc, 2),
        }
        total_correct += correct
        total_checks += total

    overall_pct = round((total_correct / total_checks * 100.0) if total_checks else 0.0, 2)
    report = {
        "gold_emails_evaluated": len(gold_by_file),
        "total_batch_valid": len(pred_by_file),
        "total_batch_needs_review": len(review_files),
        "overall_field_accuracy_pct": overall_pct,
        "total_checks_passed": total_correct,
        "total_checks": total_checks,
        "field_accuracy": field_scores,
        "mismatches": mismatches,
    }

    report_path = data_dir / "output" / "email_accuracy_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report