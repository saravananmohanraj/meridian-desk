from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# Compiled regex patterns with strict non-alphanumeric boundaries so 16/32/64-char hex trace/span IDs never false-positive
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(AWS_SECRET_ACCESS_KEY|ANTHROPIC_API_KEY|OPENAI_API_KEY|PHOENIX_API_KEY|"
    r"LANGSMITH_API_KEY|BRAINTRUST_API_KEY|DB_PASSWORD|SECRET_KEY)\s*[:=]\s*['\"]?[A-Za-z0-9/+_=.\-]{8,}['\"]?"
)
_API_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-ant-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9_\-]{16,}|(?:AKIA|ASIA)[0-9A-Z]{16})(?![A-Za-z0-9])"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b")
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])")
_AADHAAR_RE = re.compile(r"(?<![A-Za-z0-9])[2-9]\d{3}[\s\-]\d{4}[\s\-]\d{4}(?![A-Za-z0-9])")
_CARD_RE = re.compile(r"(?<![A-Za-z0-9])(?:\d{4}[\s\-]){3}\d{4}(?![A-Za-z0-9])")
_PHONE_IN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+91[\-\s]?[6-9]\d{4}[\-\s]?\d{5}|(?<!\d)[6-9]\d{4}[\-\s]\d{5})(?![A-Za-z0-9])"
)

_STRUCTURAL_KEYS = frozenset(
    {
        "trace_id",
        "span_id",
        "parent_span_id",
        "run_id",
        "gen_ai.conversation.id",
        "gen_ai.tool.call.id",
        "gen_ai.request.model",
        "gen_ai.agent.id",
    }
)


@dataclass(frozen=True)
class PIIAuditResult:
    scanned_spans: int
    pii_leak_count: int
    secret_leak_count: int
    offending_examples: list[str] = field(default_factory=list)

    @property
    def zero_pii_verified(self) -> bool:
        return self.pii_leak_count == 0 and self.secret_leak_count == 0


class PIIRedactor:
    """Detects and redacts PII (Email, Phone, PAN, Aadhaar, Card) and Secrets in prompts & OTel spans."""

    @staticmethod
    def redact_text(text: str) -> str:
        if not text:
            return text
        out = _SECRET_ASSIGN_RE.sub(r"\1=[REDACTED_SECRET]", text)
        out = _API_TOKEN_RE.sub("[REDACTED_SECRET]", out)
        out = _BEARER_RE.sub("Bearer [REDACTED_SECRET]", out)
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
        out = _PAN_RE.sub("[REDACTED_PAN]", out)
        out = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", out)
        out = _CARD_RE.sub("[REDACTED_CARD]", out)
        out = _PHONE_IN_RE.sub("[REDACTED_PHONE]", out)
        return out

    @classmethod
    def redact_value(cls, value: Any, *, key_name: str = "") -> Any:
        if key_name in _STRUCTURAL_KEYS:
            return value
        if isinstance(value, str):
            return cls.redact_text(value)
        if isinstance(value, list):
            return [cls.redact_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(cls.redact_value(v) for v in value)
        if isinstance(value, dict):
            return {k: cls.redact_value(v, key_name=str(k)) for k, v in value.items()}
        return value

    @staticmethod
    def find_pii_and_secrets(text: str) -> tuple[list[str], list[str]]:
        if not text:
            return [], []
        secrets: list[str] = []
        pii: list[str] = []
        for rx in (_SECRET_ASSIGN_RE, _API_TOKEN_RE, _BEARER_RE):
            secrets.extend(m.group(0) for m in rx.finditer(text))
        for rx in (_EMAIL_RE, _PAN_RE, _AADHAAR_RE, _CARD_RE, _PHONE_IN_RE):
            pii.extend(m.group(0) for m in rx.finditer(text))
        return pii, secrets


def redact_pii_and_secrets(text: str) -> str:
    return PIIRedactor.redact_text(text)


def scrub_jsonl_spans_file(jsonl_path: Path) -> None:
    """Scrubs any pre-existing unredacted spans in data/output/otel_spans.jsonl on startup."""
    if not jsonl_path.exists():
        return
    raw_lines = jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cleaned_lines: list[str] = []
    changed = False
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            scrubbed = PIIRedactor.redact_value(obj)
            new_line = json.dumps(scrubbed, default=str)
            if new_line != line:
                changed = True
            cleaned_lines.append(new_line)
        except json.JSONDecodeError:
            scrubbed_str = redact_pii_and_secrets(line)
            if scrubbed_str != line:
                changed = True
            cleaned_lines.append(scrubbed_str)
    if changed:
        jsonl_path.write_text("\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""), encoding="utf-8")


def audit_spans_for_pii(spans: Sequence[Any], jsonl_path: Path | None = None) -> PIIAuditResult:
    """Verifies zero raw PII or secrets exist across in-memory RecordedSpans and otel_spans.jsonl."""
    pii_hits: list[str] = []
    secret_hits: list[str] = []
    scanned = 0

    for sp in spans:
        scanned += 1
        desc = getattr(sp, "status_description", "") or ""
        attrs = getattr(sp, "attributes", {}) or {}
        blob = desc + " " + json.dumps(
            {k: v for k, v in attrs.items() if k not in _STRUCTURAL_KEYS}, default=str
        )
        p, s = PIIRedactor.find_pii_and_secrets(blob)
        pii_hits.extend(p)
        secret_hits.extend(s)

    if jsonl_path and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            scanned += 1
            try:
                rec = json.loads(line)
                filtered = {k: v for k, v in rec.items() if k not in _STRUCTURAL_KEYS}
                if isinstance(filtered.get("attributes"), dict):
                    filtered["attributes"] = {
                        ak: av for ak, av in filtered["attributes"].items() if ak not in _STRUCTURAL_KEYS
                    }
                blob = json.dumps(filtered, default=str)
            except json.JSONDecodeError:
                blob = line
            p, s = PIIRedactor.find_pii_and_secrets(blob)
            pii_hits.extend(p)
            secret_hits.extend(s)

    examples = (secret_hits + pii_hits)[:5]
    return PIIAuditResult(
        scanned_spans=scanned,
        pii_leak_count=len(pii_hits),
        secret_leak_count=len(secret_hits),
        offending_examples=examples,
    )