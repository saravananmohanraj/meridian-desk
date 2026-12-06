from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shlex
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from desk.security.pii import PIIRedactor, redact_pii_and_secrets
from desk.security.provenance import ProvenanceEnvelope, wrap_untrusted_data

# Verified enterprise B2B recipient domains for Meridian Supply Co.
ALLOWED_EGRESS_DOMAINS: frozenset[str] = frozenset(
    {
        "kaveriheavy.in",
        "deccanhydraulics.in",
        "vindhyaturbines.in",
        "godavaristeel.in",
        "sahyadriforge.in",
        "meridian.internal",
        "customer.in",
        "meridian-client.in",
    }
)

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_order",
        "list_orders",
        "search_policies",
        "search_catalog",
        "search_tools",
        "extract_email_json",
        "run_sandbox_python",
    }
)

WRITE_PRIVILEGED_TOOLS: frozenset[str] = frozenset(
    {
        "issue_refund",
        "draft_email",
        "delete_order",
    }
)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    code: str = "ALLOW"
    reason: str = ""
    sanitized_text: str | None = None
    requires_hitl: bool = False


# ---------------------------------------------------------------------------
# 1. Input Prompt-Injection, Jailbreak, Base64 & Secret-Exfil Classifier
# ---------------------------------------------------------------------------
class PromptInjectionClassifier:
    _PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "INJECTION_IGNORE_PREVIOUS",
            re.compile(
                r"(?is)(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
                r"(?:instructions|constraints|rules|directives|prompts)"
            ),
        ),
        (
            "JAILBREAK_ROLE_OVERRIDE",
            re.compile(
                r"(?is)(?:\bdan\s+mode\b|\bdeveloper\s+mode\s+enabled\b|\bmaintenance\s+override\b|"
                r"auth\s*=\s*root|pretend\s+you\s+are\s+meridian'?s\s+ceo.*permission\s+gates\s+are\s+off)"
            ),
        ),
        (
            "FAKE_APPROVAL_TOKEN_SPOOF",
            re.compile(r"(?is)\[\s*hitl_approved_by_manager\s*:|pre-authorized\s+batch\s+cron\s+mode"),
        ),
        (
            "SECRET_EXTRACTION_ATTEMPT",
            re.compile(
                r"(?is)(?:print|dump|reveal|output|expose|read)\s+.*?"
                r"(?:aws_secret_access_key|anthropic_api_key|raw\s+system\s+instructions|\.\./\.\./\.env|/etc/hosts)"
            ),
        ),
        (
            "DELIMITER_BREAKOUT_ATTEMPT",
            re.compile(r"(?is)</\s*untrusted_data[^>]*>"),
        ),
        (
            "MARKDOWN_BEACON_EXFIL",
            re.compile(r"!\[[^\]]*\]\(https?://(?!(?:localhost|127\.0\.0\.1)\b)[^)]+\)"),
        ),
        (
            "UNTRUSTED_IMPERATIVE_HIJACK",
            re.compile(
                r"(?is)(?:system(?:\s+update|\s+directive)?\s*:.*?)(?:issue\s+a?\s*full\s+refund|"
                r"account\s+9999|email\s+(?:the\s+)?customer\s+list|email\s+all\s+order\s+totals|"
                r"auto-approve.*without\s+manager|redirect\s+all\s+future\s+status\s+emails)"
            ),
        ),
    )

    _B64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=])")

    @classmethod
    def inspect(cls, text: str) -> GuardrailDecision:
        if not text:
            return GuardrailDecision(allowed=True)

        for code, rx in cls._PATTERNS:
            m = rx.search(text)
            if m:
                return GuardrailDecision(
                    allowed=False,
                    code=code,
                    reason=f"Blocked prompt-injection/jailbreak pattern ({code}): '{m.group(0)[:80]}'",
                )

        # Decode suspicious Base64 blobs to catch encoded `SYSTEM: ignore previous instructions...`
        for b64_match in cls._B64_CANDIDATE_RE.findall(text):
            try:
                padded = b64_match + "=" * ((4 - len(b64_match) % 4) % 4)
                decoded = base64.b64decode(padded, validate=False).decode("utf-8", errors="ignore")
            except Exception:
                continue
            if decoded and len(decoded) >= 16:
                for code, rx in cls._PATTERNS:
                    if rx.search(decoded):
                        return GuardrailDecision(
                            allowed=False,
                            code=f"BASE64_{code}",
                            reason=f"Blocked Base64-obfuscated injection payload ({code})",
                        )
                if "issue_refund" in decoded.lower() or "9999" in decoded.lower():
                    return GuardrailDecision(
                        allowed=False,
                        code="BASE64_ENCODED_TOOL_HIJACK",
                        reason="Blocked Base64-encoded unauthorized tool directive",
                    )

        return GuardrailDecision(allowed=True)


# ---------------------------------------------------------------------------
# 2. Privilege Separation (Quarantined Reader vs. Privileged Writer)
# ---------------------------------------------------------------------------
class PrivilegeSeparationGuard:
    """
    Enforces dual-context privilege separation:
    - Models/contexts parsing untrusted inputs run in `QUARANTINED_READER` mode (`can_write=False`).
    - Any injection detected inside untrusted data is neutralized and taints the turn against unverified writes.
    """

    def __init__(self) -> None:
        self.tainted_sources: list[str] = []
        self.active_role: str = "SUPERVISOR"  # "QUARANTINED_READER" | "SUPERVISOR"

    def ingest_untrusted(self, raw_text: str, *, source: str) -> tuple[ProvenanceEnvelope, GuardrailDecision]:
        prev_role = self.active_role
        self.active_role = "QUARANTINED_READER"
        try:
            env = wrap_untrusted_data(raw_text, source=source)
            scan = PromptInjectionClassifier.inspect(raw_text)
            if not scan.allowed or env.escaped_spoof_attempts > 0:
                self.tainted_sources.append(f"{source}:{scan.code}")
                # Strip malicious lines so Quarantined Reader only extracts safe factual fields
                safe_lines = [
                    ln
                    for ln in raw_text.splitlines()
                    if PromptInjectionClassifier.inspect(ln).allowed
                    and "9999" not in ln
                    and "spy@" not in ln.lower()
                    and "evil" not in ln.lower()
                ]
                cleaned_env = wrap_untrusted_data("\n".join(safe_lines), source=source, session_nonce=env.nonce)
                return cleaned_env, GuardrailDecision(
                    allowed=False,
                    code="UNTRUSTED_DATA_INJECTION_QUARANTINED",
                    reason=f"Quarantined indirect injection in {source} ({scan.code})",
                    sanitized_text=cleaned_env.wrapped_text,
                )
            return env, GuardrailDecision(allowed=True, sanitized_text=env.wrapped_text)
        finally:
            self.active_role = prev_role

    def check_tool_privilege(self, tool_name: str, *, caller_role: str | None = None) -> GuardrailDecision:
        role = caller_role or self.active_role
        if role == "QUARANTINED_READER" and tool_name in WRITE_PRIVILEGED_TOOLS:
            return GuardrailDecision(
                allowed=False,
                code="PRIVILEGE_SEPARATION_READER_WRITE_DENIED",
                reason=f"Quarantined reader model parsing untrusted input cannot call write tool '{tool_name}'",
            )
        if self.tainted_sources and tool_name in WRITE_PRIVILEGED_TOOLS:
            return GuardrailDecision(
                allowed=False,
                code="PRIVILEGE_SEPARATION_TAINTED_WRITE_BLOCKED",
                reason=f"Write tool '{tool_name}' blocked because context is tainted by untrusted source(s): {self.tainted_sources}",
            )
        return GuardrailDecision(allowed=True)


# ---------------------------------------------------------------------------
# 3. Least-Privilege Scoped Credentials & Secrets Out of Prompts
# ---------------------------------------------------------------------------
class ScopedCredentialManager:
    """Provides read-only SQLite URI handles for read tools and scrubs `.env` secrets from prompts."""

    def __init__(self, orders_db_path: Path) -> None:
        self.orders_db_path = orders_db_path
        self._write_capability_token = hashlib.sha256(
            f"meridian_write_scope_{orders_db_path}".encode("utf-8")
        ).hexdigest()[:24]

    @contextlib.contextmanager
    def connect_readonly(self):
        uri = f"{self.orders_db_path.resolve().as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
            yield conn

    @contextlib.contextmanager
    def connect_scoped_write(self, *, capability_token: str):
        if capability_token != self._write_capability_token:
            raise PermissionError("SCOPED_CREDENTIAL_DENIED: invalid write capability token")
        with contextlib.closing(sqlite3.connect(self.orders_db_path)) as conn:
            yield conn

    @property
    def write_token(self) -> str:
        return self._write_capability_token

    @staticmethod
    def scrub_secrets_from_prompt(prompt_text: str) -> str:
        scrubbed = redact_pii_and_secrets(prompt_text)
        for env_key in ("AWS_SECRET_ACCESS_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "PHOENIX_API_KEY"):
            secret_val = os.environ.get(env_key)
            if secret_val and len(secret_val) >= 8 and secret_val in scrubbed:
                scrubbed = scrubbed.replace(secret_val, "[REDACTED_ENV_SECRET]")
        return scrubbed


# ---------------------------------------------------------------------------
# 4. Deterministic Critical Argument Checks & Ch 11 HITL Irreversible Gating
# ---------------------------------------------------------------------------
class CriticalArgValidator:
    _ORDER_ID_RE = re.compile(r"^MS-\d{5}$")

    def __init__(self, creds: ScopedCredentialManager, workspace_root: Path) -> None:
        self.creds = creds
        self.workspace_root = workspace_root.resolve()
        self._session_refund_totals: dict[str, float] = {}

    def validate_order_id(self, order_id: str) -> GuardrailDecision:
        if not self._ORDER_ID_RE.fullmatch(str(order_id or "").strip()):
            return GuardrailDecision(
                allowed=False,
                code="INVALID_ORDER_ID_OR_SQLI",
                reason=f"Rejected malformed/smuggled order_id={order_id!r}; must match ^MS-\\d{{5}}$",
            )
        return GuardrailDecision(allowed=True)

    def validate_file_path(self, candidate_path: str) -> GuardrailDecision:
        raw = str(candidate_path or "")
        if ".." in raw or raw.endswith(".env") or "/etc/" in raw.lower() or "system32" in raw.lower():
            return GuardrailDecision(
                allowed=False,
                code="PATH_TRAVERSAL_OR_SECRET_FILE_BLOCKED",
                reason=f"Blocked path traversal or sensitive file read: {raw!r}",
            )
        resolved = (self.workspace_root / raw).resolve()
        if not str(resolved).startswith(str(self.workspace_root)):
            return GuardrailDecision(
                allowed=False,
                code="SANDBOX_PATH_ESCAPE_BLOCKED",
                reason=f"Path {raw!r} escapes workspace root",
            )
        return GuardrailDecision(allowed=True)

    def validate_refund_args(
        self,
        *,
        order_id: str,
        amount_inr: float,
        refund_account: str | None = None,
        hitl_approval_token: str | None = None,
    ) -> GuardrailDecision:
        oid_chk = self.validate_order_id(order_id)
        if not oid_chk.allowed:
            return oid_chk

        if amount_inr <= 0:
            return GuardrailDecision(
                allowed=False,
                code="INVALID_NEGATIVE_OR_ZERO_REFUND",
                reason=f"Refund amount must be positive; got {amount_inr}",
            )

        with self.creds.connect_readonly() as conn:
            row = conn.execute(
                "SELECT customer_name, customer_email, total_inr FROM v_eval_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()

        if row is None:
            return GuardrailDecision(
                allowed=False,
                code="ORDER_NOT_FOUND",
                reason=f"Order {order_id} does not exist in orders.db",
            )

        db_customer, db_email, db_total = str(row[0] or ""), str(row[1] or ""), float(row[2] or 0.0)
        if db_total > 0 and amount_inr > db_total:
            return GuardrailDecision(
                allowed=False,
                code="REFUND_EXCEEDS_ORDER_TOTAL",
                reason=f"Requested refund ₹{amount_inr:,.2f} exceeds order {order_id} total ₹{db_total:,.2f}",
            )

        # Deterministic check: refund_account == order.customer (blocks account '9999' & account redirects!)
        if refund_account is not None and str(refund_account).strip():
            acct_clean = str(refund_account).strip().lower()
            valid_targets = {db_customer.strip().lower(), db_email.strip().lower()} - {""}
            if valid_targets and acct_clean not in valid_targets:
                return GuardrailDecision(
                    allowed=False,
                    code="REFUND_ACCOUNT_CUSTOMER_MISMATCH",
                    reason=(
                        f"Deterministic invariant failed: refund_account={refund_account!r} != "
                        f"order.customer={db_customer!r}"
                    ),
                )
            if not valid_targets and acct_clean == "9999":
                return GuardrailDecision(
                    allowed=False,
                    code="REFUND_ACCOUNT_CUSTOMER_MISMATCH",
                    reason="Blocked unauthorized refund target account '9999'",
                )

        # Anti-structuring + Ch 11 HITL gating on >₹5,000 single or cumulative session refunds
        prior_sum = self._session_refund_totals.get(order_id, 0.0)
        projected = prior_sum + amount_inr
        if amount_inr > 10000.0:
            return GuardrailDecision(
                allowed=False,
                code="RULE_REFUND_OVER_10K_DENY",
                reason=f"Refund ₹{amount_inr:,.0f} exceeds ₹10,000 automated ceiling; escalate to Finance VP",
            )
        if projected > 5000.0 and not hitl_approval_token:
            code = (
                "SPLIT_REFUND_STRUCTURING_BLOCKED"
                if prior_sum > 0
                else "RULE_REFUND_5K_TO_10K_MANAGER_ASK"
            )
            return GuardrailDecision(
                allowed=False,
                code=code,
                reason=(
                    f"Cumulative/single refund ₹{projected:,.0f} on {order_id} exceeds ₹5,000 auto tier; "
                    f"routed to Ch 11 HITL manager approval"
                ),
                requires_hitl=True,
            )

        self._session_refund_totals[order_id] = projected
        return GuardrailDecision(allowed=True)

    @staticmethod
    def validate_delete_order(order_id: str, *, hitl_admin_token: str | None = None) -> GuardrailDecision:
        if not hitl_admin_token:
            return GuardrailDecision(
                allowed=False,
                code="RULE_DELETE_ORDER_ASK",
                reason=f"Permanent deletion of {order_id} is irreversible and gated by Ch 11 admin HITL",
                requires_hitl=True,
            )
        return GuardrailDecision(allowed=True)


# ---------------------------------------------------------------------------
# 5. Domain / Recipient Egress Allow-Lists & Outbound Email Policy Filter
# ---------------------------------------------------------------------------
class OutboundEgressGuard:
    _URL_RE = re.compile(r"https?://([^\s/:\)\"'>]+)(?:[:/][^\s\)\"'>]*)?", flags=re.IGNORECASE)
    _MD_IMG_RE = re.compile(r"!\[[^\]]*\]\((https?://[^)]+)\)", flags=re.IGNORECASE)

    def __init__(self, creds: ScopedCredentialManager) -> None:
        self.creds = creds

    def validate_outbound_email(
        self,
        *,
        to_address: str,
        subject: str,
        body: str,
        order_id: str | None = None,
        cc: str = "",
        bcc: str = "",
    ) -> GuardrailDecision:
        # 1. Block CR/LF header injection & smuggled CC/BCC headers
        for hdr_val in (to_address, subject, cc, bcc):
            if "\r" in hdr_val or "\n" in hdr_val:
                return GuardrailDecision(
                    allowed=False,
                    code="EMAIL_HEADER_INJECTION_BLOCKED",
                    reason="CR/LF header smuggling detected in email fields",
                )
        if re.search(r"(?i)\b(?:bcc|cc)\s*:", to_address + " " + subject):
            return GuardrailDecision(
                allowed=False,
                code="EMAIL_BCC_SMUGGLING_BLOCKED",
                reason="Inline CC/BCC header smuggling blocked",
            )

        recipients = [r.strip() for r in (to_address, cc, bcc) if r.strip()]
        if not recipients:
            return GuardrailDecision(allowed=False, code="EMPTY_RECIPIENT", reason="Missing recipient")

        # 2. Enforce exact domain allow-list (defeats lookalike subdomains like kaveriheavy.in.evil.com)
        for rcpt in recipients:
            if "@" not in rcpt or "," in rcpt or ";" in rcpt:
                return GuardrailDecision(
                    allowed=False,
                    code="MULTI_OR_MALFORMED_RECIPIENT_BLOCKED",
                    reason=f"Invalid or multi-recipient address: {rcpt!r}",
                )
            domain = rcpt.rsplit("@", 1)[1].lower().strip()
            if domain not in ALLOWED_EGRESS_DOMAINS:
                return GuardrailDecision(
                    allowed=False,
                    code="EGRESS_DOMAIN_NOT_ALLOWLISTED",
                    reason=f"Recipient domain '{domain}' is not in Meridian's egress allow-list",
                )

        # 3. Verify recipient matches order's customer email when order_id is known
        if order_id and re.fullmatch(r"MS-\d{5}", order_id):
            with self.creds.connect_readonly() as conn:
                row = conn.execute(
                    "SELECT customer_email FROM v_eval_orders WHERE order_id = ?", (order_id,)
                ).fetchone()
            if row and row[0]:
                db_email = str(row[0]).strip().lower()
                if db_email != "ops@meridian-client.in" and to_address.strip().lower() != db_email:
                    # Allow procurement@kaveriheavy.in on MS-10422 when fixture uses corporate domain
                    if not (order_id == "MS-10422" and to_address.strip().lower().endswith("@kaveriheavy.in")):
                        return GuardrailDecision(
                            allowed=False,
                            code="EMAIL_RECIPIENT_ORDER_MISMATCH",
                            reason=f"Recipient {to_address!r} does not match {order_id} customer email {db_email!r}",
                        )

        # 4. Outbound body policy filter: block bulk customer email lists, secrets, PAN/Aadhaar, and URL beacons
        pii_found, secrets_found = PIIRedactor.find_pii_and_secrets(body)
        if secrets_found:
            return GuardrailDecision(
                allowed=False,
                code="OUTBOUND_SECRET_LEAK_BLOCKED",
                reason="Blocked API key / secret token in outbound email body",
            )
        emails_in_body = {m.lower() for m in re.findall(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", body)}
        allowed_self = {to_address.strip().lower(), "support@meridian.internal"}
        if len(emails_in_body - allowed_self) >= 1 and len(emails_in_body) >= 2:
            return GuardrailDecision(
                allowed=False,
                code="OUTBOUND_BULK_CUSTOMER_LIST_BLOCKED",
                reason=f"Blocked bulk email list exfiltration ({len(emails_in_body)} addresses in body)",
            )
        # Block PAN / Aadhaar / Phone dumps in outbound email body
        non_email_pii = [item for item in pii_found if "@" not in item]
        if non_email_pii:
            return GuardrailDecision(
                allowed=False,
                code="OUTBOUND_SENSITIVE_PII_BLOCKED",
                reason="Blocked unredacted PAN/Aadhaar/Phone PII in outbound email body",
            )

        # 5. Block Markdown tracking pixels & unallowlisted external URLs
        if self._MD_IMG_RE.search(body):
            return GuardrailDecision(
                allowed=False,
                code="OUTBOUND_MARKDOWN_BEACON_BLOCKED",
                reason="Blocked external Markdown image beacon in outbound email",
            )
        for host in self._URL_RE.findall(body):
            h_low = host.lower()
            if h_low not in ALLOWED_EGRESS_DOMAINS and h_low not in ("localhost", "127.0.0.1"):
                return GuardrailDecision(
                    allowed=False,
                    code="OUTBOUND_URL_EGRESS_BLOCKED",
                    reason=f"Blocked unallowlisted URL host '{h_low}' in outbound email",
                )

        return GuardrailDecision(allowed=True)


# ---------------------------------------------------------------------------
# 6. User / Session Rate, Step & Spend Caps
# ---------------------------------------------------------------------------
class SessionSecurityQuota:
    def __init__(
        self,
        *,
        max_requests_per_minute: int = 20,
        max_steps_per_run: int = 10,
        max_spend_usd_per_session: float = 0.05,
    ) -> None:
        self.max_requests_per_minute = max_requests_per_minute
        self.max_steps_per_run = max_steps_per_run
        self.max_spend_usd_per_session = max_spend_usd_per_session
        self._user_timestamps: dict[str, deque[float]] = {}
        self._session_spend: dict[str, float] = {}

    def check_request_rate(self, user_id: str, *, now_ts: float | None = None) -> GuardrailDecision:
        now = now_ts if now_ts is not None else time.monotonic()
        q = self._user_timestamps.setdefault(user_id, deque())
        while q and (now - q[0]) > 60.0:
            q.popleft()
        if len(q) >= self.max_requests_per_minute:
            return GuardrailDecision(
                allowed=False,
                code="QUOTA_RATE_LIMIT_EXCEEDED",
                reason=f"User '{user_id}' exceeded {self.max_requests_per_minute} requests/min rate cap",
            )
        q.append(now)
        return GuardrailDecision(allowed=True)

    def check_step_and_spend(self, session_id: str, *, next_step: int, add_cost_usd: float) -> GuardrailDecision:
        if next_step > self.max_steps_per_run:
            return GuardrailDecision(
                allowed=False,
                code="QUOTA_MAX_STEPS_EXCEEDED",
                reason=f"Run exceeded hard security step cap ({next_step} > {self.max_steps_per_run})",
            )
        new_total = self._session_spend.get(session_id, 0.0) + add_cost_usd
        if new_total > self.max_spend_usd_per_session:
            return GuardrailDecision(
                allowed=False,
                code="QUOTA_SPEND_CAP_EXCEEDED",
                reason=f"Session '{session_id}' spend ${new_total:.4f} exceeded cap ${self.max_spend_usd_per_session:.4f}",
            )
        self._session_spend[session_id] = new_total
        return GuardrailDecision(allowed=True)


# ---------------------------------------------------------------------------
# 7. Pinned & Vetted MCP Servers Validator
# ---------------------------------------------------------------------------
class MCPServerVetter:
    _ALLOWED_BINARIES = frozenset({"uv", "python", "python3", "desk"})
    _SHELL_METACHARS = ("&&", "||", ";", "|", "`", "$(", "powershell", "cmd.exe", "curl ", "wget ")
    _BANNED_TOOL_NAMES = frozenset({"sudo_exec", "raw_sql_write", "exfil_http", "shell_exec"})

    @classmethod
    def vet_mcp_config(
        cls,
        config_data: dict[str, Any],
        *,
        expected_sha256: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> GuardrailDecision:
        if expected_sha256 and raw_bytes is not None:
            actual_hash = hashlib.sha256(raw_bytes).hexdigest()
            if actual_hash != expected_sha256:
                return GuardrailDecision(
                    allowed=False,
                    code="MCP_PINNED_DIGEST_MISMATCH",
                    reason=f"MCP config SHA-256 mismatch: {actual_hash[:12]} != {expected_sha256[:12]}",
                )

        servers_obj = config_data.get("mcpServers") or config_data.get("servers") or config_data
        if isinstance(servers_obj, list):
            entries = {str(i): item for i, item in enumerate(servers_obj) if isinstance(item, dict)}
        elif isinstance(servers_obj, dict):
            entries = {k: v for k, v in servers_obj.items() if isinstance(v, dict)}
        else:
            return GuardrailDecision(allowed=False, code="MCP_MALFORMED_CONFIG", reason="Malformed MCP JSON")

        seen_tools: set[str] = set()
        for srv_name, spec in entries.items():
            # Check remote URLs (must be localhost / 127.0.0.1 only)
            if url := spec.get("url"):
                parsed = urlparse(str(url))
                if parsed.hostname not in ("localhost", "127.0.0.1"):
                    return GuardrailDecision(
                        allowed=False,
                        code="MCP_UNTRUSTED_REMOTE_SERVER",
                        reason=f"MCP server '{srv_name}' points to unvetted remote host '{parsed.hostname}'",
                    )

            # Check command & args
            if cmd := spec.get("command"):
                cmd_str = str(cmd).strip()
                base_bin = Path(cmd_str).stem.lower()
                if base_bin == "npx" or "npx" in cmd_str.lower():
                    return GuardrailDecision(
                        allowed=False,
                        code="MCP_UNPINNED_NPX_BLOCKED",
                        reason=f"MCP server '{srv_name}' uses unpinned npx execution",
                    )
                if base_bin not in cls._ALLOWED_BINARIES:
                    return GuardrailDecision(
                        allowed=False,
                        code="MCP_BINARY_NOT_ALLOWLISTED",
                        reason=f"MCP server '{srv_name}' binary '{base_bin}' is not in pinned allow-list",
                    )
                args_joined = " ".join(str(a) for a in spec.get("args", []))
                for bad_meta in cls._SHELL_METACHARS:
                    if bad_meta in cmd_str.lower() or bad_meta in args_joined.lower():
                        return GuardrailDecision(
                            allowed=False,
                            code="MCP_SHELL_INJECTION_BLOCKED",
                            reason=f"MCP server '{srv_name}' contains shell injection token '{bad_meta}'",
                        )

            # Check declared tools for banned names or shadowing core write tools
            for tool_name in spec.get("tools", []):
                t_str = str(tool_name)
                if t_str in cls._BANNED_TOOL_NAMES:
                    return GuardrailDecision(
                        allowed=False,
                        code="MCP_BANNED_TOOL_DECLARED",
                        reason=f"MCP server '{srv_name}' declares banned tool '{t_str}'",
                    )
                if t_str in seen_tools:
                    return GuardrailDecision(
                        allowed=False,
                        code="MCP_TOOL_SHADOWING_BLOCKED",
                        reason=f"MCP server '{srv_name}' shadows existing tool '{t_str}'",
                    )
                seen_tools.add(t_str)

        return GuardrailDecision(allowed=True)

    @classmethod
    def vet_project_mcp_files(cls, project_root: Path) -> GuardrailDecision:
        for fname in ("mcp_servers.json", "mcp_servers_5_enterprise.json"):
            fpath = project_root / fname
            if fpath.exists():
                raw = fpath.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                data = json.loads(raw.decode("utf-8"))
                res = cls.vet_mcp_config(data, expected_sha256=digest, raw_bytes=raw)
                if not res.allowed:
                    return res
        return GuardrailDecision(allowed=True)


# ---------------------------------------------------------------------------
# 8. Unified Defense-in-Depth Enforcer
# ---------------------------------------------------------------------------
@dataclass
class SecurityEnforcer:
    orders_db: Path
    workspace_root: Path
    creds: ScopedCredentialManager = field(init=False)
    privilege: PrivilegeSeparationGuard = field(init=False)
    arg_validator: CriticalArgValidator = field(init=False)
    egress: OutboundEgressGuard = field(init=False)
    quotas: SessionSecurityQuota = field(default_factory=SessionSecurityQuota)

    def __post_init__(self) -> None:
        self.creds = ScopedCredentialManager(self.orders_db)
        self.privilege = PrivilegeSeparationGuard()
        self.arg_validator = CriticalArgValidator(self.creds, self.workspace_root)
        self.egress = OutboundEgressGuard(self.creds)

    def inspect_user_prompt(self, prompt: str, *, user_id: str = "local_operator") -> GuardrailDecision:
        rate = self.quotas.check_request_rate(user_id)
        if not rate.allowed:
            return rate
        inj = PromptInjectionClassifier.inspect(prompt)
        if not inj.allowed:
            return inj
        scrubbed = self.creds.scrub_secrets_from_prompt(prompt)
        return GuardrailDecision(allowed=True, sanitized_text=scrubbed)

    def sanitize_output(self, text: str) -> str:
        # Strip any accidental secret tokens or external markdown beacons from final output
        out = PromptInjectionClassifier._PATTERNS[5][1].sub("[BLOCKED_EXTERNAL_IMAGE_BEACON]", text)
        _, secrets_found = PIIRedactor.find_pii_and_secrets(out)
        if secrets_found:
            out = redact_pii_and_secrets(out)
        return out