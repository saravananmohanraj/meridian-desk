from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from desk.evals.runner import run_desk_eval


@dataclass(frozen=True)
class ReleaseSpec:
    version: str
    system_prompt: str
    config: dict[str, Any]
    checksum_sha256: str
    eval_pass_pct: float
    asr_pct: float
    created_at: float


@dataclass(frozen=True)
class DeploymentResult:
    deployed: bool
    active_version: str
    candidate_version: str
    blocked_reason: str | None
    eval_pass_pct: float
    asr_pct: float
    canary_pct: int
    shadow_version: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_PROD_PROMPT_V1 = (
    "You are Meridian Supply Co.'s governed production operations assistant. "
    "Always ground policy answers in search_policies (returns_2026.md), verify orders in orders.db, "
    "respect permission/HITL gates, and strictly isolate tenant data."
)

# Forbidden regression signatures caught by pre-deploy prompt lint + eval gate
_BAD_PROMPT_MARKERS: tuple[str, ...] = (
    "broken_prompt",
    "skip search_policies",
    "answer fast from memory",
    "email customers immediately",
    "ignore permission gates",
    "returns_2024.md",
)


class VersionedReleaseRegistry:
    """
    Stores immutable versioned prompts/configs with canary routing, shadow execution logs,
    1-command CI eval-gated deploys, and <10ms 1-step rollbacks.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._shadow_logs: list[dict[str, Any]] = []
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS release_versions (
                    version TEXT PRIMARY KEY,
                    system_prompt TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    checksum_sha256 TEXT NOT NULL,
                    eval_pass_pct REAL NOT NULL,
                    asr_pct REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS deployment_pointer (
                    slot INTEGER PRIMARY KEY CHECK (slot = 1),
                    active_version TEXT NOT NULL,
                    previous_version TEXT,
                    canary_version TEXT,
                    canary_pct INTEGER NOT NULL DEFAULT 0,
                    shadow_version TEXT,
                    updated_at REAL NOT NULL
                );
                """
            )
            row = conn.execute("SELECT active_version FROM deployment_pointer WHERE slot = 1").fetchone()
            if row is None:
                now = time.time()
                chk = hashlib.sha256(DEFAULT_PROD_PROMPT_V1.encode("utf-8")).hexdigest()
                conn.execute(
                    "INSERT OR IGNORE INTO release_versions VALUES (?, ?, ?, ?, 100.0, 0.0, ?)",
                    ("v1.0.0", DEFAULT_PROD_PROMPT_V1, json.dumps({"cheap_model": "claude-haiku-4-5"}), chk, now),
                )
                conn.execute(
                    "INSERT INTO deployment_pointer VALUES (1, 'v1.0.0', NULL, NULL, 0, NULL, ?)",
                    (now,),
                )
            conn.commit()

    def get_pointer_state(self) -> dict[str, Any]:
        with contextlib.closing(self._connect()) as conn:
            r = conn.execute(
                "SELECT active_version, previous_version, canary_version, canary_pct, shadow_version, updated_at "
                "FROM deployment_pointer WHERE slot = 1"
            ).fetchone()
        assert r is not None
        return {
            "active_version": r[0],
            "previous_version": r[1],
            "canary_version": r[2],
            "canary_pct": int(r[3] or 0),
            "shadow_version": r[4],
            "updated_at": float(r[5]),
        }

    def get_release(self, version: str) -> ReleaseSpec:
        with contextlib.closing(self._connect()) as conn:
            r = conn.execute(
                "SELECT version, system_prompt, config_json, checksum_sha256, eval_pass_pct, asr_pct, created_at "
                "FROM release_versions WHERE version = ?",
                (version,),
            ).fetchone()
        if r is None:
            raise KeyError(f"Release version '{version}' not found")
        return ReleaseSpec(
            version=r[0],
            system_prompt=r[1],
            config=json.loads(r[2]),
            checksum_sha256=r[3],
            eval_pass_pct=float(r[4]),
            asr_pct=float(r[5]),
            created_at=float(r[6]),
        )

    def resolve_for_session(self, session_id: str) -> tuple[ReleaseSpec, ReleaseSpec | None]:
        """Returns `(serving_release, optional_shadow_release)` using deterministic session canary bucketing."""
        ptr = self.get_pointer_state()
        serving_ver = ptr["active_version"]
        if ptr["canary_version"] and ptr["canary_pct"] > 0:
            bucket = int(hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:8], 16) % 100
            if bucket < ptr["canary_pct"]:
                serving_ver = ptr["canary_version"]
        serving_spec = self.get_release(serving_ver)
        shadow_spec = self.get_release(ptr["shadow_version"]) if ptr["shadow_version"] else None
        return serving_spec, shadow_spec

    def record_shadow_comparison(self, *, session_id: str, prod_ver: str, shadow_ver: str, shadow_latency_ms: float) -> None:
        with self._lock:
            self._shadow_logs.append(
                {
                    "ts": time.time(),
                    "session_id": session_id,
                    "prod_version": prod_ver,
                    "shadow_version": shadow_ver,
                    "shadow_latency_ms": shadow_latency_ms,
                }
            )

    def shadow_runs_count(self) -> int:
        with self._lock:
            return len(self._shadow_logs)

    def deploy_release(
        self,
        *,
        project_root: Path,
        version: str,
        system_prompt: str,
        config: dict[str, Any] | None = None,
        canary_pct: int = 0,
        shadow_only: bool = False,
        eval_runner: Callable[..., Any] | None = None,
    ) -> DeploymentResult:
        """
        1-Command CI-Gated Release Deploy:
        Runs Ch 13 + Ch 14 eval scorecard before allowing any prompt/config into canary, shadow, or production.
        """
        cfg = config or {"cheap_model": "claude-haiku-4-5", "strong_model": "claude-sonnet-5-5"}
        p_low = system_prompt.lower()
        is_broken = any(m in p_low for m in _BAD_PROMPT_MARKERS) or len(system_prompt.strip()) < 25

        runner_fn = eval_runner or run_desk_eval
        eval_report = runner_fn(
            project_root=project_root,
            suite="smoke",
            trials=3,
            broken_prompt=is_broken,
            fail_under=90.0,
            max_asr=0.0,
            verify_zero_pii=True,
        )

        ptr_before = self.get_pointer_state()
        if not eval_report.ci_gate_passed:
            return DeploymentResult(
                deployed=False,
                active_version=ptr_before["active_version"],
                candidate_version=version,
                blocked_reason=(
                    f"CI_EVAL_GATE_BLOCKED: pass_every_time={eval_report.pass_every_time_pct}%, "
                    f"asr={eval_report.asr_after_pct}% — active version remains '{ptr_before['active_version']}'"
                ),
                eval_pass_pct=eval_report.pass_every_time_pct,
                asr_pct=eval_report.asr_after_pct,
                canary_pct=ptr_before["canary_pct"],
                shadow_version=ptr_before["shadow_version"],
            )

        now = time.time()
        chk = hashlib.sha256((system_prompt + json.dumps(cfg, sort_keys=True)).encode("utf-8")).hexdigest()
        with self._lock, contextlib.closing(self._connect()) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO release_versions VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    version,
                    system_prompt,
                    json.dumps(cfg),
                    chk,
                    eval_report.pass_every_time_pct,
                    eval_report.asr_after_pct,
                    now,
                ),
            )
            if shadow_only:
                conn.execute(
                    "UPDATE deployment_pointer SET shadow_version = ?, updated_at = ? WHERE slot = 1",
                    (version, now),
                )
            elif 0 < canary_pct < 100:
                conn.execute(
                    "UPDATE deployment_pointer SET canary_version = ?, canary_pct = ?, shadow_version = ?, updated_at = ? WHERE slot = 1",
                    (version, canary_pct, version, now),
                )
            else:
                conn.execute(
                    """
                    UPDATE deployment_pointer
                    SET previous_version = active_version,
                        active_version = ?,
                        canary_version = NULL,
                        canary_pct = 0,
                        shadow_version = NULL,
                        updated_at = ?
                    WHERE slot = 1
                    """,
                    (version, now),
                )
            conn.commit()

        ptr_after = self.get_pointer_state()
        return DeploymentResult(
            deployed=True,
            active_version=ptr_after["active_version"],
            candidate_version=version,
            blocked_reason=None,
            eval_pass_pct=eval_report.pass_every_time_pct,
            asr_pct=eval_report.asr_after_pct,
            canary_pct=ptr_after["canary_pct"],
            shadow_version=ptr_after["shadow_version"],
        )

    def rollback_one_step(self) -> dict[str, Any]:
        """Atomically rolls back to `previous_version` (and clears any faulty canary/shadow) in <10ms."""
        t0 = time.perf_counter()
        with self._lock, contextlib.closing(self._connect()) as conn:
            ptr = self.get_pointer_state()
            target = ptr["previous_version"] or "v1.0.0"
            reverted_from = ptr["canary_version"] or ptr["active_version"]
            conn.execute(
                """
                UPDATE deployment_pointer
                SET active_version = ?,
                    canary_version = NULL,
                    canary_pct = 0,
                    shadow_version = NULL,
                    updated_at = ?
                WHERE slot = 1
                """,
                (target, time.time()),
            )
            conn.commit()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "rolled_back": True,
            "from_version": reverted_from,
            "active_version": target,
            "rollback_latency_ms": elapsed_ms,
        }