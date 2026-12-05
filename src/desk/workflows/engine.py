from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

WorkflowStatus = Literal[
    "RUNNING",
    "WAITING_FOR_APPROVAL",
    "COMPLETED",
    "REJECTED",
    "FAILED",
]
HumanAction = Literal["approve", "reject", "edit"]

END_NODE = "__END__"


def make_workflow_id(prefix: str = "wf_ref") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{ts}_{uuid.uuid4().hex[:6]}"


def make_idempotency_key(namespace: str, workflow_id: str, entity_id: str) -> str:
    digest = hashlib.sha256(f"{namespace}:{workflow_id}:{entity_id}".encode("utf-8")).hexdigest()[:20]
    return f"idem_{namespace}_{digest}"


class SuspendForApproval(Exception):
    """Raised by a HITL node to persist state and release the worker process immediately."""

    def __init__(
        self,
        order_id: str,
        customer: str,
        requested_amount_inr: float,
        reason: str,
    ) -> None:
        super().__init__(reason)
        self.order_id = order_id
        self.customer = customer
        self.requested_amount_inr = requested_amount_inr
        self.reason = reason


@dataclass
class NodeExecutionContext:
    workflow_id: str
    node_name: str
    attempt: int
    engine: DurableStateGraphEngine

    def run_idempotent(self, idempotency_key: str, fn: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        """Execute side-effecting callable at most once across crashes and duplicate resumes."""
        return self.engine.execute_idempotent(
            workflow_id=self.workflow_id,
            node_name=self.node_name,
            idempotency_key=idempotency_key,
            fn=fn,
        )


NodeHandler = Callable[[dict[str, Any], NodeExecutionContext], dict[str, Any]]
RouterHandler = Callable[[dict[str, Any]], str]


@dataclass
class NodeSpec:
    name: str
    handler: NodeHandler
    max_retries: int = 3
    base_backoff_s: float = 0.25


@dataclass
class WorkflowRunSnapshot:
    workflow_id: str
    workflow_type: str
    status: WorkflowStatus
    current_node: str
    state: dict[str, Any]
    error_message: str | None
    created_at: str
    updated_at: str
    step_sequence: list[str] = field(default_factory=list)


class DurableStateGraphEngine:
    """Explicit state-graph workflow engine persisted in SQLite with retries, HITL, and idempotency."""

    def __init__(self, db_path: Path, workflow_type: str = "meridian_refund_v1") -> None:
        self.db_path = db_path
        self.workflow_type = workflow_type
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.nodes: dict[str, NodeSpec] = {}
        self.static_edges: dict[str, str] = {}
        self.conditional_edges: dict[str, tuple[RouterHandler, dict[str, str]]] = {}
        self.entry_node: str = ""
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    workflow_id TEXT PRIMARY KEY,
                    workflow_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_node TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workflow_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    from_node TEXT NOT NULL,
                    to_node TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    attempt INTEGER NOT NULL DEFAULT 1,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    idempotency_key TEXT,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_approvals (
                    workflow_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    customer TEXT NOT NULL,
                    requested_amount_inr REAL NOT NULL,
                    status TEXT NOT NULL,
                    approved_amount_inr REAL,
                    actor TEXT,
                    note TEXT,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                );

                CREATE TABLE IF NOT EXISTS idempotency_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def add_node(
        self,
        name: str,
        handler: NodeHandler,
        max_retries: int = 3,
        base_backoff_s: float = 0.25,
    ) -> None:
        self.nodes[name] = NodeSpec(
            name=name,
            handler=handler,
            max_retries=max_retries,
            base_backoff_s=base_backoff_s,
        )

    def set_entry_point(self, node_name: str) -> None:
        self.entry_node = node_name

    def add_edge(self, src: str, dst: str) -> None:
        self.static_edges[src] = dst

    def add_conditional_edges(
        self,
        src: str,
        router: RouterHandler,
        mapping: dict[str, str],
    ) -> None:
        self.conditional_edges[src] = (router, mapping)

    def _next_seq(self, conn: sqlite3.Connection, workflow_id: str) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM workflow_transitions WHERE workflow_id = ?",
            (workflow_id,),
        ).fetchone()
        return int(row["max_seq"]) + 1

    def _log_transition(
        self,
        workflow_id: str,
        from_node: str,
        to_node: str,
        event_type: str,
        attempt: int = 1,
        duration_ms: float = 0.0,
        idempotency_key: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            seq = self._next_seq(conn, workflow_id)
            conn.execute(
                """
                INSERT INTO workflow_transitions
                    (workflow_id, seq, from_node, to_node, event_type, attempt, duration_ms, idempotency_key, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workflow_id,
                    seq,
                    from_node,
                    to_node,
                    event_type,
                    attempt,
                    round(duration_ms, 2),
                    idempotency_key,
                    json.dumps(detail or {}, ensure_ascii=False),
                    now_iso,
                ),
            )
            conn.commit()

    def _save_run_state(
        self,
        workflow_id: str,
        status: WorkflowStatus,
        current_node: str,
        state: dict[str, Any],
        error_message: str | None = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT workflow_id FROM workflow_runs WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
            state_str = json.dumps(state, ensure_ascii=False)
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO workflow_runs
                        (workflow_id, workflow_type, status, current_node, state_json, error_message, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        workflow_id,
                        self.workflow_type,
                        status,
                        current_node,
                        state_str,
                        error_message,
                        now_iso,
                        now_iso,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE workflow_runs
                    SET status = ?, current_node = ?, state_json = ?, error_message = ?, updated_at = ?
                    WHERE workflow_id = ?
                    """,
                    (status, current_node, state_str, error_message, now_iso, workflow_id),
                )
            conn.commit()

    def execute_idempotent(
        self,
        workflow_id: str,
        node_name: str,
        idempotency_key: str,
        fn: Callable[[], dict[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM idempotency_ledger WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if row is not None:
                cached = json.loads(str(row["result_json"]))
                self._log_transition(
                    workflow_id=workflow_id,
                    from_node=node_name,
                    to_node=node_name,
                    event_type="IDEMPOTENT_REPLAY",
                    idempotency_key=idempotency_key,
                    detail={"replayed": True, "cached_result": cached},
                )
                return cached, True

        fresh_result = fn()
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO idempotency_ledger
                    (idempotency_key, workflow_id, node_name, result_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    workflow_id,
                    node_name,
                    json.dumps(fresh_result, ensure_ascii=False),
                    now_iso,
                ),
            )
            conn.commit()
        return fresh_result, False

    def start(
        self,
        initial_state: dict[str, Any],
        workflow_id: str | None = None,
    ) -> WorkflowRunSnapshot:
        if not self.entry_node:
            raise RuntimeError("Entry node is not configured on DurableStateGraphEngine.")
        wf_id = workflow_id or make_workflow_id()

        existing = self.get_snapshot(wf_id)
        if existing is not None:
            if existing.status in {"COMPLETED", "REJECTED", "WAITING_FOR_APPROVAL"}:
                return existing
            return self._drive(wf_id, existing.current_node, existing.state)

        state = {"workflow_id": wf_id, **initial_state}
        self._save_run_state(wf_id, "RUNNING", self.entry_node, state)
        self._log_transition(
            workflow_id=wf_id,
            from_node="__START__",
            to_node=self.entry_node,
            event_type="WORKFLOW_START",
            detail={"workflow_type": self.workflow_type},
        )
        return self._drive(wf_id, self.entry_node, state)

    def resume_from_checkpoint(self, workflow_id: str) -> WorkflowRunSnapshot:
        snap = self.get_snapshot(workflow_id)
        if snap is None:
            raise KeyError(f"Workflow '{workflow_id}' not found.")
        if snap.status in {"COMPLETED", "REJECTED", "WAITING_FOR_APPROVAL"}:
            return snap
        return self._drive(workflow_id, snap.current_node, snap.state)

    def submit_human_decision(
        self,
        workflow_id: str,
        action: HumanAction,
        edited_amount_inr: float | None = None,
        actor: str = "ops.manager@meridian.in",
        note: str = "",
    ) -> WorkflowRunSnapshot:
        snap = self.get_snapshot(workflow_id)
        if snap is None:
            raise KeyError(f"Workflow '{workflow_id}' not found.")

        # Idempotent handling if duplicate approval/webhook arrives after completion
        if snap.status in {"COMPLETED", "REJECTED"}:
            self._log_transition(
                workflow_id=workflow_id,
                from_node=snap.current_node,
                to_node=snap.current_node,
                event_type="IDEMPOTENT_DECISION_IGNORED",
                detail={"reason": f"Workflow already in terminal state '{snap.status}'", "actor": actor},
            )
            return snap

        if snap.status != "WAITING_FOR_APPROVAL":
            raise ValueError(
                f"Workflow '{workflow_id}' is in status '{snap.status}', not 'WAITING_FOR_APPROVAL'."
            )

        clean_action = action.strip().lower()
        if clean_action not in {"approve", "reject", "edit"}:
            raise ValueError(f"Invalid human decision action '{action}'. Expected approve, reject, or edit.")

        req_amt = float(snap.state.get("requested_amount_inr", 0.0))
        if clean_action == "edit":
            if edited_amount_inr is None or float(edited_amount_inr) <= 0:
                raise ValueError("Action 'edit' requires a positive edited_amount_inr.")
            if float(edited_amount_inr) > 10000.0:
                raise ValueError("Edited amount cannot exceed Operations Manager ₹10,000 cap (POL-FIN-2026).")
            final_amt = round(float(edited_amount_inr), 2)
            approval_status = "EDITED"
        elif clean_action == "approve":
            final_amt = round(req_amt, 2)
            approval_status = "APPROVED"
        else:
            final_amt = 0.0
            approval_status = "REJECTED"

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE workflow_approvals
                SET status = ?, approved_amount_inr = ?, actor = ?, note = ?, decided_at = ?
                WHERE workflow_id = ?
                """,
                (approval_status, final_amt, actor.strip(), note.strip(), now_iso, workflow_id),
            )
            conn.commit()

        updated_state = dict(snap.state)
        updated_state["human_decision"] = {
            "action": clean_action,
            "approved_amount_inr": final_amt,
            "previous_requested_inr": req_amt,
            "actor": actor.strip(),
            "note": note.strip(),
            "decided_at": now_iso,
        }

        self._log_transition(
            workflow_id=workflow_id,
            from_node=snap.current_node,
            to_node=snap.current_node,
            event_type="HUMAN_DECISION",
            detail=updated_state["human_decision"],
        )
        self._save_run_state(workflow_id, "RUNNING", snap.current_node, updated_state)
        return self._drive(workflow_id, snap.current_node, updated_state)

    def _resolve_next_node(self, current_node: str, state: dict[str, Any]) -> tuple[str, str]:
        if current_node in self.conditional_edges:
            router_fn, mapping = self.conditional_edges[current_node]
            route_key = router_fn(state)
            if route_key not in mapping:
                raise RuntimeError(
                    f"Router at '{current_node}' returned unknown key '{route_key}'. Valid: {list(mapping.keys())}"
                )
            return mapping[route_key], route_key
        if current_node in self.static_edges:
            return self.static_edges[current_node], "direct"
        return END_NODE, "implicit_end"

    def _drive(
        self,
        workflow_id: str,
        start_node: str,
        state: dict[str, Any],
    ) -> WorkflowRunSnapshot:
        curr = start_node

        while curr != END_NODE:
            if curr not in self.nodes:
                raise RuntimeError(f"Unknown workflow node '{curr}'.")
            spec = self.nodes[curr]

            attempt = 0
            node_out: dict[str, Any] | None = None
            t0 = time.perf_counter()

            while True:
                attempt += 1
                ctx = NodeExecutionContext(
                    workflow_id=workflow_id,
                    node_name=curr,
                    attempt=attempt,
                    engine=self,
                )
                try:
                    t_call = time.perf_counter()
                    updates = spec.handler(state, ctx)
                    dur_ms = (time.perf_counter() - t_call) * 1000.0
                    node_out = updates or {}
                    break
                except SuspendForApproval as sus:
                    now_iso = datetime.now(timezone.utc).isoformat()
                    with self._connect() as conn:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO workflow_approvals
                                (workflow_id, order_id, customer, requested_amount_inr, status, approved_amount_inr, actor, note, created_at, decided_at)
                            VALUES (?, ?, ?, ?, 'PENDING', NULL, NULL, ?, ?, NULL)
                            """,
                            (
                                workflow_id,
                                sus.order_id,
                                sus.customer,
                                round(float(sus.requested_amount_inr), 2),
                                sus.reason,
                                now_iso,
                            ),
                        )
                        conn.commit()

                    self._save_run_state(workflow_id, "WAITING_FOR_APPROVAL", curr, state)
                    self._log_transition(
                        workflow_id=workflow_id,
                        from_node=curr,
                        to_node=curr,
                        event_type="SUSPENDED_HITL",
                        attempt=attempt,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        detail={
                            "order_id": sus.order_id,
                            "customer": sus.customer,
                            "requested_amount_inr": sus.requested_amount_inr,
                            "reason": sus.reason,
                        },
                    )
                    snap = self.get_snapshot(workflow_id)
                    assert snap is not None
                    return snap
                except Exception as exc:
                    if attempt >= spec.max_retries:
                        self._save_run_state(workflow_id, "FAILED", curr, state, error_message=str(exc))
                        self._log_transition(
                            workflow_id=workflow_id,
                            from_node=curr,
                            to_node=END_NODE,
                            event_type="WORKFLOW_ERROR",
                            attempt=attempt,
                            duration_ms=(time.perf_counter() - t0) * 1000.0,
                            detail={"error": str(exc)},
                        )
                        raise
                    backoff_s = spec.base_backoff_s * (2 ** (attempt - 1))
                    self._log_transition(
                        workflow_id=workflow_id,
                        from_node=curr,
                        to_node=curr,
                        event_type="NODE_RETRY",
                        attempt=attempt,
                        detail={"error": str(exc), "backoff_s": backoff_s},
                    )
                    time.sleep(backoff_s)

            assert node_out is not None
            idem_key = node_out.pop("_idempotency_key", None)
            trace_meta = node_out.pop("_trace_detail", {})
            state = {**state, **node_out}

            next_node, route_label = self._resolve_next_node(curr, state)
            self._save_run_state(workflow_id, "RUNNING", next_node, state)
            self._log_transition(
                workflow_id=workflow_id,
                from_node=curr,
                to_node=next_node,
                event_type="NODE_COMPLETE",
                attempt=attempt,
                duration_ms=dur_ms,
                idempotency_key=idem_key,
                detail={"route": route_label, **trace_meta},
            )
            curr = next_node

        terminal_status: WorkflowStatus = (
            "REJECTED"
            if str(state.get("decision_outcome", "")).endswith("rejected")
            else "COMPLETED"
        )
        self._save_run_state(workflow_id, terminal_status, END_NODE, state)
        self._log_transition(
            workflow_id=workflow_id,
            from_node=END_NODE,
            to_node=END_NODE,
            event_type="WORKFLOW_COMPLETE",
            detail={
                "final_status": terminal_status,
                "decision_outcome": state.get("decision_outcome"),
                "effective_amount_inr": state.get("effective_amount_inr", 0.0),
                "refund_id": state.get("refund_id"),
                "outbox_file": state.get("outbox_file"),
            },
        )
        snap = self.get_snapshot(workflow_id)
        assert snap is not None
        return snap

    def get_step_sequence(self, workflow_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT from_node, event_type
                FROM workflow_transitions
                WHERE workflow_id = ? AND event_type IN ('NODE_COMPLETE', 'SUSPENDED_HITL')
                ORDER BY seq ASC
                """,
                (workflow_id,),
            ).fetchall()
        seq: list[str] = []
        for r in rows:
            node = str(r["from_node"])
            ev = str(r["event_type"])
            # Avoid duplicating await_human_approval when it suspends and later completes
            if ev == "NODE_COMPLETE" and seq and seq[-1] == node:
                continue
            seq.append(node)
        return seq

    def get_snapshot(self, workflow_id: str) -> WorkflowRunSnapshot | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workflow_runs WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
        if row is None:
            return None
        return WorkflowRunSnapshot(
            workflow_id=str(row["workflow_id"]),
            workflow_type=str(row["workflow_type"]),
            status=str(row["status"]),  # type: ignore[arg-type]
            current_node=str(row["current_node"]),
            state=json.loads(str(row["state_json"])),
            error_message=row["error_message"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            step_sequence=self.get_step_sequence(workflow_id),
        )

    def get_transitions(self, workflow_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workflow_transitions WHERE workflow_id = ? ORDER BY seq ASC",
                (workflow_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["detail"] = json.loads(str(item.pop("detail_json", "{}")))
            out.append(item)
        return out

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.workflow_id, r.status, r.current_node, r.state_json, r.updated_at,
                       a.status AS approval_status, a.requested_amount_inr, a.approved_amount_inr, a.actor
                FROM workflow_runs r
                LEFT JOIN workflow_approvals a ON r.workflow_id = a.workflow_id
                ORDER BY r.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            st = json.loads(str(r["state_json"]))
            result.append(
                {
                    "workflow_id": str(r["workflow_id"]),
                    "status": str(r["status"]),
                    "current_node": str(r["current_node"]),
                    "order_id": st.get("order_id", "-"),
                    "customer": st.get("customer", "-"),
                    "requested_inr": st.get("requested_amount_inr", 0.0),
                    "effective_inr": st.get("effective_amount_inr", 0.0),
                    "approval_status": r["approval_status"] or "-",
                    "actor": r["actor"] or "-",
                    "updated_at": str(r["updated_at"])[:19],
                }
            )
        return result

    def format_timeline(self, workflow_id: str) -> str:
        snap = self.get_snapshot(workflow_id)
        if snap is None:
            return f"Workflow '{workflow_id}' not found."
        transitions = self.get_transitions(workflow_id)
        st = snap.state

        header = [
            f"Workflow Timeline: {snap.workflow_id} [{snap.status}]",
            f"  Order: {st.get('order_id', '-')} ({st.get('customer', '-')}) | "
            f"Requested: ₹{float(st.get('requested_amount_inr', 0.0)):,.2f} | "
            f"Final Effective: ₹{float(st.get('effective_amount_inr', 0.0)):,.2f} | "
            f"Outcome: {st.get('decision_outcome', 'pending')}",
            f"  Step Order: {' -> '.join(snap.step_sequence)}",
            "  Transitions:",
        ]
        for tr in transitions:
            ts = str(tr["created_at"])[11:23]
            idem = f" | idem={tr['idempotency_key']}" if tr.get("idempotency_key") else ""
            att = f" (attempt {tr['attempt']})" if int(tr["attempt"]) > 1 else ""
            det_str = json.dumps(tr["detail"], ensure_ascii=False)
            if len(det_str) > 115:
                det_str = det_str[:112] + "..."
            header.append(
                f"    [{int(tr['seq']):02d}] {ts}Z | {tr['event_type']:<20} | "
                f"{tr['from_node']} -> {tr['to_node']}{att} | {float(tr['duration_ms']):6.1f}ms{idem} | {det_str}"
            )
        return "\n".join(header)