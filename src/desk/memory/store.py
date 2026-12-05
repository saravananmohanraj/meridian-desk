from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class CustomerMemoryStore:
    """SQLite-backed per-customer long-term memory with audit revisions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customer_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    customer_norm TEXT NOT NULL,
                    customer_display TEXT NOT NULL,
                    memory_key TEXT NOT NULL,
                    memory_value TEXT NOT NULL,
                    previous_value TEXT,
                    source TEXT NOT NULL DEFAULT 'conversation',
                    revision INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL,
                    UNIQUE(customer_norm, memory_key)
                )
                """
            )
            conn.commit()

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(text.strip().lower().split())

    def save_memory(
        self,
        customer: str,
        key: str,
        value: str,
        source: str = "conversation",
    ) -> dict[str, Any]:
        c_disp = customer.strip()
        c_norm = self._norm(customer)
        k_norm = self._norm(key).replace(" ", "_")
        val_clean = value.strip()
        if not c_norm or not k_norm or not val_clean:
            return {"ok": False, "error_code": "INVALID_MEMORY", "message": "customer, key, and value are required."}

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT memory_value, revision FROM customer_memories WHERE customer_norm = ? AND memory_key = ?",
                (c_norm, k_norm),
            ).fetchone()

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO customer_memories
                        (customer_norm, customer_display, memory_key, memory_value, previous_value, source, revision, updated_at)
                    VALUES (?, ?, ?, ?, NULL, ?, 1, ?)
                    """,
                    (c_norm, c_disp, k_norm, val_clean, source.strip() or "conversation", now_iso),
                )
                rev = 1
                prev = None
                action = "created"
            else:
                rev = int(existing["revision"]) + 1
                prev = str(existing["memory_value"])
                conn.execute(
                    """
                    UPDATE customer_memories
                    SET customer_display = ?, memory_value = ?, previous_value = ?, source = ?, revision = ?, updated_at = ?
                    WHERE customer_norm = ? AND memory_key = ?
                    """,
                    (c_disp, val_clean, prev, source.strip() or "conversation", rev, now_iso, c_norm, k_norm),
                )
                action = "overwritten"
            conn.commit()

        return {
            "ok": True,
            "action": action,
            "customer": c_disp,
            "key": k_norm,
            "value": val_clean,
            "previous_value": prev,
            "revision": rev,
            "updated_at": now_iso,
        }

    def update_memory(
        self,
        customer: str,
        key: str,
        value: str,
        reason: str = "",
    ) -> dict[str, Any]:
        source_label = f"update:{reason.strip()}" if reason.strip() else "update"
        res = self.save_memory(customer=customer, key=key, value=value, source=source_label)
        if res.get("ok"):
            res["action"] = "updated"
            res["reason"] = reason.strip()
        return res

    def recall_memories(
        self,
        customer: str,
        topic: str | None = None,
    ) -> dict[str, Any]:
        c_probe = self._norm(customer)
        if not c_probe:
            return {"ok": False, "error_code": "INVALID_CUSTOMER", "message": "customer name cannot be empty."}

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT customer_display, memory_key, memory_value, previous_value, source, revision, updated_at
                FROM customer_memories
                WHERE customer_norm LIKE ? OR ? LIKE ('%' || customer_norm || '%')
                ORDER BY updated_at DESC
                """,
                (f"%{c_probe}%", c_probe),
            ).fetchall()

        topic_clean = self._norm(topic) if topic else ""
        memories: list[dict[str, Any]] = []
        for r in rows:
            haystack = f"{r['memory_key']} {r['memory_value']}".lower()
            if topic_clean and not any(tok in haystack for tok in topic_clean.split()):
                continue
            memories.append(
                {
                    "customer": str(r["customer_display"]),
                    "key": str(r["memory_key"]),
                    "value": str(r["memory_value"]),
                    "previous_value": r["previous_value"],
                    "revision": int(r["revision"]),
                    "source": str(r["source"]),
                    "updated_at": str(r["updated_at"]),
                }
            )

        return {
            "ok": True,
            "customer_query": customer,
            "topic_filter": topic,
            "count": len(memories),
            "memories": memories,
        }

    def list_all(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT customer_display, memory_key, memory_value, previous_value, revision, updated_at
                FROM customer_memories
                ORDER BY customer_norm ASC, memory_key ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]