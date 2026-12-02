from __future__ import annotations

import ast
import csv
import operator
import os
import re
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from desk.rag.indexer import ingest_advanced_knowledge
from desk.rag.retriever import AdvancedRAGRetriever


class ToolExecutionError(Exception):
    """Expected operational error converted into a structured tool error result for the model."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Any] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
}


def _reference_today() -> date:
    override = os.getenv("DESK_REFERENCE_DATE", "").strip()
    if override:
        try:
            return date.fromisoformat(override)
        except ValueError:
            pass
    return date.today()


def _load_catalog_rows(data_dir: Path) -> list[dict[str, Any]]:
    catalog_path = data_dir / "catalog.csv"
    if not catalog_path.exists():
        raise ToolExecutionError("CATALOG_MISSING", f"Catalog file not found at {catalog_path}")

    rows: list[dict[str, Any]] = []
    with catalog_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "sku": row["sku"].strip().upper(),
                    "name": row["name"].strip(),
                    "category": row["category"].strip(),
                    "unit_price": float(row["unit_price"]),
                    "stock": int(row["stock"]),
                    "specs": row["specs"].strip(),
                }
            )
    return rows


def get_order(data_dir: Path, order_id: str) -> dict[str, Any]:
    """Fetch a single order header and all line items from orders.db by exact order_id."""
    clean_id = order_id.strip().upper()
    if not clean_id:
        raise ToolExecutionError("INVALID_ORDER_ID", "order_id cannot be empty.")

    db_path = data_dir / "orders.db"
    if not db_path.exists():
        raise ToolExecutionError("DATABASE_MISSING", f"Orders database not found at {db_path}")

    catalog_names = {r["sku"]: r["name"] for r in _load_catalog_rows(data_dir)}

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, customer, status, order_date, promised_date, shipped_date, carrier, total, notes
            FROM orders
            WHERE UPPER(id) = ?
            """,
            (clean_id,),
        )
        order_row = cur.fetchone()
        if order_row is None:
            raise ToolExecutionError(
                "ORDER_NOT_FOUND",
                f"Order '{clean_id}' was not found in Meridian's orders database.",
            )

        cur.execute(
            """
            SELECT sku, quantity, unit_price, line_total
            FROM order_items
            WHERE UPPER(order_id) = ?
            ORDER BY id ASC
            """,
            (clean_id,),
        )
        item_rows = cur.fetchall()
    finally:
        conn.close()

    promised_dt = date.fromisoformat(str(order_row["promised_date"]))
    status_str = str(order_row["status"])
    days_past_promised = 0
    if status_str not in {"delivered", "cancelled"}:
        days_past_promised = max(0, (_reference_today() - promised_dt).days)

    line_items = [
        {
            "sku": str(r["sku"]),
            "product_name": catalog_names.get(str(r["sku"]).upper(), "Unknown Product"),
            "quantity": int(r["quantity"]),
            "billed_unit_price_inr": float(r["unit_price"]),
            "line_total_inr": float(r["line_total"]),
        }
        for r in item_rows
    ]

    return {
        "ok": True,
        "order_id": str(order_row["id"]),
        "customer": str(order_row["customer"]),
        "status": status_str,
        "order_date": str(order_row["order_date"]),
        "promised_date": str(order_row["promised_date"]),
        "shipped_date": order_row["shipped_date"],
        "days_past_promised": days_past_promised,
        "carrier": str(order_row["carrier"]),
        "total_inr": float(order_row["total"]),
        "notes": str(order_row["notes"] or ""),
        "line_items": line_items,
    }


def list_orders(
    data_dir: Path,
    customer: str | None = None,
    status: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """List order headers filtered by customer name and/or order status (call get_order for line items)."""
    db_path = data_dir / "orders.db"
    if not db_path.exists():
        raise ToolExecutionError("DATABASE_MISSING", f"Orders database not found at {db_path}")

    clauses: list[str] = []
    params: list[Any] = []
    if customer and customer.strip():
        clauses.append("LOWER(customer) LIKE ?")
        params.append(f"%{customer.strip().lower()}%")
    if status and status.strip():
        clauses.append("LOWER(status) = ?")
        params.append(status.strip().lower())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    capped_limit = min(max(1, limit), 50)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
            SELECT id, customer, status, order_date, promised_date, shipped_date, carrier, total, notes
            FROM orders
            {where_sql}
            ORDER BY order_date DESC, id ASC
            LIMIT ?
            """,
            (*params, capped_limit),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    today = _reference_today()
    summaries: list[dict[str, Any]] = []
    for r in rows:
        promised_dt = date.fromisoformat(str(r["promised_date"]))
        st = str(r["status"])
        days_overdue = max(0, (today - promised_dt).days) if st not in {"delivered", "cancelled"} else 0
        summaries.append(
            {
                "order_id": str(r["id"]),
                "customer": str(r["customer"]),
                "status": st,
                "order_date": str(r["order_date"]),
                "promised_date": str(r["promised_date"]),
                "shipped_date": r["shipped_date"],
                "days_past_promised": days_overdue,
                "carrier": str(r["carrier"]),
                "total_inr": float(r["total"]),
                "notes": str(r["notes"] or ""),
            }
        )

    return {
        "ok": True,
        "count": len(summaries),
        "orders": summaries,
        "hint": "Order summaries omit SKU line_items. Call get_order(order_id) to inspect line items on a specific order.",
    }


def search_catalog(
    data_dir: Path,
    query: str,
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Search catalog.csv by SKU/name/specs keywords and structured category/price/stock filters."""
    rows = _load_catalog_rows(data_dir)
    active_filters = filters or {}

    cat_filter = str(active_filters.get("category") or "").strip().lower()
    min_price = active_filters.get("min_price")
    max_price = active_filters.get("max_price")
    in_stock_only = bool(active_filters.get("in_stock_only", False))

    filtered: list[dict[str, Any]] = []
    for r in rows:
        if cat_filter and r["category"].lower() != cat_filter:
            continue
        if min_price is not None and r["unit_price"] < float(min_price):
            continue
        if max_price is not None and r["unit_price"] > float(max_price):
            continue
        if in_stock_only and r["stock"] <= 0:
            continue
        filtered.append(r)

    q_clean = query.strip().lower()
    if not q_clean or q_clean == "*":
        matches = filtered[:10]
    else:
        q_tokens = [tok for tok in q_clean.replace("-", " ").split() if tok]
        scored: list[tuple[float, dict[str, Any]]] = []
        for r in filtered:
            haystack = f"{r['sku']} {r['name']} {r['category']} {r['specs']}".lower()
            score = 0.0
            if q_clean == r["sku"].lower():
                score += 100.0
            elif q_clean in r["sku"].lower():
                score += 40.0
            if q_clean in r["name"].lower():
                score += 25.0
            for tok in q_tokens:
                if tok in haystack:
                    score += 5.0
            if score > 0.0:
                scored.append((score, r))
        scored.sort(key=lambda pair: (pair[0], pair[1]["stock"] > 0), reverse=True)
        matches = [r for _, r in scored[:10]]

    return {
        "ok": True,
        "query": query,
        "filters_applied": active_filters,
        "match_count": len(matches),
        "products": [
            {
                "sku": m["sku"],
                "name": m["name"],
                "category": m["category"],
                "unit_price_inr": m["unit_price"],
                "stock": m["stock"],
                "in_stock": m["stock"] > 0,
                "specs": m["specs"],
            }
            for m in matches
        ],
    }


def check_stock(data_dir: Path, sku: str) -> dict[str, Any]:
    """Return live warehouse stock quantity and unit price for an exact catalog SKU."""
    clean_sku = sku.strip().upper()
    if not clean_sku:
        raise ToolExecutionError("INVALID_SKU", "sku cannot be empty.")

    for r in _load_catalog_rows(data_dir):
        if r["sku"] == clean_sku:
            return {
                "ok": True,
                "sku": r["sku"],
                "name": r["name"],
                "category": r["category"],
                "stock": r["stock"],
                "in_stock": r["stock"] > 0,
                "unit_price_inr": r["unit_price"],
            }

    raise ToolExecutionError(
        "SKU_NOT_FOUND",
        f"SKU '{clean_sku}' does not exist in Meridian's product catalog. Use search_catalog to find valid SKUs.",
    )


def _eval_ast_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolExecutionError(
                "UNSAFE_EXPRESSION",
                f"Only numeric constants (int/float) are allowed, got {type(node.value).__name__}.",
            )
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolExecutionError("UNSAFE_EXPRESSION", f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ToolExecutionError("UNSAFE_EXPRESSION", f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolExecutionError("UNSAFE_EXPRESSION", f"Exponent {right} exceeds safety limit of 100.")
        try:
            return op_fn(left, right)
        except ZeroDivisionError as exc:
            raise ToolExecutionError("DIVISION_BY_ZERO", "Arithmetic division by zero.") from exc

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS:
            fn_label = getattr(node.func, "id", type(node.func).__name__)
            raise ToolExecutionError(
                "UNSAFE_EXPRESSION",
                f"Function '{fn_label}' is forbidden. Allowed functions: round, min, max, abs.",
            )
        if node.keywords:
            raise ToolExecutionError("UNSAFE_EXPRESSION", "Keyword arguments are not permitted in calculate().")
        eval_args = [_eval_ast_node(arg) for arg in node.args]
        return _SAFE_MATH_FUNCS[node.func.id](*eval_args)

    raise ToolExecutionError(
        "UNSAFE_EXPRESSION",
        f"Disallowed syntax construct '{type(node).__name__}' in arithmetic expression.",
    )


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a pure mathematical arithmetic expression via AST inspection (zero eval)."""
    cleaned = expression.strip()
    if not cleaned:
        raise ToolExecutionError("INVALID_EXPRESSION", "expression cannot be empty.")
    if len(cleaned) > 300:
        raise ToolExecutionError("INVALID_EXPRESSION", "expression exceeds maximum length of 300 characters.")

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ToolExecutionError(
            "INVALID_EXPRESSION",
            f"Invalid arithmetic syntax in '{cleaned}': {exc.msg}. Pass plain numbers without currency symbols or thousand-commas.",
        ) from exc

    raw_val = _eval_ast_node(parsed)
    numeric_val = float(raw_val)
    rounded_2dp = round(numeric_val, 2)

    return {
        "ok": True,
        "expression": cleaned,
        "result": int(raw_val) if isinstance(raw_val, int) else numeric_val,
        "rounded_2dp": rounded_2dp,
        "formatted_inr": f"₹{rounded_2dp:,.2f}",
    }


def search_policies(
    data_dir: Path,
    query: str,
    retriever: AdvancedRAGRetriever | None = None,
) -> dict[str, Any]:
    """Retrieve and rerank the top governing policy chunks (with effective-date resolution) from Ch05 RAG."""
    clean_q = query.strip()
    if not clean_q:
        raise ToolExecutionError("INVALID_QUERY", "Policy search query cannot be empty.")

    active_retriever = retriever or AdvancedRAGRetriever(data_dir=data_dir)
    if active_retriever.count() == 0:
        ingest_advanced_knowledge(data_dir=data_dir, include_catalog=True)

    chunks, _ = active_retriever.retrieve(query=clean_q, top_k=15)
    policy_chunks = [c for c in chunks if c.metadata.get("source_type") == "policy"][:5]
    if not policy_chunks:
        policy_chunks = chunks[:5]

    return {
        "ok": True,
        "query": clean_q,
        "chunk_count": len(policy_chunks),
        "chunks": [
            {
                "citation": f"[{c.chunk_id}]",
                "chunk_id": c.chunk_id,
                "doc_id": c.metadata.get("doc_id", ""),
                "effective_date": c.metadata.get("effective_date", ""),
                "supersedes": c.supersedes_note or None,
                "text": c.text,
            }
            for c in policy_chunks
        ],
    }


def draft_email(
    data_dir: Path,
    to: str,
    subject: str,
    body: str,
) -> dict[str, Any]:
    """Save an outbound email draft to data_dir/outbox/ as a local file and send nothing externally."""
    clean_to = to.strip()
    clean_subject = subject.strip()
    clean_body = body.strip()

    if not clean_to:
        raise ToolExecutionError("INVALID_RECIPIENT", "Recipient 'to' field cannot be empty.")
    if not clean_subject:
        raise ToolExecutionError("INVALID_SUBJECT", "Email 'subject' field cannot be empty.")
    if not clean_body:
        raise ToolExecutionError("INVALID_BODY", "Email 'body' field cannot be empty.")

    outbox_dir = data_dir / "outbox"
    outbox_dir.mkdir(parents=True, exist_ok=True)

    now_utc = datetime.now(timezone.utc)
    ts_slug = now_utc.strftime("%Y%m%d_%H%M%S_%f")[:19]
    subj_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean_subject).strip("_")[:40] or "draft"

    file_name = f"{ts_slug}_{subj_slug}.md"
    file_path = outbox_dir / file_name
    counter = 1
    while file_path.exists():
        file_name = f"{ts_slug}_{subj_slug}_{counter}.md"
        file_path = outbox_dir / file_name
        counter += 1

    rendered = (
        f"To: {clean_to}\n"
        f"Subject: {clean_subject}\n"
        f"Created-UTC: {now_utc.isoformat()}\n"
        f"Delivery-Status: DRAFT_SAVED_LOCAL_ONLY (NOT SENT)\n"
        f"{'-' * 60}\n\n"
        f"{clean_body}\n"
    )
    encoded = rendered.encode("utf-8")
    file_path.write_bytes(encoded)

    return {
        "ok": True,
        "status": "draft_saved_to_outbox",
        "sent": False,
        "to": clean_to,
        "subject": clean_subject,
        "file_name": file_name,
        "file_path": str(file_path),
        "bytes_written": len(encoded),
    }