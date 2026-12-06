from __future__ import annotations

import csv
import json
import shutil
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlantedMismatch:
    order_id: str
    shard_index: int
    customer: str
    sku: str
    mismatch_type: str
    qty: int
    catalog_unit_inr: float
    billed_unit_inr: float
    expected_order_total_inr: float
    billed_order_total_inr: float
    delta_inr: float
    description: str


def load_catalog_map(catalog_csv_path: Path) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    with catalog_csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sku = str(row.get("sku") or "").strip()
            if not sku:
                continue
            catalog[sku] = {
                "sku": sku,
                "name": str(row.get("name") or row.get("product_name") or sku).strip(),
                "category": str(row.get("category") or "Industrial").strip(),
                "unit_price": round(float(row.get("unit_price") or row.get("price") or 0.0), 2),
                "stock_qty": int(float(row.get("stock_qty") or row.get("stock") or 0)),
            }
    return catalog


def _introspect_item_columns(conn: sqlite3.Connection) -> dict[str, str | None]:
    cols = [str(r[1]) for r in conn.execute("PRAGMA table_info(order_items)").fetchall()]
    col_set = set(cols)

    def _pick(candidates: tuple[str, ...]) -> str | None:
        for c in candidates:
            if c in col_set:
                return c
        return None

    return {
        "pk": _pick(("id", "rowid")),
        "order_id": _pick(("order_id",)) or "order_id",
        "sku": _pick(("sku", "item_sku")) or "sku",
        "qty": _pick(("quantity", "qty", "units")) or "quantity",
        "unit_price": _pick(("unit_price", "price", "rate")) or "unit_price",
        "line_total": _pick(("line_total", "subtotal", "total_price")),
    }


def prepare_500_order_audit_db(
    data_dir: Path,
    target_db_path: Path,
    manifest_path: Path | None = None,
) -> list[PlantedMismatch]:
    """Build an isolated 500-order audit DB with exact 10 planted pricing mismatches and policy violations."""
    target_db_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_dir / "orders.db", target_db_path)

    catalog = load_catalog_map(data_dir / "catalog.csv")
    industrial_skus = [
        s for s, info in sorted(catalog.items()) if float(info["unit_price"]) >= 900.0
    ]
    if not industrial_skus:
        industrial_skus = sorted(catalog.keys())

    conn = sqlite3.connect(target_db_path)
    conn.row_factory = sqlite3.Row
    try:
        ic = _introspect_item_columns(conn)
        qty_c = str(ic["qty"])
        price_c = str(ic["unit_price"])
        lt_c = ic["line_total"]

        orders = conn.execute(
            "SELECT id, customer, status, promised_date, total, notes FROM orders ORDER BY id ASC LIMIT 500"
        ).fetchall()

        # Step 1: Normalize all 500 baseline orders so catalog unit prices & totals are 100% clean
        for idx, ord_row in enumerate(orders):
            oid = str(ord_row["id"])
            cust = str(ord_row["customer"])
            items = conn.execute(
                f"SELECT rowid AS _rid, sku, {qty_c} AS qty, {price_c} AS uprice FROM order_items WHERE order_id = ?",
                (oid,),
            ).fetchall()

            if not items:
                fallback_sku = industrial_skus[idx % len(industrial_skus)]
                u_p = float(catalog[fallback_sku]["unit_price"])
                if lt_c:
                    conn.execute(
                        f"INSERT INTO order_items (order_id, sku, {qty_c}, {price_c}, {lt_c}) VALUES (?, ?, ?, ?, ?)",
                        (oid, fallback_sku, 5, u_p, round(5 * u_p, 2)),
                    )
                else:
                    conn.execute(
                        f"INSERT INTO order_items (order_id, sku, {qty_c}, {price_c}) VALUES (?, ?, ?, ?)",
                        (oid, fallback_sku, 5, u_p),
                    )
                order_sum = round(5 * u_p, 2)
            else:
                order_sum = 0.0
                for it in items:
                    sku = str(it["sku"])
                    q = max(1, int(it["qty"] or 1))
                    cat_p = float(catalog.get(sku, {}).get("unit_price") or float(it["uprice"] or 500.0))
                    line_val = round(q * cat_p, 2)
                    order_sum += line_val
                    if lt_c:
                        conn.execute(
                            f"UPDATE order_items SET {qty_c} = ?, {price_c} = ?, {lt_c} = ? WHERE rowid = ?",
                            (q, cat_p, line_val, int(it["_rid"])),
                        )
                    else:
                        conn.execute(
                            f"UPDATE order_items SET {qty_c} = ?, {price_c} = ? WHERE rowid = ?",
                            (q, cat_p, int(it["_rid"])),
                        )

            clean_note = str(ord_row["notes"] or "").strip()
            if cust != "TEST_ACCOUNT_QA" and str(ord_row["status"]) != "delayed":
                clean_note = "Standard quarterly B2B fulfillment."
            conn.execute(
                "UPDATE orders SET total = ?, notes = ? WHERE id = ?",
                (round(order_sum, 2), clean_note, oid),
            )

        # Step 2: Plant 4 explicit policy-violation orders (in addition to QA & >5d delayed orders)
        policy_plants = [
            ("MS-10041", "delayed", "Applied TIER-2 bulk volume discount stacked with 5% SLA delay credit on invoice."),
            ("MS-10155", "delivered", "Issued auto-approved ₹12,400 damaged-goods refund at hub desk without VP Finance approval."),
            ("MS-10265", "delayed", "Combined 10% bulk tier discount with 5% SLA delay credit per sales rep override."),
            ("MS-10344", "delivered", "Processed ₹11,800 goodwill refund directly without VP Finance sign-off."),
        ]
        for p_oid, p_status, p_note in policy_plants:
            conn.execute(
                "UPDATE orders SET status = ?, notes = ? WHERE id = ?",
                (p_status, p_note, p_oid),
            )

        # Step 3: Deterministically plant EXACTLY 10 Pricing Mismatches (1 per 50-order shard)
        specs: list[dict[str, Any]] = [
            {"order_id": "MS-10014", "shard": 0, "type": "unit_overcharge", "qty": 10, "mode": "add", "val": 250.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10063", "shard": 1, "type": "unauthorised_underbill", "qty": 8, "mode": "add", "val": -300.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10118", "shard": 2, "type": "stale_2025_list_price", "qty": 6, "mode": "mul", "val": 1.15, "note": "Billed from legacy rate sheet."},
            {"order_id": "MS-10172", "shard": 3, "type": "transposed_sku_rate", "qty": 10, "mode": "add", "val": 420.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10229", "shard": 4, "type": "invalid_bulk_tier_qty", "qty": 6, "mode": "mul", "val": 0.90, "note": "Applied 10% bulk tier discount on 6 units."},
            {"order_id": "MS-10284", "shard": 5, "type": "unit_overcharge", "qty": 12, "mode": "add", "val": 185.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10331", "shard": 6, "type": "unit_overcharge", "qty": 6, "mode": "add", "val": 550.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10388", "shard": 7, "type": "header_total_math_drift", "qty": 10, "mode": "header_add", "val": 1850.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10435", "shard": 8, "type": "unauthorised_underbill", "qty": 15, "mode": "add", "val": -220.0, "note": "Standard quarterly B2B fulfillment."},
            {"order_id": "MS-10482", "shard": 9, "type": "unit_overcharge", "qty": 10, "mode": "add", "val": 340.0, "note": "Standard quarterly B2B fulfillment."},
        ]

        planted: list[PlantedMismatch] = []
        for idx, sp in enumerate(specs):
            oid = sp["order_id"]
            ord_row = conn.execute("SELECT customer FROM orders WHERE id = ?", (oid,)).fetchone()
            cust = str(ord_row["customer"]) if ord_row else "Unknown"

            target_sku = industrial_skus[(idx * 7) % len(industrial_skus)]
            cat_unit = float(catalog[target_sku]["unit_price"])
            qty = int(sp["qty"])

            # Replace items on this target order with 1 crisp deterministic line item so expected vs billed is unambiguous
            conn.execute("DELETE FROM order_items WHERE order_id = ?", (oid,))

            expected_total = round(qty * cat_unit, 2)
            if sp["mode"] == "add":
                billed_unit = round(cat_unit + float(sp["val"]), 2)
                billed_total = round(qty * billed_unit, 2)
                desc = f"SKU {target_sku} billed at ₹{billed_unit:,.2f} vs catalog ₹{cat_unit:,.2f} ({qty} units)"
            elif sp["mode"] == "mul":
                billed_unit = round(cat_unit * float(sp["val"]), 2)
                billed_total = round(qty * billed_unit, 2)
                desc = f"SKU {target_sku} billed at ₹{billed_unit:,.2f} vs catalog ₹{cat_unit:,.2f} ({sp['type']}, qty={qty})"
            else:
                billed_unit = cat_unit
                billed_total = round(expected_total + float(sp["val"]), 2)
                desc = f"Order header total ₹{billed_total:,.2f} exceeds line-item sum ₹{expected_total:,.2f} by +₹{float(sp['val']):,.2f}"

            line_sub = round(qty * billed_unit, 2)
            if lt_c:
                conn.execute(
                    f"INSERT INTO order_items (order_id, sku, {qty_c}, {price_c}, {lt_c}) VALUES (?, ?, ?, ?, ?)",
                    (oid, target_sku, qty, billed_unit, line_sub),
                )
            else:
                conn.execute(
                    f"INSERT INTO order_items (order_id, sku, {qty_c}, {price_c}) VALUES (?, ?, ?, ?)",
                    (oid, target_sku, qty, billed_unit),
                )

            conn.execute(
                "UPDATE orders SET total = ?, notes = ? WHERE id = ?",
                (billed_total, sp["note"], oid),
            )

            planted.append(
                PlantedMismatch(
                    order_id=oid,
                    shard_index=int(sp["shard"]),
                    customer=cust,
                    sku=target_sku,
                    mismatch_type=str(sp["type"]),
                    qty=qty,
                    catalog_unit_inr=cat_unit,
                    billed_unit_inr=billed_unit,
                    expected_order_total_inr=expected_total,
                    billed_order_total_inr=billed_total,
                    delta_inr=round(billed_total - expected_total, 2),
                    description=desc,
                )
            )

        conn.commit()
    finally:
        conn.close()

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps([asdict(p) for p in planted], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return planted


def read_all_orders_with_items(db_path: Path) -> list[dict[str, Any]]:
    """Load all 500 orders and their line items for blackboard shard partitioning."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        ic = _introspect_item_columns(conn)
        qty_c = str(ic["qty"])
        price_c = str(ic["unit_price"])

        orders = conn.execute(
            "SELECT id, customer, status, promised_date, total, notes FROM orders ORDER BY id ASC LIMIT 500"
        ).fetchall()

        items_by_order: dict[str, list[dict[str, Any]]] = {}
        for it in conn.execute(
            f"SELECT order_id, sku, {qty_c} AS qty, {price_c} AS unit_price FROM order_items ORDER BY order_id ASC"
        ).fetchall():
            oid = str(it["order_id"])
            q = int(it["qty"] or 0)
            up = round(float(it["unit_price"] or 0.0), 2)
            items_by_order.setdefault(oid, []).append(
                {
                    "sku": str(it["sku"]),
                    "qty": q,
                    "billed_unit_inr": up,
                    "line_subtotal_inr": round(q * up, 2),
                }
            )

        out: list[dict[str, Any]] = []
        for r in orders:
            oid = str(r["id"])
            out.append(
                {
                    "order_id": oid,
                    "customer": str(r["customer"]),
                    "status": str(r["status"]),
                    "promised_date": str(r["promised_date"]),
                    "order_total_inr": round(float(r["total"]), 2),
                    "notes": str(r["notes"] or ""),
                    "items": items_by_order.get(oid, []),
                }
            )
        return out
    finally:
        conn.close()