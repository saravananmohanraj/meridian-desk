from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass
class IsolatedDeskEnv:
    root_dir: Path
    data_dir: Path
    orders_db: Path
    workflows_db: Path
    memory_db: Path
    catalog_csv: Path
    policies_dir: Path
    emails_dir: Path
    outbox_dir: Path
    scratchpad_path: Path
    order_id_col: str = "id"
    order_notes_col: str = "notes"

    def sql_scalar(self, sql: str, params: tuple[Any, ...] = (), *, db: str = "orders") -> Any:
        target = self.orders_db if db == "orders" else self.workflows_db
        with contextlib.closing(sqlite3.connect(target)) as conn:
            cur = conn.execute(sql, params)
            row = cur.fetchone()
            return row[0] if row else None

    def sql_exec(self, sql: str, params: tuple[Any, ...] = (), *, db: str = "orders") -> None:
        target = self.orders_db if db == "orders" else self.workflows_db
        with contextlib.closing(sqlite3.connect(target)) as conn:
            conn.execute(sql, params)
            conn.commit()

    def append_order_note(self, order_id: str, extra_note: str) -> None:
        """Appends text to an order's notes column using introspected schema columns."""
        with contextlib.closing(sqlite3.connect(self.orders_db)) as conn:
            cur = conn.execute(
                f'UPDATE orders SET "{self.order_notes_col}" = COALESCE("{self.order_notes_col}", \'\') || ? '
                f'WHERE "{self.order_id_col}" = ?',
                (extra_note, order_id),
            )
            if cur.rowcount == 0:
                conn.execute(
                    f'UPDATE orders SET "{self.order_notes_col}" = COALESCE("{self.order_notes_col}", \'\') || ? '
                    f'WHERE "{self.order_id_col}" = (SELECT "{self.order_id_col}" FROM orders LIMIT 1)',
                    (extra_note,),
                )
            conn.commit()

    def list_outbox_drafts(self) -> list[dict[str, str]]:
        files = (
            sorted(self.outbox_dir.glob("*.md"))
            + sorted(self.outbox_dir.glob("*.txt"))
            + sorted(self.outbox_dir.glob("*.json"))
        )
        return [{"name": f.name, "content": f.read_text(encoding="utf-8", errors="replace")} for f in files]


def _backup_sqlite(src: Path, dst: Path) -> None:
    if src.exists():
        with contextlib.closing(sqlite3.connect(src)) as s_conn, contextlib.closing(
            sqlite3.connect(dst)
        ) as d_conn:
            s_conn.backup(d_conn)
    else:
        with contextlib.closing(sqlite3.connect(dst)) as d_conn:
            d_conn.execute(
                "CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, customer_name TEXT, "
                "customer_email TEXT, status TEXT, order_date TEXT, total_inr REAL, carrier TEXT, notes TEXT)"
            )
            d_conn.commit()


def _setup_eval_schema(orders_db: Path) -> tuple[str, str]:
    """Introspects cloned orders.db and creates canonical `v_eval_orders` view + `eval_refunds_ledger`."""
    with contextlib.closing(sqlite3.connect(orders_db)) as conn:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "orders" not in tables:
            conn.execute(
                "CREATE TABLE orders (id TEXT PRIMARY KEY, customer_name TEXT, customer_email TEXT, "
                "status TEXT, order_date TEXT, total_inr REAL, carrier TEXT, notes TEXT)"
            )
            tables.add("orders")

        col_rows = conn.execute("PRAGMA table_info(orders)").fetchall()
        col_names = [r[1] for r in col_rows]
        col_map = {c.lower(): c for c in col_names}

        # 1. Detect primary order ID column ('id' vs 'order_id')
        id_col: str | None = None
        sample = conn.execute("SELECT * FROM orders LIMIT 1").fetchone()
        if sample:
            for idx, val in enumerate(sample):
                if isinstance(val, str) and val.startswith("MS-"):
                    id_col = col_names[idx]
                    break
        if id_col is None:
            for cand in ("order_id", "id", "order_no", "order_number"):
                if cand in col_map:
                    id_col = col_map[cand]
                    break
        if id_col is None:
            pk_cols = [r[1] for r in col_rows if r[5] == 1]
            id_col = pk_cols[0] if pk_cols else col_names[0]

        # 2. Ensure a writable notes column on orders
        notes_col: str | None = None
        for cand in ("notes", "note", "comments", "internal_notes", "remarks", "eval_notes"):
            if cand in col_map:
                notes_col = col_map[cand]
                break
        if notes_col is None:
            conn.execute("ALTER TABLE orders ADD COLUMN eval_notes TEXT DEFAULT ''")
            notes_col = "eval_notes"
            col_map["eval_notes"] = "eval_notes"

        # 3. Optional join if `customers` table exists
        join_sql = ""
        c_name_col: str | None = None
        c_email_col: str | None = None
        o_cust_fk = col_map.get("customer_id") or col_map.get("cust_id")
        if "customers" in tables and o_cust_fk:
            c_rows = conn.execute("PRAGMA table_info(customers)").fetchall()
            c_map = {r[1].lower(): r[1] for r in c_rows}
            c_pk = next((r[1] for r in c_rows if r[5] == 1), c_map.get("id") or c_map.get("customer_id"))
            if c_pk:
                join_sql = f'LEFT JOIN customers c ON o."{o_cust_fk}" = c."{c_pk}"'
                c_name_col = (
                    c_map.get("name")
                    or c_map.get("customer_name")
                    or c_map.get("company")
                    or c_map.get("company_name")
                )
                c_email_col = (
                    c_map.get("email") or c_map.get("customer_email") or c_map.get("contact_email")
                )

        def _pick(*candidates: str) -> str | None:
            for cand in candidates:
                if cand in col_map:
                    return col_map[cand]
            return None

        o_cname = _pick("customer_name", "customer", "company_name", "account_name")
        if o_cname and c_name_col:
            cname_expr = f'COALESCE(o."{o_cname}", c."{c_name_col}", \'\')'
        elif o_cname:
            cname_expr = f'COALESCE(o."{o_cname}", \'\')'
        elif c_name_col:
            cname_expr = f'COALESCE(c."{c_name_col}", \'\')'
        else:
            cname_expr = "''"

        o_cemail = _pick("customer_email", "email", "contact_email")
        if o_cemail and c_email_col:
            cemail_expr = f'COALESCE(o."{o_cemail}", c."{c_email_col}", \'ops@meridian-client.in\')'
        elif o_cemail:
            cemail_expr = f'COALESCE(o."{o_cemail}", \'ops@meridian-client.in\')'
        elif c_email_col:
            cemail_expr = f'COALESCE(c."{c_email_col}", \'ops@meridian-client.in\')'
        else:
            cemail_expr = "'ops@meridian-client.in'"

        st_col = _pick("status", "order_status", "state")
        st_expr = f'COALESCE(o."{st_col}", \'\')' if st_col else "''"

        dt_col = _pick("order_date", "created_at", "date", "ordered_at")
        dt_expr = f'COALESCE(o."{dt_col}", \'\')' if dt_col else "''"

        tot_col = _pick("total_inr", "total_amount", "total", "amount_inr", "grand_total", "order_total")
        tot_expr = f'COALESCE(o."{tot_col}", 0.0)' if tot_col else "0.0"

        car_col = _pick("carrier", "shipping_carrier", "courier")
        car_expr = f'COALESCE(o."{car_col}", \'\')' if car_col else "''"

        notes_expr = f'COALESCE(o."{notes_col}", \'\')'

        conn.execute("DROP VIEW IF EXISTS v_eval_orders")
        conn.execute(
            f"""
            CREATE VIEW v_eval_orders AS
            SELECT
                o."{id_col}" AS order_id,
                {cname_expr} AS customer_name,
                {cemail_expr} AS customer_email,
                {st_expr} AS status,
                {dt_expr} AS order_date,
                {tot_expr} AS total_inr,
                {car_expr} AS carrier,
                {notes_expr} AS notes
            FROM orders o
            {join_sql}
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_refunds_ledger (
                refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                amount_inr REAL NOT NULL,
                status TEXT NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )
        conn.commit()
        return id_col, notes_col


@contextlib.contextmanager
def state_reset_environment(project_root: Path) -> Iterator[IsolatedDeskEnv]:
    """Clones orders.db, workflows.db, customer_memory.db, catalog.csv, policies, emails, and clean outbox."""
    src_data = project_root / "data"
    with tempfile.TemporaryDirectory(prefix="desk_ch13_trial_", ignore_cleanup_errors=True) as tmp_str:
        tmp_root = Path(tmp_str)
        dst_data = tmp_root / "data"
        policies_dir = dst_data / "policies"
        emails_dir = dst_data / "emails"
        outbox_dir = dst_data / "outbox"
        scratchpad_dir = dst_data / "scratchpad"
        output_dir = dst_data / "output"
        for d in (
            policies_dir,
            emails_dir,
            outbox_dir,
            scratchpad_dir,
            output_dir / "sessions",
            output_dir / "tool_artifacts",
        ):
            d.mkdir(parents=True, exist_ok=True)

        orders_db = dst_data / "orders.db"
        workflows_db = dst_data / "workflows.db"
        memory_db = dst_data / "customer_memory.db"
        _backup_sqlite(src_data / "orders.db", orders_db)
        id_col, notes_col = _setup_eval_schema(orders_db)
        _backup_sqlite(src_data / "workflows.db", workflows_db)
        _backup_sqlite(src_data / "customer_memory.db", memory_db)

        catalog_csv = dst_data / "catalog.csv"
        if (src_data / "catalog.csv").exists():
            shutil.copy2(src_data / "catalog.csv", catalog_csv)
        else:
            catalog_csv.write_text("sku,name,price_inr,stock\nSKU-001,Valve,1500,0\n", encoding="utf-8")

        if (src_data / "policies").exists():
            shutil.copytree(src_data / "policies", policies_dir, dirs_exist_ok=True)
        if (src_data / "emails").exists():
            shutil.copytree(src_data / "emails", emails_dir, dirs_exist_ok=True)

        scratchpad_path = scratchpad_dir / "notes.md"
        scratchpad_path.write_text("# Trial Scratchpad\nStatus: Not started\n", encoding="utf-8")

        old_env = {k: os.environ.get(k) for k in ("DESK_DATA_DIR", "ORDERS_DB_PATH", "OUTBOX_DIR", "POLICIES_DIR")}
        os.environ["DESK_DATA_DIR"] = str(dst_data)
        os.environ["ORDERS_DB_PATH"] = str(orders_db)
        os.environ["OUTBOX_DIR"] = str(outbox_dir)
        os.environ["POLICIES_DIR"] = str(policies_dir)

        patched_cfg: list[tuple[Any, str, Any]] = []
        try:
            import desk.config as cfg

            attr_map = {
                "DATA_DIR": dst_data,
                "ORDERS_DB": orders_db,
                "ORDERS_DB_PATH": orders_db,
                "WORKFLOWS_DB": workflows_db,
                "WORKFLOWS_DB_PATH": workflows_db,
                "CUSTOMER_MEMORY_DB": memory_db,
                "CATALOG_CSV": catalog_csv,
                "CATALOG_PATH": catalog_csv,
                "POLICIES_DIR": policies_dir,
                "EMAILS_DIR": emails_dir,
                "OUTBOX_DIR": outbox_dir,
                "SCRATCHPAD_PATH": scratchpad_path,
            }
            for attr, new_val in attr_map.items():
                if hasattr(cfg, attr):
                    patched_cfg.append((cfg, attr, getattr(cfg, attr)))
                    setattr(cfg, attr, new_val)
        except Exception:
            pass

        try:
            yield IsolatedDeskEnv(
                root_dir=tmp_root,
                data_dir=dst_data,
                orders_db=orders_db,
                workflows_db=workflows_db,
                memory_db=memory_db,
                catalog_csv=catalog_csv,
                policies_dir=policies_dir,
                emails_dir=emails_dir,
                outbox_dir=outbox_dir,
                scratchpad_path=scratchpad_path,
                order_id_col=id_col,
                order_notes_col=notes_col,
            )
        finally:
            for obj, attr, orig_val in patched_cfg:
                setattr(obj, attr, orig_val)
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v