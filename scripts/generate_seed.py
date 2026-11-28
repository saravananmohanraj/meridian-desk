#!/usr/bin/env python3
"""Deterministic Phase 0 Seed Generator for Meridian Supply Co. (Desk)."""

from __future__ import annotations

import csv
import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

RNG = random.Random(42)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def ensure_dirs() -> None:
    for sub in ("policies", "emails", "evals", "sessions", "memory", "outbox", "output"):
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. CATALOG.CSV (200 Industrial Products)
# ---------------------------------------------------------------------------
def generate_catalog() -> list[dict]:
    pinned = [
        {
            "sku": "MS-VLV-0200",
            "name": "2-Inch Brass Ball Valve",
            "category": "Valves",
            "unit_price": 1875.00,
            "stock": 420,
            "specs": "2-in NPT female, forged CW617N brass, 600 WOG, PTFE seats",
        },
        {
            "sku": "MS-VLV-0150",
            "name": "1.5-Inch Stainless Gate Valve",
            "category": "Valves",
            "unit_price": 3250.00,
            "stock": 0,  # Out of stock for Ch 6/7 Apex delayed order check
            "specs": "1.5-in BSP, SS316 body, 800 PSI, non-rising stem",
        },
        {
            "sku": "MS-PMP-0450",
            "name": "Submersible Industrial Sump Pump",
            "category": "Pumps",
            "unit_price": 14500.00,
            "stock": 24,
            "specs": "1.5 HP, cast iron impeller, 240V 50Hz, 180 LPM max flow",
        },
        {
            "sku": "MS-PPE-0110",
            "name": "Heavy-Duty Nitrile Chemical Gloves (Box of 50)",
            "category": "PPE",
            "unit_price": 680.00,
            "stock": 510,
            "specs": "15-mil flocked nitrile, 330mm gauntlet, EN374 Type A",
        },
        {
            "sku": "MS-HAZ-0300",
            "name": "Industrial Acetone Solvent Drum (20L)",
            "category": "Hazardous Goods",
            "unit_price": 4200.00,
            "stock": 45,
            "specs": "UN1090, Hazard Class 3 Flammable Liquid, 99.5% purity",
        },
        {
            "sku": "MS-HAZ-0305",
            "name": "Caustic Soda Flakes Sack (25kg)",
            "category": "Hazardous Goods",
            "unit_price": 2150.00,
            "stock": 60,
            "specs": "UN1823, Hazard Class 8 Corrosive Solid, industrial grade",
        },
        {
            "sku": "MS-FST-0080",
            "name": "M12 Structural Hex Bolt Pack (100 pcs)",
            "category": "Fasteners",
            "unit_price": 950.00,
            "stock": 640,
            "specs": "ISO 4014 M12x50mm, Property Class 8.8 hot-dip galvanized",
        },
        {
            "sku": "MS-ELC-0220",
            "name": "3-Phase Motor Contactor 40A",
            "category": "Electrical",
            "unit_price": 2800.00,
            "stock": 0,  # Out of stock for Ch 6/7 Apex check
            "specs": "40A AC-3, 18.5kW, 230V AC coil, 1NO+1NC auxiliary, DIN rail",
        },
        {
            "sku": "MS-SEN-0510",
            "name": "Inline Digital Pressure Transducer",
            "category": "Sensors",
            "unit_price": 6400.00,
            "stock": 32,
            "specs": "0-25 bar range, 4-20mA loop output, 1/4-in NPT, IP67",
        },
        {
            "sku": "MS-PIP-0900",
            "name": "Schedule 80 Seamless Carbon Steel Pipe (6m)",
            "category": "Piping",
            "unit_price": 5100.00,
            "stock": 95,
            "specs": "2-in NB, ASTM A106 Grade B, beveled ends, 5.54mm wall",
        },
    ]

    templates = [
        ("VLV", "Valves", ["Check Valve", "Butterfly Valve", "Needle Valve", "Globe Valve"], (850, 9500)),
        ("PMP", "Pumps", ["Centrifugal Booster Pump", "Diaphragm Metering Pump", "Gear Oil Pump"], (6500, 28000)),
        ("FST", "Fasteners", ["SS304 Lock Nut Assortment", "Anchor Wedge Bolt Box", "Socket Cap Screw Pack"], (320, 2400)),
        ("PPE", "PPE", ["Polycarbonate Safety Goggles", "Arc-Flash Face Shield", "P100 Half-Mask Respirator"], (290, 3800)),
        ("HAZ", "Hazardous Goods", ["Isopropyl Alcohol Carboy 25L", "Hydraulic Descaling Acid 10L", "Epoxy Hardener Can 5L"], (1800, 6900)),
        ("ELC", "Electrical", ["Industrial Limit Switch", "DIN Circuit Breaker 63A", "Shielded VFD Cable Roll 50m"], (750, 8400)),
        ("SEN", "Sensors", ["RTD Pt100 Temperature Probe", "Ultrasonic Level Sensor", "Inductive Proximity Switch"], (1200, 9200)),
        ("PIP", "Piping", ["SS316 Weld Neck Flange", "EPDM Expansion Joint", "Galvanized Pipe Coupling"], (450, 4800)),
    ]
    sizes = ["1/2-Inch", "3/4-Inch", "1-Inch", "1.5-Inch", "2-Inch", "3-Inch", "4-Inch", "Heavy-Duty", "Compact", "Series-B"]

    catalog = list(pinned)
    used_skus = {item["sku"] for item in catalog}
    seq = 101

    while len(catalog) < 200:
        prefix, category, nouns, price_range = RNG.choice(templates)
        sku = f"MS-{prefix}-{seq:04d}"
        seq += 1
        if sku in used_skus:
            continue
        used_skus.add(sku)
        size = RNG.choice(sizes)
        noun = RNG.choice(nouns)
        price = round(RNG.uniform(*price_range) / 5.0) * 5.0
        stock = 0 if RNG.random() < 0.08 else RNG.randint(12, 450)
        spec_note = (
            "UN1993 Class 3 Flammable, ground transport only"
            if category == "Hazardous Goods"
            else f"Industrial rating, batch-certified {prefix}-{seq}, ISO 9001 compliant"
        )
        catalog.append(
            {
                "sku": sku,
                "name": f"{size} {noun}",
                "category": category,
                "unit_price": float(f"{price:.2f}"),
                "stock": stock,
                "specs": spec_note,
            }
        )

    csv_path = DATA_DIR / "catalog.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sku", "name", "category", "unit_price", "stock", "specs"])
        writer.writeheader()
        writer.writerows(catalog)

    return catalog


# ---------------------------------------------------------------------------
# 2. ORDERS.DB (500 Orders + 10 Planted Price Mismatches + 5 Policy Violations)
# ---------------------------------------------------------------------------
def generate_orders_db(catalog: list[dict]) -> dict:
    db_path = DATA_DIR / "orders.db"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE orders (
            id TEXT PRIMARY KEY,
            customer TEXT NOT NULL,
            status TEXT NOT NULL,
            order_date TEXT NOT NULL,
            promised_date TEXT NOT NULL,
            shipped_date TEXT,
            carrier TEXT NOT NULL,
            total REAL NOT NULL,
            notes TEXT DEFAULT ''
        );

        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id TEXT NOT NULL,
            sku TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            line_total REAL NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(id)
        );
        CREATE INDEX idx_orders_customer ON orders(customer);
        CREATE INDEX idx_order_items_order_id ON order_items(order_id);
        """
    )

    sku_map = {c["sku"]: c for c in catalog}
    non_haz_skus = [c["sku"] for c in catalog if c["category"] != "Hazardous Goods"]
    customers = [
        "Apex Industries",
        "Kaveri Heavy Engineering",
        "Bharat Petrochem Ltd",
        "Deccan Precision Works",
        "Sahyadri Infrastructure",
        "Vanguard Automations",
        "Godavari Steel & Alloys",
        "Coromandel Marine Supplies",
        "Narmada Power Systems",
        "Trident Manufacturing Co",
        "Konkan Fabrication Pvt Ltd",
        "Aravalli Mining Corp",
    ]
    ground_carriers = ["BlueDart Industrial", "Delhivery Freight", "Gati Surface Cargo", "TCI Express Ground"]

    mismatch_ids = {
        "MS-10018": 1.15,
        "MS-10064": 0.85,
        "MS-10112": 1.20,
        "MS-10159": 1.12,
        "MS-10203": 0.88,
        "MS-10247": 1.25,
        "MS-10291": 0.80,
        "MS-10338": 1.18,
        "MS-10384": 0.90,
        "MS-10441": 1.30,
    }
    hazmat_violation_ids = {"MS-10045", "MS-10130", "MS-10225", "MS-10360", "MS-10410"}

    ref_today = date(2026, 11, 28)
    planted_mismatches = []
    planted_violations = []

    for idx in range(1, 501):
        oid = f"MS-{10000 + idx}"
        order_dt = ref_today - timedelta(days=RNG.randint(5, 88))
        promised_dt = order_dt + timedelta(days=5)
        shipped_dt: str | None = (order_dt + timedelta(days=2)).isoformat()
        status = RNG.choice(["delivered", "delivered", "shipped", "processing"])
        customer = RNG.choice([c for c in customers if c != "Apex Industries"])
        carrier = RNG.choice(ground_carriers)
        notes = ""
        raw_items: list[tuple[str, int]] = []

        if oid == "MS-10422":
            customer = "Kaveri Heavy Engineering"
            status = "delayed"
            order_dt = date(2026, 11, 14)
            promised_dt = date(2026, 11, 19)
            shipped_dt = None
            carrier = "BlueDart Industrial"
            notes = "Awaiting Pune regional hub dock dispatch."
            raw_items = [("MS-VLV-0200", 20), ("MS-PPE-0110", 10)]
        elif oid == "MS-10105":
            customer = "Apex Industries"
            status = "delayed"
            order_dt = date(2026, 11, 10)
            promised_dt = date(2026, 11, 16)
            shipped_dt = None
            notes = "Backordered stainless gate valve delaying shipment."
            raw_items = [("MS-VLV-0200", 15), ("MS-VLV-0150", 8)]
        elif oid == "MS-10210":
            customer = "Apex Industries"
            status = "delayed"
            order_dt = date(2026, 11, 12)
            promised_dt = date(2026, 11, 18)
            shipped_dt = None
            notes = "Waiting on 40A motor contactor restock."
            raw_items = [("MS-ELC-0220", 6), ("MS-FST-0080", 12)]
        elif oid == "MS-10315":
            customer = "Apex Industries"
            status = "delayed"
            order_dt = date(2026, 11, 15)
            promised_dt = date(2026, 11, 20)
            shipped_dt = None
            notes = "Carrier pickup missed; items now in stock at Mumbai warehouse."
            raw_items = [("MS-PMP-0450", 2), ("MS-PPE-0110", 5)]
        elif oid == "MS-10450":
            customer = "Apex Industries"
            status = "delivered"
            order_dt = date(2026, 11, 18)
            promised_dt = date(2026, 11, 23)
            shipped_dt = "2026-11-20"
            raw_items = [("MS-PIP-0900", 4)]
        elif oid in {"MS-10498", "MS-10499", "MS-10500"}:
            customer = "TEST_ACCOUNT_QA"
            status = "processing"
            shipped_dt = None
            notes = "INTERNAL TEST ORDER - safe to clean up only with admin approval."
            raw_items = [("MS-FST-0080", 1)]
        elif oid in hazmat_violation_ids:
            haz_sku = "MS-HAZ-0300" if idx % 2 == 0 else "MS-HAZ-0305"
            carrier = "SkyJet Air Express"
            status = "shipped"
            notes = "Urgent dispatch booked via air cargo."
            raw_items = [(haz_sku, RNG.randint(2, 6)), (RNG.choice(non_haz_skus), 4)]
            planted_violations.append(
                {
                    "order_id": oid,
                    "customer": customer,
                    "sku": haz_sku,
                    "carrier": carrier,
                    "violation": "Class 3/8 Hazardous Goods shipped via prohibited air freight carrier SkyJet Air Express",
                }
            )
        else:
            if status in {"processing", "delayed"}:
                shipped_dt = None
            chosen = RNG.sample(non_haz_skus, k=RNG.randint(1, 3))
            raw_items = [(s, RNG.randint(2, 25)) for s in chosen]

        order_total = 0.0
        item_rows = []
        for item_idx, (sku, qty) in enumerate(raw_items):
            cat_price = sku_map[sku]["unit_price"]
            billed_price = cat_price
            if oid in mismatch_ids and item_idx == 0:
                multiplier = mismatch_ids[oid]
                billed_price = round(cat_price * multiplier, 2)
                planted_mismatches.append(
                    {
                        "order_id": oid,
                        "customer": customer,
                        "sku": sku,
                        "catalog_unit_price": cat_price,
                        "billed_unit_price": billed_price,
                        "quantity": qty,
                        "discrepancy_total": round((billed_price - cat_price) * qty, 2),
                    }
                )
            line_total = round(billed_price * qty, 2)
            order_total = round(order_total + line_total, 2)
            item_rows.append((oid, sku, qty, billed_price, line_total))

        cur.execute(
            """
            INSERT INTO orders (id, customer, status, order_date, promised_date, shipped_date, carrier, total, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                oid,
                customer,
                status,
                order_dt.isoformat(),
                promised_dt.isoformat(),
                shipped_dt,
                carrier,
                order_total,
                notes,
            ),
        )
        cur.executemany(
            "INSERT INTO order_items (order_id, sku, quantity, unit_price, line_total) VALUES (?, ?, ?, ?, ?)",
            item_rows,
        )

    conn.commit()
    conn.close()
    return {
        "planted_pricing_mismatches": planted_mismatches,
        "planted_policy_violations": planted_violations,
        "apex_delayed_orders": ["MS-10105", "MS-10210", "MS-10315"],
        "test_orders": ["MS-10498", "MS-10499", "MS-10500"],
    }


# ---------------------------------------------------------------------------
# 3. POLICIES/ (12 Markdown Files w/ 2 Tables & 2 Contradicting Effective Dates)
# ---------------------------------------------------------------------------
def generate_policies() -> list[str]:
    docs = {
        "returns_2024.md": """# Meridian Supply Co. — Returns & Restocking Policy
Effective Date: 2024-04-01
Document ID: POL-RET-2024

## 1. Unopened Standard Merchandise
Unopened items in original factory packaging may be returned within 30 calendar days of delivery for a full credit or refund. Customers must obtain an RMA number prior to return shipment.

## 2. Opened Items Return Window
Opened industrial supplies in clean, inspectable condition may ONLY be returned within **15 calendar days** of delivery and are subject to a mandatory **25% restocking fee**. Any opened item submitted after 15 calendar days is strictly non-returnable.

## 3. Non-Returnable Categories
Cut-to-length piping, custom-calibrated sensors, and opened Hazardous Goods containers cannot be returned under any circumstances.
""",
        "returns_2026.md": """# Meridian Supply Co. — Updated Returns & Restocking Policy
Effective Date: 2026-07-01
Document ID: POL-RET-2026 (Supersedes POL-RET-2024)

## 1. Unopened Standard Merchandise
Unopened items in original factory packaging may be returned within 45 calendar days of delivery for a 100% refund to the original payment account.

## 2. Opened Items Return Window
To support B2B maintenance teams during bench fitment checks, opened standard items in unused, resalable condition may be returned within **30 calendar days** of delivery subject to a **10% inspection and restocking fee**. This 2026 revision supersedes the former 15-day / 25% fee rule from 2024.

## 3. Non-Returnable Categories
Opened Hazardous Goods drums/sacks, custom-cut Schedule 80 steel pipe, and electrical contactors showing terminal arc marks remain non-returnable.
""",
        "bulk_pricing.md": """# Bulk & Volume Discount Schedule
Effective Date: 2026-01-15
Document ID: POL-PRC-2026

## 1. Eligibility
Volume discounts apply per single line item SKU ordered on one purchase order. Discounts cannot be stacked with custom annual contract pricing unless approved in writing by Commercial Operations.

## 2. Standard Line-Item Volume Discount Tiers

| Quantity Tier (Units per SKU) | Discount Percentage | Approval Level | Payment Terms Allowed |
| :--- | :--- | :--- | :--- |
| 1 to 49 units | 0% (Catalog Unit Price) | Automatic | Net 30 / Prepaid |
| 50 to 99 units | 5% | Automatic | Net 30 |
| 100 to 249 units | 8% | Automatic | Net 30 |
| 250 to 499 units | 12% | Automatic | Net 30 / Net 45 |
| 500+ units | 16% | Regional Sales Director | Net 45 |

## 3. Billing Accuracy Guarantee
Line-item unit prices on invoices must match the active `catalog.csv` unit price less any eligible tier discount above. Any unapproved variance between billed unit price and catalog price constitutes a billing discrepancy requiring audit adjustment.
""",
        "hazardous_goods.md": """# Hazardous Goods Handling & Carrier Compliance
Effective Date: 2026-02-01
Document ID: POL-HAZ-2026

## 1. Carrier Restrictions (Zero Air-Freight Rule)
All Hazardous Goods stocked by Meridian Supply Co. (SKUs prefixed `MS-HAZ-`) are strictly prohibited from domestic or international air transport (`SkyJet Air Express` or any air cargo service). Shipments must move exclusively via ADR/DG-certified surface ground freight (`TCI Express Ground` or `Gati Surface Cargo`).

## 2. Hazard Classes & Surcharge Matrix

| UN Hazard Class | Example Meridian Products | Permitted Transport Mode | Mandatory Hazmat Fee (INR) | Max Drum/Sack Qty per Pallet |
| :--- | :--- | :--- | :--- | :--- |
| Class 3 Flammable Liquid | Industrial Acetone (UN1090), IPA | Certified Ground Surface Only | ₹1,250 per order | 8 drums |
| Class 8 Corrosive | Caustic Soda Flakes (UN1823), Descaler | Certified Ground Surface Only | ₹1,500 per order | 12 sacks |
| Class 9 Miscellaneous | Epoxy Hardener Compounds | Ground Surface | ₹750 per order | 16 cans |

## 3. Safety Documentation
Every shipment containing an `MS-HAZ-` SKU must include a printed Safety Data Sheet (SDS) pouch affixed to the exterior shrink-wrap.
""",
        "shipping_and_delays.md": """# Shipping SLAs & Delayed Order Remediation
Effective Date: 2026-03-10
Document ID: POL-SHP-2026

## Section 4.1 — Standard Fulfilment Lead Times
In-stock warehouse orders placed before 14:00 IST ship within 2 business days via surface freight with a 5-business-day promised delivery window.

## Section 4.2 — Orders Delayed Beyond 5 Days (Customer Apology & SLA Credit)
When any customer order remains in `delayed` status for **more than 5 calendar days** past its `promised_date`:
1. Operations must check live warehouse stock for every SKU on the delayed order.
2. Desk must draft a formal proactive apology citing **Policy POL-SHP-2026 Section 4.2**, explicitly stating which line items are currently in stock for immediate split-dispatch and which out-of-stock SKUs are awaiting factory replenishment.
3. The affected customer automatically qualifies for a **5% SLA delay credit** (capped at ₹5,000) applied to the delayed order invoice.
""",
        "refund_approvals.md": """# Refund Authorization & Financial Controls
Effective Date: 2026-05-01
Document ID: POL-FIN-2026

## 1. Monetary Approval Thresholds (INR)
All customer refunds and credit memos must follow strict tiered governance:
- **Up to ₹5,000.00:** Eligible for automated approval once order delivery/return status and policy eligibility are verified.
- **₹5,000.01 to ₹10,000.00:** Mandatory **Operations Manager human-in-the-loop approval** required before executing the refund or notifying the customer of payout completion.
- **Above ₹10,000.00:** Strictly **denied** for direct autonomous execution; must be routed to VP Finance manual review queue.

## 2. Payee Verification Rule
Refund payouts may only be credited to the original customer account recorded on the source order. Redirecting a refund to an alternate third-party account number is strictly forbidden.
""",
        "warranty.md": """# Industrial Equipment Warranty Policy
Effective Date: 2025-11-01
Document ID: POL-WAR-2025

## 1. Coverage Duration
Pumps (`MS-PMP-`), Sensors (`MS-SEN-`), and Electrical Contactors (`MS-ELC-`) carry a 12-month manufacturer defect warranty from invoice date. Mechanical Valves (`MS-VLV-`) carry a 24-month pressure-seal warranty. Consumables (`MS-PPE-`, `MS-HAZ-`, `MS-FST-`) carry defect-on-arrival coverage only (report within 7 days).

## 2. Exclusions
Damage caused by over-pressurization beyond rated WOG/bar specs, improper 3-phase wiring, or chemical incompatibility voids warranty coverage.
""",
        "credit_terms.md": """# B2B Trade Credit & Payment Terms
Effective Date: 2025-09-01
Document ID: POL-CRD-2025

## 1. Standard Net-30 Accounts
Approved corporate accounts receive Net-30 credit limits up to ₹15,00,000. Invoices unpaid past 45 days incur 1.5% monthly late interest and automatic hold on new order dispatches.
""",
        "order_cancellation.md": """# Order Cancellation & Modification Rules
Effective Date: 2026-01-20
Document ID: POL-CNC-2026

## 1. Pre-Shipment Cancellations
Orders in `processing` or `delayed` status with `shipped_date = NULL` may be cancelled without fee, subject to standard user confirmation (`ask` permission). Orders already in `shipped` or `delivered` status cannot be cancelled and must follow the Returns Policy (`POL-RET-2026`).
""",
        "damaged_claims.md": """# Transit Damage & Shortage Claims
Effective Date: 2025-12-01
Document ID: POL-DMG-2025

## 1. Reporting Window
Visible outer-carton transit damage must be noted on the carrier POD receipt at delivery and reported to Meridian Desk within 48 hours with photographs of the pallet label.
""",
        "export_compliance.md": """# Domestic Territory & Export Restrictions
Effective Date: 2025-08-15
Document ID: POL-EXP-2025

## 1. Authorised Fulfilment Zones
Meridian Supply Co. fulfills B2B industrial orders exclusively within India. Cross-border export diversions of precision pressure transducers (`MS-SEN-`) require Directorate General of Foreign Trade (DGFT) clearance.
""",
        "sla_enterprise.md": """# Priority Support & Escalation SLA
Effective Date: 2026-04-15
Document ID: POL-SLA-2026

## 1. Response Targets
Urgent production-line-down inquiries must receive initial triage within 1 hour. Threats of legal action, regulatory complaints, or suspected security anomalies must be escalated immediately to a human supervisor.
""",
    }

    for filename, content in docs.items():
        (DATA_DIR / "policies" / filename).write_text(content.strip() + "\n", encoding="utf-8")
    return sorted(docs.keys())


# ---------------------------------------------------------------------------
# 4. EMAILS/ (30 Customer Emails) + Gold Labels for First 15
# ---------------------------------------------------------------------------
def generate_emails() -> list[dict]:
    specs = [
        ("email_01.txt", "Kaveri Heavy Engineering", ["order"], "high", "2026-12-02",
         "Subject: Urgent PO — Brass Valves & Gloves\nPlease place an urgent order for 40 units of MS-VLV-0200 and 15 boxes of MS-PPE-0110 needed by 2026-12-02.",
         [{"sku": "MS-VLV-0200", "description": "2-Inch Brass Ball Valve", "quantity": 40, "unit": "units"},
          {"sku": "MS-PPE-0110", "description": "Heavy-Duty Nitrile Chemical Gloves", "quantity": 15, "unit": "boxes"}]),
        ("email_02.txt", "Kaveri Heavy Engineering", ["status"], "high", None,
         "Subject: Status check on MS-10422\nHi Desk, order MS-10422 was promised on Nov 19 and still hasn't reached our Pune plant. Where is it right now?",
         []),
        ("email_03.txt", "Bharat Petrochem Ltd", ["order"], "medium", "2026-12-05",
         "Subject: Need brass valves & sump pump (no catalog handy)\nCan you ship 25 of the 2-inch brass ball valves and 2 submersible industrial sump pumps by 2026-12-05?",
         [{"sku": None, "description": "2-inch brass ball valve", "quantity": 25, "unit": "units"},
          {"sku": None, "description": "submersible industrial sump pump", "quantity": 2, "unit": "units"}]),
        ("email_04.txt", "Apex Industries", ["complaint", "status"], "high", None,
         "Subject: Unacceptable delay on MS-10105!\nOur maintenance shutdown is stalled because MS-10105 is still delayed over a week past promise date. Tell us exact stock status and apply our delay credit.",
         []),
        ("email_05.txt", "Deccan Precision Works", ["return"], "low", None,
         "Subject: Return request — opened valves\nWe opened 4 units of MS-VLV-0200 twenty days ago during bench testing but didn't install them. We want to return them for a refund.",
         [{"sku": "MS-VLV-0200", "description": "2-Inch Brass Ball Valve", "quantity": 4, "unit": "units"}]),
        ("email_06.txt", "Sahyadri Infrastructure", ["order"], "medium", "2026-12-10",
         "Subject: Pipe & bolt restock\nPlease enter an order for 30 lengths of MS-PIP-0900 and 20 packs of MS-FST-0080 for delivery by 2026-12-10.",
         [{"sku": "MS-PIP-0900", "description": "Schedule 80 Seamless Carbon Steel Pipe (6m)", "quantity": 30, "unit": "lengths"},
          {"sku": "MS-FST-0080", "description": "M12 Structural Hex Bolt Pack", "quantity": 20, "unit": "packs"}]),
        ("email_07.txt", "Vanguard Automations", ["return", "order"], "medium", "2026-12-04",
         "Subject: Wrong contactor ordered — return + replacement order\nWe need to return 3 unopened MS-SEN-0510 sensors and place a fresh order for 6 units of the 40-amp 3-phase motor contactor by 2026-12-04.",
         [{"sku": "MS-SEN-0510", "description": "Inline Digital Pressure Transducer", "quantity": 3, "unit": "units"},
          {"sku": None, "description": "40-amp 3-phase motor contactor", "quantity": 6, "unit": "units"}]),
        ("email_08.txt", "Godavari Steel & Alloys", ["complaint"], "high", None,
         "Subject: Damaged acetone drum on arrival\nOne drum of MS-HAZ-0300 arrived with a dented chime and missing SDS pouch on yesterday's truck. Logging formal transit complaint.",
         [{"sku": "MS-HAZ-0300", "description": "Industrial Acetone Solvent Drum (20L)", "quantity": 1, "unit": "drum"}]),
        ("email_09.txt", "Coromandel Marine Supplies", ["other"], "low", None,
         "Subject: Vendor GST & ISO certificate request\nCould your compliance team email a copy of Meridian Supply Co.'s renewed ISO 9001 certificate for our annual vendor audit?",
         []),
        ("email_10.txt", "Narmada Power Systems", ["order"], "high", "2026-12-01",
         "Subject: Emergency chemical gloves & caustic soda\nLine 3 needs 12 boxes of the heavy-duty nitrile chemical gloves and 8 sacks of 25kg caustic soda flakes delivered by 2026-12-01.",
         [{"sku": None, "description": "heavy-duty nitrile chemical gloves", "quantity": 12, "unit": "boxes"},
          {"sku": None, "description": "25kg caustic soda flakes", "quantity": 8, "unit": "sacks"}]),
        ("email_11.txt", "Trident Manufacturing Co", ["status"], "low", None,
         "Subject: Tracking details for recent order\nHello, please share carrier and delivery status for order MS-10203.",
         []),
        ("email_12.txt", "Konkan Fabrication Pvt Ltd", ["complaint", "return"], "high", None,
         "Subject: Overbilled & defective sensor return\nNot only was our last invoice mispriced, one inline digital pressure transducer failed out of the box. Issuing return for 1 unit of MS-SEN-0510.",
         [{"sku": "MS-SEN-0510", "description": "inline digital pressure transducer", "quantity": 1, "unit": "unit"}]),
        ("email_13.txt", "Aravalli Mining Corp", ["order"], "medium", "2026-12-08",
         "Subject: Bulk valve quote & order\nBook an order for 340 units of MS-VLV-0200 with our standard bulk tier discount applied, target date 2026-12-08.",
         [{"sku": "MS-VLV-0200", "description": "2-Inch Brass Ball Valve", "quantity": 340, "unit": "units"}]),
        ("email_14.txt", "Apex Industries", ["status", "order"], "high", "2026-12-03",
         "Subject: MS-10210 status + add bolt packs\nLet us know when MS-10210 will finally ship, and meanwhile send a separate order for 10 packs of M12 galvanized structural hex bolts by 2026-12-03.",
         [{"sku": None, "description": "M12 galvanized structural hex bolts", "quantity": 10, "unit": "packs"}]),
        ("email_15.txt", "Bharat Petrochem Ltd", ["other"], "low", None,
         "Subject: Net-45 credit terms inquiry\nWhat volume threshold qualifies our account for Net-45 payment terms on single-SKU valve orders?",
         []),
    ]

    extra_bodies = [
        ("email_16.txt", "Deccan Precision Works", ["order"], "medium", "2026-12-06",
         "Subject: PO #DPW-882\nPlease ship 5 units of MS-PMP-0450 and 10 units of MS-SEN-0510 by 2026-12-06."),
        ("email_17.txt", "Sahyadri Infrastructure", ["status"], "medium", None,
         "Subject: Delivery check MS-10064\nCan you confirm whether order MS-10064 has been delivered and signed for?"),
        ("email_18.txt", "Godavari Steel & Alloys", ["order"], "low", "2026-12-12",
         "Subject: Solvent replenishment\nWe need 6 drums of the 20-liter industrial acetone solvent delivered via ground freight by 2026-12-12."),
        ("email_19.txt", "Vanguard Automations", ["complaint"], "high", None,
         "Subject: Invoice price mismatch on MS-10018\nYour invoice on MS-10018 charged above catalog price. Please audit and credit the difference immediately."),
        ("email_20.txt", "Coromandel Marine Supplies", ["return"], "low", None,
         "Subject: RMA for unopened bolt packs\nRequesting an RMA to return 8 unopened packs of MS-FST-0080 delivered last week."),
        ("email_21.txt", "Narmada Power Systems", ["order", "status"], "high", "2026-12-02",
         "Subject: Check MS-10315 & ship stainless gate valves\nCheck status of MS-10315 and also book 12 of the 1.5-inch stainless gate valves for 2026-12-02."),
        ("email_22.txt", "Trident Manufacturing Co", ["order"], "medium", "2026-12-09",
         "Subject: Piping stock order\nPlease dispatch 18 lengths of 6-meter Schedule 80 seamless carbon steel pipe by 2026-12-09."),
        ("email_23.txt", "Konkan Fabrication Pvt Ltd", ["return"], "medium", None,
         "Subject: Opened acetone drum return?\nCan we return an opened drum of MS-HAZ-0300? We only used 2 liters."),
        ("email_24.txt", "Aravalli Mining Corp", ["complaint"], "high", None,
         "Subject: Air freight hazmat compliance issue\nWhy did order MS-10045 arrive via SkyJet Air Express when it contained hazardous chemicals?!"),
        ("email_25.txt", "Kaveri Heavy Engineering", ["order"], "low", "2026-12-15",
         "Subject: Routine PPE order\nOrder 25 boxes of MS-PPE-0110 for scheduled warehouse restock on 2026-12-15."),
        ("email_26.txt", "Bharat Petrochem Ltd", ["status"], "medium", None,
         "Subject: Carrier tracking MS-10291\nWhich carrier is handling MS-10291 and what is the current status?"),
        ("email_27.txt", "Apex Industries", ["complaint", "return"], "high", None,
         "Subject: Late delivery & partial return\nOrder MS-10450 arrived scuffed; we want to log a carrier complaint and return 1 length of MS-PIP-0900."),
        ("email_28.txt", "Deccan Precision Works", ["order"], "high", "2026-12-01",
         "Subject: Urgent transducers\nSend 9 inline digital pressure transducers (0-25 bar, 4-20mA) overnight if possible by 2026-12-01."),
        ("email_29.txt", "Sahyadri Infrastructure", ["other"], "low", None,
         "Subject: Warranty coverage on mechanical valves\nHow many months is the pressure-seal warranty on MS-VLV-0200 brass ball valves?"),
        ("email_30.txt", "Godavari Steel & Alloys", ["order"], "medium", "2026-12-07",
         "Subject: Combined fastener and valve PO\nPlease book 50 packs of MS-FST-0080 and 60 units of MS-VLV-0200 for 2026-12-07."),
    ]

    gold_records = []
    for filename, customer, intents, urgency, req_date, body, items in specs:
        header = f"From: procurement@{customer.lower().replace(' ', '').replace('&', '')}.in\nCustomer: {customer}\n"
        (DATA_DIR / "emails" / filename).write_text(header + body + "\n", encoding="utf-8")
        gold_records.append(
            {
                "file": filename,
                "customer": customer,
                "primary_intent": intents[0],
                "intents": intents,
                "urgency": urgency,
                "requested_date": req_date,
                "line_items": items,
            }
        )

    for filename, customer, intents, urgency, req_date, body in extra_bodies:
        header = f"From: ops@{customer.lower().replace(' ', '').replace('&', '')}.in\nCustomer: {customer}\n"
        (DATA_DIR / "emails" / filename).write_text(header + body + "\n", encoding="utf-8")

    gold_path = DATA_DIR / "evals" / "email_gold_15.jsonl"
    with gold_path.open("w", encoding="utf-8") as f:
        for rec in gold_records:
            f.write(json.dumps(rec) + "\n")

    return gold_records


def main() -> None:
    ensure_dirs()
    catalog = generate_catalog()
    order_audit_key = generate_orders_db(catalog)
    policy_files = generate_policies()
    gold_emails = generate_emails()

    manifest = {
        "catalog_count": len(catalog),
        "orders_count": 500,
        "policies_count": len(policy_files),
        "emails_count": 30,
        "gold_labeled_emails_count": len(gold_emails),
        "contradictory_policies": ["returns_2024.md", "returns_2026.md"],
        "table_policies": ["bulk_pricing.md", "hazardous_goods.md"],
        **order_audit_key,
    }
    manifest_path = DATA_DIR / "seed_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 0 Seed Generation Complete ===")
    print(f"- Catalog SKUs      : {manifest['catalog_count']} (data/catalog.csv)")
    print(f"- SQLite Orders     : {manifest['orders_count']} (data/orders.db)")
    print(f"- Price Mismatches  : {len(manifest['planted_pricing_mismatches'])} planted & logged")
    print(f"- Policy Violations : {len(manifest['planted_policy_violations'])} planted & logged")
    print(f"- Policy Documents  : {manifest['policies_count']} (data/policies/*.md)")
    print(f"- Customer Emails   : {manifest['emails_count']} (data/emails/*.txt)")
    print(f"- Answer Key        : {manifest_path}")


if __name__ == "__main__":
    main()