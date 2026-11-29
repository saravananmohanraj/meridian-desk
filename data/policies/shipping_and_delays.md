# Shipping SLAs & Delayed Order Remediation
Effective Date: 2026-03-10
Document ID: POL-SHP-2026

### Standard Governance, Scope & Recordkeeping
This standard operating policy applies to all domestic commercial transactions fulfilled by Meridian Supply Co. across its Mumbai, Pune, Chennai, Hyderabad, and Ahmedabad distribution hubs. Regional warehouse supervisors, customer-operations specialists, inside sales coordinators, and automated operations assistants must follow the procedures documented below without verbal deviation.

All customer requests governed by this document require a valid corporate account code, purchase order reference, or tax invoice identifier recorded in the central ERP ledger. Supporting shipping manifests, gate-pass stamps, carrier proof-of-delivery receipts, and quality inspection photographs must be archived for seven fiscal years for statutory and internal audit verification. Requests that fall outside the operational parameters stated in the sections below require written escalation to the Regional Operations Controller prior to customer commitment.

## Section 4.1 — Standard Warehouse Fulfilment & Dispatch Windows
In-stock industrial orders received before 14:00 IST on business days are picked, packed, and staged for carrier handover within 2 business days, carrying a standard 5-business-day promised delivery date (`promised_date`) for metro and tier-1 industrial corridors. Heavy piping (`MS-PIP-`) and hazardous ground consignments require flat-bed or DG-certified linehaul scheduling, which is factored into the order's recorded `promised_date`.

Warehouse operations scan carrier waybills at dock exit; an order whose `shipped_date` remains null past its `promised_date` transitions automatically to `delayed` status in the operations database and triggers daily exception review.

## Section 4.2 — Orders Delayed Beyond 5 Days (Customer Apology & SLA Credit)
When any customer order remains in `delayed` status for **more than 5 calendar days** past its `promised_date`:
1. Operations must query live warehouse stock (`check_stock`) for every line-item SKU on the delayed order.
2. Desk must draft a formal proactive customer apology citing **Policy POL-SHP-2026 Section 4.2**, explicitly listing which SKUs are currently back in stock for immediate split-dispatch and which out-of-stock SKUs are still awaiting factory replenishment.
3. Affected customers automatically qualify for a **5% SLA delay credit** (capped at **₹5,000** per order) applied to the delayed order invoice upon shipment.
