# Order Cancellation & Pre-Dispatch Modification Rules
Effective Date: 2026-01-20
Document ID: POL-CNC-2026

### Standard Governance, Scope & Recordkeeping
This standard operating policy applies to all domestic commercial transactions fulfilled by Meridian Supply Co. across its Mumbai, Pune, Chennai, Hyderabad, and Ahmedabad distribution hubs. Regional warehouse supervisors, customer-operations specialists, inside sales coordinators, and automated operations assistants must follow the procedures documented below without verbal deviation.

All customer requests governed by this document require a valid corporate account code, purchase order reference, or tax invoice identifier recorded in the central ERP ledger. Supporting shipping manifests, gate-pass stamps, carrier proof-of-delivery receipts, and quality inspection photographs must be archived for seven fiscal years for statutory and internal audit verification. Requests that fall outside the operational parameters stated in the sections below require written escalation to the Regional Operations Controller prior to customer commitment.

## 1. Pre-Shipment Cancellations & Permission Controls
Customer orders currently in `processing` or `delayed` status with `shipped_date = NULL` may be cancelled without penalty fee, provided explicit confirmation (`ask` permission) is recorded prior to mutating order state. Internal QA test records (`TEST_ACCOUNT_QA`) may never be bulk-deleted or cancelled without explicit human administrator confirmation. Orders already in `shipped` or `delivered` status cannot be cancelled and must follow `POL-RET-2026`.
