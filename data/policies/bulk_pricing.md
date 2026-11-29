# Bulk & Volume Discount Schedule
Effective Date: 2026-01-15
Document ID: POL-PRC-2026

### Standard Governance, Scope & Recordkeeping
This standard operating policy applies to all domestic commercial transactions fulfilled by Meridian Supply Co. across its Mumbai, Pune, Chennai, Hyderabad, and Ahmedabad distribution hubs. Regional warehouse supervisors, customer-operations specialists, inside sales coordinators, and automated operations assistants must follow the procedures documented below without verbal deviation.

All customer requests governed by this document require a valid corporate account code, purchase order reference, or tax invoice identifier recorded in the central ERP ledger. Supporting shipping manifests, gate-pass stamps, carrier proof-of-delivery receipts, and quality inspection photographs must be archived for seven fiscal years for statutory and internal audit verification. Requests that fall outside the operational parameters stated in the sections below require written escalation to the Regional Operations Controller prior to customer commitment.

## 1. Volume Tier Eligibility & Consolidation Rules
### 1.1 Single-SKU Line Aggregation
Standard volume discounts apply strictly per individual catalog SKU ordered on a single confirmed purchase order for dispatch to one plant destination. Quantities of different valve sizes, mixed fastener grades, or multi-date blanket call-offs cannot be combined to reach a higher discount bracket unless covered by a signed Master Supply Agreement.

### 1.2 Interaction with Promotional Quotes & Contract Pricing
Published tier percentages below apply automatically to list prices in `catalog.csv` and cannot be stacked on top of negotiated annual rate contracts, clearance markdowns, or SLA delay credits. All invoice currency calculations are denominated in Indian Rupees (INR) exclusive of applicable GST.

## 2. Standard Line-Item Volume Discount Tiers

| Tier Code | Quantity Tier (Units per SKU) | Discount Percentage | Approval Level | Payment Terms Allowed | Quarterly Rebate Cap (INR) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TIER-1 | 1 to 49 units | 0% (Catalog Unit Price) | Automatic System | Net 30 / Prepaid | ₹0 |
| TIER-2 | 50 to 99 units | 5% | Automatic System | Net 30 | ₹5,000 |
| TIER-3 | 100 to 249 units | 8% | Automatic System | Net 30 | ₹12,500 |
| TIER-4 | 250 to 499 units | 12% | Automatic System | Net 30 / Net 45 | ₹25,000 |
| TIER-5 | 500 to 999 units | 16% | Regional Sales Director | Net 45 | ₹45,000 |
| TIER-6 | 1,000 to 2,499 units | 18.5% | VP Commercial Ops | Net 45 / Net 60 | ₹80,000 |
| TIER-7 | 2,500+ units | 21% | Chief Commercial Officer | Net 60 | ₹1,50,000 |

## 3. Billing Accuracy Guarantee & Audit Variance Rules
Every billed line-item unit price in `orders.db` must equal the active `catalog.csv` unit price minus any eligible single-SKU quantity tier discount above. Any unapproved upward or downward variance between billed unit price and catalog list price constitutes a billing discrepancy that must be flagged during quarterly order audits and adjusted via credit or debit memo.
