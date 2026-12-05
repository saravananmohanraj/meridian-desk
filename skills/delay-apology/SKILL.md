---
name: delay-apology
summary: End-to-end SLA remediation workflow for orders delayed more than 5 days past promised_date.
---

# Skill: Delayed Order Apology & SLA Credit (`delay-apology`)

## Trigger Conditions
Use this skill whenever an order is in `delayed` status for more than 5 calendar days past `promised_date` or when an operator requests a delay apology / SLA credit calculation.

## Required Step Sequence
1. Fetch live order header and line items with `get_order(order_id)` and verify `status == 'delayed'`.
2. Check live warehouse stock via `check_stock(sku)` for **every** SKU on the order (split-dispatch vs backorder).
3. Query `search_policies` for `POL-SHP-2026 Section 4.2` (`[shipping_and_delays.md#3]`) and `POL-FIN-2026` (`[refund_approvals.md#2]`).
4. Compute the 5% SLA delay credit capped at ₹5,000 per order using `calculate` or `scripts/sla_credit_calc.py` in `run_python_sandbox`.
5. Recall any customer courier/gate preferences via `recall_customer_memory(customer)`.
6. Draft the formal apology via `draft_email(to, subject, body)` citing the exact `MS-XXXXX` order ID, `[shipping_and_delays.md#3]`, in-stock vs out-of-stock SKUs, and the exact capped SLA credit.