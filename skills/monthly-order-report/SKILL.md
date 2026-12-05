---
name: monthly-order-report
summary: Generates executive catalog and order KPI summaries (category valuation, zero-stock rates, delayed exposure).
---

# Skill: Monthly Order & Catalog Executive Report (`monthly-order-report`)

## Trigger Conditions
Use this skill when asked for a monthly executive summary, catalog stock valuation breakdown, or category zero-stock health report.

## Required Step Sequence
1. Call `run_python_sandbox` mounting `catalog.csv` (and optionally `skill:monthly-order-report/aggregate_orders.py`) to compute exact per-category inventory valuation (`price * stock`) and zero-stock SKU counts.
2. Exclude `TEST_ACCOUNT_QA` orders (`MS-10498`, `MS-10499`, `MS-10500`) from revenue and delayed-order KPIs.
3. Present a Markdown table sorted by total inventory value descending, followed by out-of-stock risk highlights.