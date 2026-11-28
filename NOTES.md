# Meridian Desk — Engineering & Break-It Notes

## Challenge 1 — One Call (`ch01`)
_Executed: 2026-11-28 13:37:49_

### Break It 1: No Memory Between Calls (Statelessness)
- **Call 1 (`desk ask "My name is Ravi."` — 4.05s):**
```text
Hi Ravi, I'm Desk, Meridian Supply Co.'s customer-operations assistant. I can help with order status, product availability, quotes, returns, shipping, and account questions across our catalog, including valves, pumps, fasteners, PPE, piping, sensors, electrical components, and hazardous goods.

What can I help you with today?

--- Usage: in=107 tok | out=153 tok | latency=2667ms (2.67s) | est_cost=$0.002616 | model=bedrock:global.anthropic.claude-sonnet-5-5 ---
```
- **Call 2 (`desk ask "What is my name?"` — 4.47s):**
```text
I don't have your name. I can't see any account or profile details in this conversation, and you haven't mentioned it yet.

If you tell me your name, I'll use it. If you need help with an order, quote, account, or product question, send me your company name or account number and what you need.

--- Usage: in=104 tok | out=143 tok | latency=3154ms (3.15s) | est_cost=$0.002457 | model=bedrock:global.anthropic.claude-sonnet-5-5 ---
```
- **Finding:** Every HTTP call is stateless. Without resending message history, Call 2 has zero memory of Call 1 (fixed in Challenge 2).

### Break It 2: Blank-Terminal Wait Time (No Streaming)
- **Prompt:** 500-word industrial valve & pump engineering comparison.
- **Blank-terminal wait before first character appeared:** **11.58 seconds**.
```text
# Maintenance Guide: Brass Ball Valves, Stainless Gate Valves, and Cast-Iron Submersible Sump Pumps

## 1. Pressure Ratings

| Equipment | Typical Rating | Notes |
... [truncated in notes] ...
--- Usage: in=189 tok | out=1024 tok | latency=10263ms (10.26s) | est_cost=$0.015927 | model=bedrock:global.anthropic.claude-sonnet-5-5 ---
```
- **Finding:** Blocking `invoke_model` / `chat.completions.create` holds output until generation completes, leaving the terminal frozen (fixed via token streaming in Challenge 2).

### Break It 3: Unsourced Policy Hallucination / Guessing
- **Prompt:** `"What is Meridian's return window for opened items?"` (5.98s)
```text
I don't have Meridian's return window for opened items, and I don't want to guess at a number that could affect your order or a customer commitment.

Here's how to get a firm answer:

- **Sales order or invoice terms:** Return terms are usually printed on the order acknowledgment or invoice.
- **Your account rep or Customer Operations:** They can confirm the window for your account, since negotiated terms can differ from standard ones.
- **Product category:** Opened-item eligibility often varies for hazardous goods, PPE, calibrated sensors, and custom or special-order items. Confirm the category before promising anything.

If you give me the item type, order number, and approximate delivery date, I can help draft a return request or an escalation note to the right team.

--- Usage: in=113 tok | out=339 tok | latency=4658ms (4.66s) | est_cost=$0.005424 | model=bedrock:global.anthropic.claude-sonnet-5-5 ---
```
- **Finding:** Desk cannot read `data/policies/returns_2026.md` yet (actual policy: 30 calendar days with a 10% restocking fee, superseding the 2024 15-day / 25% rule). It either invents generic B2B terms or admits it lacks Meridian policy access (fixed via RAG in Challenges 4–5).

---

## Challenge 2 — Conversation (`ch02`)
_Executed: 2026-11-28 14:20:48_

### Break It 1: Five Customer Emails x 3 Runs -> Python Parsing Failure
- **Run 1** (`len=1123 chars`) — `json.loads() FAILED -> JSONDecodeError: Expecting value (line 1, col 1)`
```text
Here are the lines as a Python list. Where an email gave no SKU, I set `sku` to `None` and kept the customer's wording in `description`. I didn't guess SKUs, since I can't verify them without the catalog.

```python
from datetime import date

lines = [
    # EMAIL 1 - email_01.txt
    {"source_file": "email_01.txt", "customer": "Kaveri Heavy Engineering",
     "contact": "procurement@kaveriheavyengineering.in", "line_type": "order",
     "sku": "MS-VLV-0200", "description": None, "quantity": 40, "uom": "units",
... [truncated] ...
```
- **Run 2** (`len=1290 chars`) — `json.loads() FAILED -> JSONDecodeError: Expecting value (line 1, col 1)`
```text
Several lines have no SKU in the email, so I set `sku` to `None` and kept the customer's description. I did not guess SKUs, and they need to be matched against the catalog. The return in Email 4 is a separate record type so it doesn't load as an order line.

```python
order_lines = [
    # Email 1
    {"source": "email_01.txt", "customer": "Kaveri Heavy Engineering",
     "sku": "MS-VLV-0200", "description": None,
     "quantity": 40, "uom": "units", "required_by": "2026-12-02", "urgent": True},
    {"source": "email_01.txt", "customer": "Kaveri Heavy Engineering",
     "sku": "MS-PPE-0110", "description": None,
... [truncated] ...
```
- **Run 3** (`len=1182 chars`) — `json.loads() FAILED -> JSONDecodeError: Expecting value (line 1, col 1)`
```text
Here are the lines as a Python list. Where an email gave only a description and no SKU, I set `sku` to `None` rather than guess. I can't map descriptions to SKUs without catalog access.

```python
from datetime import date

lines = [
    # EMAIL 1
    {"source": "email_01.txt", "customer": "Kaveri Heavy Engineering", "line_type": "order",
     "sku": "MS-VLV-0200", "description": None, "quantity": 40, "unit": "units",
     "requested_date": date(2026, 12, 2), "needs_review": False},
... [truncated] ...
```
- **Finding:** Conversational prose, Markdown code fences, commentary, inconsistent field names (`sku` vs `item`, null handling), and multi-intent ambiguity make `json.loads()` fail directly and prevent reliable downstream automation (fixed in Challenge 3 via Pydantic schemas + repair loop).

### Break It 2: 40-Turn Chat & Turn 2 Amnesia (Parked for Challenge 9)
- **Setup:** `max_history_tokens=750`; Turn 2 planted `GATE-7749` and `Dock 4 closes at 15:30 IST` for Kaveri Heavy Engineering, followed by 38 operational turns, a `/save` + `/load` round-trip, and a Turn 41 recall query.
- **Sliding-Window Telemetry:** Evicted **38 old messages** across 40 turns; Turn 41 prompt stayed bounded at **993 input tokens** (34444 cumulative session tokens).
- **Turn 2 Assistant Reply:**
```text

```
- **Turn 41 Recall Reply (Asking for Turn 2 Gate Pass Code):**
```text
You didn't give me a gate pass code or a Dock
```
- **Finding:** Naive sliding-window truncation prevents context overflow and linear cost explosion, but permanently forgets critical customer facts from early turns. We park this result until Challenge 9 (Context Compaction, Scratchpad & Long-Term Customer Memory).

---
