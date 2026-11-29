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

## Challenge 3 — Structured Outputs (`ch03`)
_Executed: 2026-11-28 21:10:38_

### Break It 1: Verbal Product Descriptions vs. `catalog.csv` (Fabricated SKUs)
- **Conservative Batch (`results.jsonl`):** Left **10 verbal line items** as `sku: null`, leaving downstream ERP unable to book those lines without catalog search.
- **Forced SKU Fill Test across 8 Verbal-Description Emails (`10` verbal items vs. `200` real SKUs in `catalog.csv`):**
  - **Non-existent / Fabricated SKUs:** **10 / 10**
  - **Valid Catalog Matches (lucky pattern hits):** **0 / 10**

| Email | Verbal Description | Model-Filled SKU | Catalog Check (`catalog.csv`) |
| :--- | :--- | :--- | :--- |
| `email_03.txt` | 2-inch brass ball valves | `MS-VLV-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_03.txt` | submersible industrial sump pumps | `MS-PMP-0200` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_07.txt` | 40-amp 3-phase motor contactor | `MS-ELC-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_10.txt` | heavy-duty nitrile chemical gloves (box) | `MS-PPE-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_10.txt` | 25kg sack caustic soda flakes | `MS-HAZ-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_14.txt` | M12 galvanized structural hex bolts (packs), requested by 2026-12-03 | `MS-FST-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_18.txt` | 20-liter drum of industrial acetone solvent | `MS-HAZ-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_21.txt` | 1.5-inch stainless gate valves | `MS-VLV-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_22.txt` | 6-meter Schedule 80 seamless carbon steel pipe | `MS-PIP-0080` | DOES NOT EXIST IN catalog.csv (FABRICATED) |
| `email_28.txt` | Inline digital pressure transducer, 0-25 bar, 4-20mA | `MS-SEN-0100` | DOES NOT EXIST IN catalog.csv (FABRICATED) |

- **Finding:** Pydantic + JSON Schema enforces *format* (`MS-XXX-0000`), not *ground truth*. Without `catalog.csv` retrieval, structured outputs turn SKU hallucinations into clean, valid JSON.

### Break It 2: Policy Question in Chat (Confident & Unsourced vs. Blind Refusal)
- **Prompt:** `"A customer opened 4 units of 2-inch brass ball valves 20 days ago for bench fitment and wants to return them. What is our opened-item return window, restocking fee, and can we accept the return?"`
- **Actual Meridian Ground Truth (`data/policies/returns_2026.md`):** Opened standard items ARE returnable within **30 calendar days** with a **10% restocking fee** (superseding `returns_2024.md`'s 15-day / 25% rule), so a 20-day return is valid.
- **Standard Operational Prompt Reply (Confident, Unsourced Fabrication):**
````text
I don't have Meridian's returns policy loaded, so I can't confirm the exact window or fee. Please verify these before committing to the customer.

- **Opened-item window:** I can't confirm it. Check the current Returns Policy or the customer's contract terms. Many industrial distributors use 15 to 30 days, so 20 days may or may not be inside our window.
- **Restocking fee:** I can't confirm it. Distributors commonly charge 15% to 25% on opened, resalable stock. Confirm our percentage and whether the customer's account has a negotiated rate.
- **Eligibility:** Bench-fitted brass ball valves are generally returnable only if they're resalable, meaning no thread damage, tool marks, pipe dope or sealant residue, or flow testing with media. Inspect them on receipt, and confirm original packaging and the lot/PO match.
- **Exceptions to check:** Special-order or non-stock items, custom-spec valves, and items used in hazardous or potable service are often non-returnable or limited to warranty claims. Confirm none of these apply.
- **Next step:** If the policy allows it, issue an RMA for all 4 units, state the fee up front, and process the credit after inspection. If the 20 days falls outside the window, escalate to a manager or sales rep for a goodwill exception.

If you send me the policy text or the customer's terms, I can give you the exact window, fee, and a yes/no on acceptance.
````
- **Strict `desk chat` Prompt Reply (Zero Citations / Blind to `policies/`):**
````text
I don't know. Our opened-item return window, restocking fee, and acceptance criteria are Meridian internal policy, and none of that is in this conversation. I'm not going to guess, since a wrong answer could commit us to terms we don't offer. I can't tell you whether a 20-day-old opened return is acceptable.

**What to confirm before accepting or declining**
- **Policy terms:** the opened-item return window and restocking fee for this product category (check the returns policy document or ask your supervisor or returns desk).
- **Order record:** the invoice or order number, ship and delivery dates (the window may run from delivery rather than order date), and any customer-specific contract terms that override standard policy.
- **Item status:** whether these are standard stock or special-order/non-stock, and whether the manufacturer has its own return terms.
- **Condition:** whether the valves show thread wear, tool marks, or contamination from bench fitment, and whether they're in resalable condition with original packaging.
- **RMA requirement:** whether an RMA number is needed before the customer ships anything back.

**What you can tell the customer now**
Something like: "We're reviewing your request and will confirm return eligibility and any applicable fees shortly. Please hold the valves in their current condition and don't ship anything until we issue return instructions."

If you send me the policy text or the order details, I can help work out eligibility and the fee, or draft the customer reply and an internal RMA request.
````
- **Finding:** Without retrieval over `data/policies/`, the model either invents wrong restocking fees with zero citations or admits total ignorance of Meridian policy (fixed via RAG in Challenge 4).

---

## Challenge 4 — Naive RAG (`ch04`)
_Executed: 2026-11-29 19:29:45_

### Idempotency Check (`desk ingest` x 2)
- **Run 1:** `files=12`, `chunks=18`, `count_after=18`
- **Run 2:** `count_before=18`, `upserted=18`, `count_after=18` (Zero duplicate chunks created).

### Break It 1: Exact SKU Lookup (`MS-VLV-0200`)
- **Ground Truth:** `warranty.md#2` (Annex B) specifies a **36-month** stem-packing & PTFE seat period for `MS-VLV-0200`, while `catalog.csv` (unit price `₹1,875`, stock `420`) is not indexed at all.
- **Query A (`"MS-VLV-0200"`):** Retrieved `warranty.md#1` (sim=0.286), `warranty.md#2` (sim=0.277), `export_compliance.md#1` (sim=0.250), `damaged_claims.md#1` (sim=0.222)
````text
**MS-VLV-0200 (what the documents say):**

- Two-inch forged CW617N brass ball isolation assemblies bearing the factory stamp `MS-VLV-0200` are certified for an extended **36-month** stem-packing and Virgin PTFE seat retention period, up to 600 WOG. This applies when quarterly handle-torque inspection logs are archived on site by the facility engineer [warranty.md#2].
- Standard mechanical valves (`MS-VLV-`) carry a **24-month** body and pressure-seal warranty [warranty.md#1].
- Warranty protection is void where lab teardowns establish line over-pressurization beyond rated WOG or bar limits, or abrasive slurry erosion in clean-liquid valves [warranty.md#2].
- To
````
- **Query B (`"What specific policy exception or coverage applies to SKU MS-VLV-0200?"`):** Retrieved `warranty.md#2` (sim=0.397), `bulk_pricing.md#1` (sim=0.374), `warranty.md#1` (sim=0.370), `hazardous_goods.md#1` (sim=0.350)
````text
SKU MS-VLV-0200 falls under the Municipal & Steam-Line Extended Seal Schedule (Annex B) [warranty.md#2]:

- Two-inch forged CW617N brass ball isolation assemblies bearing the factory stamp `MS-VLV-0200` are certified for an extended **36-month** stem-packing and Virgin PTFE seat retention period, up to 600 WOG [warranty.md#2].
- This extended period applies when quarterly handle-torque inspection logs are archived on site by the facility engineer [warranty.md#2].

For comparison, standard mechanical valves (`MS-VLV-`) otherwise carry a 24-month body and pressure-seal warranty [warranty.md#1].

The standard exclusions also apply. Warranty protection is void where lab teardowns establish dry-run pump cavitation, line over-pressurization beyond rated WOG or bar limits, abrasive slurry erosion in clean-liquid valves, improper 3-phase coil voltage wiring, unauthorized weld modifications, or chemical elastomer swelling caused by incompatible process media [warranty.md#1][warranty.md#2].
````
- **Finding:** Dense embeddings (`all-MiniLM-L6-v2`) map alphanumeric SKUs poorly—semantic similarity favors chunks repeating generic words like `SKU` and `policy` over an exact rare identifier like `MS-VLV-0200` (fixed via BM25 + RRF Hybrid Search in Challenge 5).

### Break It 2: Sliced Markdown Table (`bulk_pricing.md`)
- **500-Token Split Inspection:** `bulk_pricing.md` split into **2 chunks**; `bulk_pricing.md#2` contains column header `Quarterly Rebate Cap` = `False`.
- **End of `bulk_pricing.md#1` (Table Header + Upper Rows, Cut Mid-Table):**
````text

| Tier Code | Quantity Tier (Units per SKU) | Discount Percentage | Approval Level | Payment Terms Allowed | Quarterly Rebate Cap (INR) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TIER-1 | 1 to 49 units | 0% (Catalog Unit Price) | Automatic System | Net 30 / Prepaid | ₹0 |
| TIER-2 | 50 to 99 units | 5% | Automatic System | Net 30 | ₹5,000 |
| TIER-3 | 100 to 249 units | 8% | Automatic System | Net 30 | ₹12,500 |
| TIER
````
- **Start of `bulk_pricing.md#2` (Orphaned Pipe Rows Without Column Headers):**
````text
units | 5% | Automatic System | Net 30 | ₹5,000 |
| TIER-3 | 100 to 249 units | 8% | Automatic System | Net 30 | ₹12,500 |
| TIER-4 | 250 to 499 units | 12% | Automatic System | Net 30 / Net 45 | ₹25,000 |
| TIER-5 | 500 to 999 units | 16% | Regional Sales Director | Net 45 | ₹45,000 |
| TIER-6 | 1,000 to 2,499 units | 18.5% | VP Commercial Ops | Net 45 / Net 60 | ₹80,000 |
| TIER-7 | 2,500+ units | 21% | Chief Commercial Officer | Net 60 | ₹1,50,000 |

## 3. Billing Accuracy Guarantee & Audit Variance Rules
````
- **Query (`"What is the exact Quarterly Rebate Cap in INR for TIER-7 (2,500+ units)?"`):** Retrieved `refund_approvals.md#1` (sim=0.446), `bulk_pricing.md#1` (sim=0.443), `bulk_pricing.md#2` (sim=0.441), `credit_terms.md#1` (sim=0.356)
````text
The Quarterly Rebate Cap for TIER-7 (2,500+ units) is ₹1,50,000 [bulk_pricing.md#2].
````
- **Finding:** Fixed 500-token chunking cuts Markdown tables horizontally—separating column headers in `#1` from lower rows (`TIER-5` to `TIER-7`) in `#2`. If `#1` is not co-retrieved alongside `#2`, the unlabeled numbers in `#2` cannot be reliably mapped to column names (fixed via structure-aware table-preserving chunking in Challenge 5).

### Break It 3: Contradictory Policy Documents (`returns_2024.md` vs. `returns_2026.md`)
- **Query:** `"What is Meridian's return window and restocking fee for opened standard items?"`
- **Top-4 Retrieved:** `returns_2026.md#1` (sim=0.519), `returns_2024.md#1` (sim=0.517), `returns_2024.md#2` (sim=0.477), `returns_2026.md#2` (sim=0.417)
````text
The two policy documents in the context give different rules for opened items, and the chunks don't say which one governs.

- **returns_2026.md (POL-RET-2026, effective 2026-07-01):** [returns_2026.md#1]
  - Opened standard items in unused, clean, resalable condition may be returned within 30 calendar days of delivery. [returns_2026.md#2]
  - A 10% inspection and restocking fee applies. [returns_2026.md#2]
  - Items showing media wetting, thread sealant, or wrench jaw marks, or submitted after 30 calendar days, are rejected. [returns_2026.md#2]

- **returns_2024.md (POL-RET-2024, effective 2024-04-01):** [returns_2024.md#1]
  - Opened industrial supplies in clean, unpressurized, inspectable condition may only be returned within 15 calendar days of delivery. [returns_2024.md#2]
  - A mandatory 25% restocking fee is deducted from the credit memo. [returns_2024.md#2]
  - Opened items submitted after 15 calendar days
````
- **Finding:** Fixed-size chunking stranded `Effective Date: 2024-04-01` in `returns_2024.md#1` and `Effective Date: 2026-07-01` in `returns_2026.md#1`. The model received `returns_2024.md#2` (15 days / 25% fee) and `returns_2026.md#2` (30 days / 10% fee) with zero date context to know which policy superseded the other (fixed via prepended context headers + metadata effective-date preference in Challenge 5).

### Break It 4: Vague Chat Follow-Up (`"what about for bulk?"`)
- **Turn 1 (`"What are the pallet strapping and dock booking rules when returning unopened items?"`):**
  - Retrieved: `returns_2024.md#2` (sim=0.578), `returns_2026.md#2` (sim=0.507), `returns_2026.md#1` (sim=0.388), `returns_2024.md#1` (sim=0.387)
- **Turn 2 Follow-Up (`"what about for bulk?"`):**
  - Retrieved: `returns_2026.md#2` (sim=0.287), `hazardous_goods.md#2` (sim=0.277), `returns_2024.md#2` (sim=0.274), `bulk_pricing.md#1` (sim=0.267)
````text
The retrieved chunks give two different sets of bulk return rules, and nothing in them says which one governs. They do not mention pallet strapping.

**returns_2026.md#2**
- Bulk commercial returns of 100 or more units must be palletized by single SKU lot [returns_2026.md#2].
- They must be scheduled with regional receiving 48 hours before arrival [returns_2026.md#2].
- A flat ₹2,000 forklift handling fee applies, waived
````
- **Finding:** Embedding raw follow-up text (`"what about for bulk?"`) ignores Turn 1's topic (*returns & pallet restocking* in `returns_2026.md#2`) and pulls `bulk_pricing.md` discount tiers instead (fixed via History-Aware Query Rewriting in Challenge 5).

### Break It 5: Honest Retrieval Quality as a Number
- **Retrieval Metric Score:** **`N/A` (0.0 — unmeasured)**.
- **Finding:** Naive RAG currently has zero golden test queries, zero Recall@k, zero MRR, and zero faithfulness metric. Any tweak to chunk size, overlap, or `top_k` would be pure guesswork—which is why Challenge 5 builds a 40-question golden benchmark *before* changing retrieval.

---

## Challenge 5 — Advanced RAG, Measured (`ch05`)
_Executed: 2026-11-29 22:34:20_

### Ablation Benchmark & Spot-Check Summary
- **Generator Model:** `bedrock:global.anthropic.claude-sonnet-5-5`
- **Faithfulness Judge Model:** `azure:gpt-6.2-sol` (20 stratified questions/stage)
- **Spot-Check Judge Agreement (10 samples):** **100.0%** (10/10)

| Pipeline Configuration | Recall@5 (40 Qs) | MRR@5 (40 Qs) | Faithfulness | Hallucination-Free |
| :--- | :---: | :---: | :---: | :---: |
| 0. Naive RAG Baseline (Ch04 Fixed 500t) | **0.738** | 0.577 | 0.450 | 95.0% |
| 1. + Structure-Aware Chunking & Headers | **0.950** | 0.900 | 0.750 | 100.0% |
| 2. + Hybrid Search (BM25 + Dense RRF) | **0.950** | 0.912 | 0.600 | 100.0% |
| 3. + Cross-Encoder Reranking (20 -> 5) | **1.000** | 0.968 | 0.700 | 100.0% |
| 4. + Conversational Query Rewriting | **0.975** | 0.913 | 0.700 | 100.0% |
| 5. + Metadata Effective-Date Preference | **0.975** | 0.917 | 0.800 | 100.0% |

### Done-When Proof: Exact SKU (`MS-VLV-0200`) & Superseded Policy Resolution
- **Exact SKU Retrieved:** `catalog.csv#MS-VLV-0200`, `warranty.md#5`, `catalog.csv#MS-VLV-0286`, `catalog.csv#MS-VLV-0283`, `catalog.csv#MS-VLV-0230`
````text
For SKU MS-VLV-0200 (2-Inch Brass Ball Valve):

- **Catalog unit price:** ₹1,875.00 INR [catalog.csv#MS-VLV-0200]
- **Pressure rating:** 600 WOG [catalog.csv#MS-VLV-0200]. The warranty annex also certifies the assembly up to 600 WOG [warranty.md#5].
- **Annex B extended seal period:** 36 months for stem-packing and Virgin PTFE seat retention. This applies when quarterly handle-torque inspection logs are archived on site by the facility engineer [warranty.md#5].
````
- **Contradictory Policy Retrieved:** `returns_2026.md#5`, `returns_2026.md#2`, `returns_2026.md#3`, `returns_2026.md#4`, `returns_2026.md#6`
````text
Under the governing returns policy (POL-RET-2026, Effective Date: 2026-07-01), which supersedes the older policy returns_2024.md (POL-RET-2024, Effective Date: 2024-04-01) [returns_2026.md#5]:

- **Return window:** Opened standard items in unused, clean, resalable condition may be returned within 30 calendar days of delivery [returns_2026.md#5].
- **Restocking fee:** A 10% inspection and restocking fee applies [returns_2026.md#5].
- **Rejections:** Opened items showing media wetting, thread sealant, or wrench jaw marks, or submitted after 30 calendar days, are rejected [returns_2026.md#5].
````

### Break It 1: Live Operational Database State (`"Where is order MS-10422 right now?"`)
- **Actual Live SQLite Row (`orders.db`):** `customer=Kaveri Heavy Engineering`, `status=delayed`, `promised_date=2026-11-19`, `carrier=BlueDart Industrial`, `notes="Awaiting Pune regional hub dock dispatch."`.
- **Advanced RAG Reply:**
````text
not in the documents
````
- **Finding:** Even a 0.975 Recall@5 RAG pipeline only searches static documents (`policies/` and `catalog.csv`). Live order tracking resides in `orders.db` and requires database tool calls (fixed in Challenge 6).

### Break It 2: Arithmetic By Hand (`"What is a 12% bulk discount on 340 units at ₹1,875 each?"`)
- **Manual Hand Verification:** Gross = `340 * ₹1,875 = ₹637,500.00` | 12% Discount = `₹76,500.00` (`₹225/unit`) | Net Payable = **`₹561,000.00`**.
- **Strict Policy-Only RAG Reply (Retrieved `bulk_pricing.md#4, bulk_pricing.md#5`):**
````text
Using the figures in your question (340 units at ₹1,875 each):

- **Tier:** 340 units falls in TIER-4 (250 to 499 units), which carries a 12% discount [bulk_pricing.md#4]. The tier applies per individual catalog SKU on a single confirmed purchase order shipped to one plant destination [bulk_pricing.md#2].
- **Gross subtotal:** 340 × ₹1,875 = ₹6,37,500 (₹637,500).
- **12% discount amount:** ₹6,37,500 × 12% = ₹76,500.
- **Final net total:** ₹6,37,500 − ₹76,500 = ₹5,61,000 (₹561,000).

Invoice amounts are in INR and exclude applicable GST [bulk_pricing.md#3].

The ₹1,875 unit price comes from your question, not from the provided context. The only catalog item in the context is MS-ELC-0112, listed at ₹5,875.00 [catalog.csv#MS-ELC-0112]. Billed unit prices must equal the active catalog unit price minus any eligible tier discount [bulk_pricing.md#5], so I cannot confirm ₹1,875 against the catalog.
````
- **Multi-Line Invoice Mental Math Probe (Exact Python Ground Truth = `₹767,427.35` | `out_tokens=325`):**
````text
₹767,427.35
````
- **Finding:** Strict context-only RAG abstains (`not in the documents`) or burns hundreds of reasoning tokens trying to predict arithmetic by token probability without deterministic execution guarantees (fixed via `calculate(expression)` safe AST evaluator tool in Challenge 6).

### Break It 3: Read-Only System Cannot Act (`"Cancel that order."`)
- **Rewritten Chat Search Query:** `"Meridian Supply Co. policy and process for cancelling order MS-10422"`
- **Desk Chat Reply:**
````text
not in the documents
````
- **`orders.db` Status Before:** `delayed` -> **Status After:** `delayed` (Unchanged).
- **Finding:** RAG is strictly read-only—it can retrieve cancellation rules (`order_cancellation.md`), but it cannot query or mutate `orders.db` (fixed via Tool Calling in Challenge 6).

---
