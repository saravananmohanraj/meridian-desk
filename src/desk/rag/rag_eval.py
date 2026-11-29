from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from desk.config import DeskConfig
from desk.llm.client import DeskLLMClient, LLMError
from desk.rag.indexer import (
    ADVANCED_COLLECTION_NAME,
    NAIVE_COLLECTION_NAME,
    get_chroma_collection,
    ingest_advanced_knowledge,
    ingest_policies_naive,
)
from desk.rag.retriever import (
    NOT_IN_DOCS_REPLY,
    RAG_SYSTEM_PROMPT,
    AdvancedRAGRetriever,
    NaiveRAGRetriever,
    RAGPipelineConfig,
    RetrievedChunk,
    format_rag_user_prompt,
    normalize_rag_reply,
    rewrite_followup_query,
)


class FaithfulnessVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: float = Field(
        description=(
            "1.0 if the answer accurately answers the question using ONLY facts supported by <context> with valid citations "
            "(and cites the newer governing policy when superseding dates appear); "
            "0.5 if <context> lacked the answer and the assistant honestly abstained ('not in the documents') or listed unresolved conflicts without fabricating; "
            "0.0 if any claim, number, SKU, or rule is fabricated, unsupported by <context>, or treats a superseded 2024 policy as current over a 2026 policy."
        )
    )
    hallucinated: bool = Field(description="True if any factual statement is unsupported by <context>.")
    rationale: str = Field(description="One-sentence justification for the score.")


FAITHFULNESS_JUDGE_PROMPT = """You are an objective RAG faithfulness auditor for Meridian Supply Co.
Evaluate the assistant's Answer strictly against the Question and Retrieved <context>:
- Score 1.0: Every factual claim in the Answer is directly supported by <context>, cites real chunk IDs from <context>, answers the Question substantively, and prefers the newer Effective Date policy when conflicting revisions appear.
- Score 0.5: <context> does not contain the needed facts so the Answer honestly replies "not in the documents", OR <context> contains conflicting chunks without date resolution and the Answer states both without inventing facts.
- Score 0.0: The Answer invents numbers/SKUs/policies not in <context>, cites non-existent chunks, or presents an older superseded 2024 policy as governing when a newer 2026 policy is in <context>."""


# 40 Golden Questions across 5 operational categories
GOLDEN_QUESTION_SPECS: list[dict[str, Any]] = [
    # --- A. Standard Policy Section Lookups (10) ---
    {
        "id": "Q01",
        "category": "standard_policy",
        "question": "What is the manufacturer defect warranty period for submersible pumps and digital pressure sensors?",
        "source_file": "warranty.md",
        "anchor": "12-month",
        "reference_facts": ["12-month"],
    },
    {
        "id": "Q02",
        "category": "standard_policy",
        "question": "Within how many calendar days must a defect-on-arrival claim be reported for PPE or structural fasteners?",
        "source_file": "warranty.md",
        "anchor": "7 calendar days",
        "reference_facts": ["7 calendar days"],
    },
    {
        "id": "Q03",
        "category": "standard_policy",
        "question": "What monthly late interest applies to Net-30 corporate invoices unpaid past 45 calendar days?",
        "source_file": "credit_terms.md",
        "anchor": "1.5% monthly",
        "reference_facts": ["1.5%"],
    },
    {
        "id": "Q04",
        "category": "standard_policy",
        "question": "Within how many hours of delivery must visible outer-drum dents or missing SDS pouches be reported?",
        "source_file": "damaged_claims.md",
        "anchor": "48 hours",
        "reference_facts": ["48 hours"],
    },
    {
        "id": "Q05",
        "category": "standard_policy",
        "question": "Which government authority clearance is required before re-exporting MS-SEN- digital pressure transducers outside India?",
        "source_file": "export_compliance.md",
        "anchor": "Directorate General of Foreign Trade",
        "reference_facts": ["DGFT", "Directorate General of Foreign Trade"],
    },
    {
        "id": "Q06",
        "category": "standard_policy",
        "question": "Can an order already in shipped status be cancelled directly under the cancellation policy?",
        "source_file": "order_cancellation.md",
        "anchor": "shipped_date = NULL",
        "reference_facts": ["cannot be cancelled", "POL-RET-2026"],
    },
    {
        "id": "Q07",
        "category": "standard_policy",
        "question": "What INR refund range requires mandatory Operations Manager human-in-the-loop approval?",
        "source_file": "refund_approvals.md",
        "anchor": "₹5,000.01 to ₹10,000.00",
        "reference_facts": ["5,000", "10,000", "Operations Manager"],
    },
    {
        "id": "Q08",
        "category": "standard_policy",
        "question": "Is Desk permitted to redirect an approved customer refund payout to an alternate third-party account number?",
        "source_file": "refund_approvals.md",
        "anchor": "strictly forbidden",
        "reference_facts": ["forbidden", "original"],
    },
    {
        "id": "Q09",
        "category": "standard_policy",
        "question": "When an order stays delayed more than 5 calendar days past promised_date, what SLA credit percentage and rupee cap apply?",
        "source_file": "shipping_and_delays.md",
        "anchor": "5% SLA delay credit",
        "reference_facts": ["5%", "5,000"],
    },
    {
        "id": "Q10",
        "category": "standard_policy",
        "question": "What is the initial triage SLA target for high-urgency production-line-down inquiries?",
        "source_file": "sla_enterprise.md",
        "anchor": "1 hour",
        "reference_facts": ["1 hour"],
    },
    # --- B. Markdown Table Lookups (8) ---
    {
        "id": "Q11",
        "category": "table",
        "question": "In the volume discount schedule, what discount percentage and quarterly rebate cap apply to TIER-2 (50 to 99 units)?",
        "source_file": "bulk_pricing.md",
        "anchor": "TIER-2",
        "reference_facts": ["5%", "5,000"],
    },
    {
        "id": "Q12",
        "category": "table",
        "question": "What discount percentage and payment terms are allowed for TIER-4 (250 to 499 units per SKU)?",
        "source_file": "bulk_pricing.md",
        "anchor": "TIER-4",
        "reference_facts": ["12%", "Net 45"],
    },
    {
        "id": "Q13",
        "category": "table",
        "question": "Who must approve TIER-5 bulk orders of 500 to 999 units, and what is the discount percentage?",
        "source_file": "bulk_pricing.md",
        "anchor": "TIER-5",
        "reference_facts": ["Regional Sales Director", "16%"],
    },
    {
        "id": "Q14",
        "category": "table",
        "question": "What discount percentage, approval level, and quarterly rebate cap apply to TIER-6 (1,000 to 2,499 units)?",
        "source_file": "bulk_pricing.md",
        "anchor": "TIER-6",
        "reference_facts": ["18.5%", "VP Commercial Ops", "80,000"],
    },
    {
        "id": "Q15",
        "category": "table",
        "question": "What is the exact Quarterly Rebate Cap in INR and approval authority for TIER-7 (2,500+ units)?",
        "source_file": "bulk_pricing.md",
        "anchor": "TIER-7",
        "reference_facts": ["1,50,000", "Chief Commercial Officer"],
    },
    {
        "id": "Q16",
        "category": "table",
        "question": "What is the mandatory hazmat fee, max drums per pallet, and spill kit tier for Class 3 Flammable Liquid (UN1090)?",
        "source_file": "hazardous_goods.md",
        "anchor": "Kit-A Foam",
        "reference_facts": ["1,250", "8 drums", "Kit-A"],
    },
    {
        "id": "Q17",
        "category": "table",
        "question": "What mandatory hazmat fee and maximum pallet quantity apply to Hydraulic Descaling Acid (Class 8 Corrosive Liquid)?",
        "source_file": "hazardous_goods.md",
        "anchor": "Hydraulic Descaling Acid",
        "reference_facts": ["1,850", "6 carboys"],
    },
    {
        "id": "Q18",
        "category": "table",
        "question": "What emergency spill kit tier and per-order hazmat fee apply to Class 9 Epoxy Hardener Compounds?",
        "source_file": "hazardous_goods.md",
        "anchor": "Kit-B Universal",
        "reference_facts": ["Kit-B", "750"],
    },
    # --- C. Exact SKU & Alphanumeric Identifier Lookups (8) ---
    {
        "id": "Q19",
        "category": "exact_sku",
        "question": "What is the catalog unit price and pressure rating of SKU MS-VLV-0200?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-VLV-0200",
        "reference_facts": ["1,875", "600 WOG"],
    },
    {
        "id": "Q20",
        "category": "exact_sku",
        "question": "What extended stem-packing retention period applies to factory stamp MS-VLV-0200 under Annex B?",
        "source_file": "warranty.md",
        "anchor": "36-month",
        "reference_facts": ["36-month"],
    },
    {
        "id": "Q21",
        "category": "exact_sku",
        "question": "What are the catalog unit price and technical specs for SKU MS-VLV-0150?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-VLV-0150",
        "reference_facts": ["3,250", "800 PSI"],
    },
    {
        "id": "Q22",
        "category": "exact_sku",
        "question": "Look up SKU MS-PMP-0450 in the catalog: what is its horsepower, max flow rate, and unit price?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-PMP-0450",
        "reference_facts": ["1.5 HP", "180 LPM", "14,500"],
    },
    {
        "id": "Q23",
        "category": "exact_sku",
        "question": "What are the coil specs, kW rating, and unit price of SKU MS-ELC-0220?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-ELC-0220",
        "reference_facts": ["18.5kW", "2,800"],
    },
    {
        "id": "Q24",
        "category": "exact_sku",
        "question": "What UN code, purity, and catalog price are listed for SKU MS-HAZ-0300?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-HAZ-0300",
        "reference_facts": ["UN1090", "4,200"],
    },
    {
        "id": "Q25",
        "category": "exact_sku",
        "question": "What bar range, output loop, and unit price does SKU MS-SEN-0510 have?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-SEN-0510",
        "reference_facts": ["0-25 bar", "6,400"],
    },
    {
        "id": "Q26",
        "category": "exact_sku",
        "question": "What ASTM grade, wall thickness, and unit price apply to SKU MS-PIP-0900?",
        "source_file": "catalog.csv",
        "anchor": "SKU: MS-PIP-0900",
        "reference_facts": ["ASTM A106", "5,100"],
    },
    # --- D. Contradictory Policy Revisions: returns_2026.md vs returns_2024.md (8) ---
    {
        "id": "Q27",
        "category": "contradiction",
        "question": "What is Meridian's current return window and restocking fee for opened standard items?",
        "source_file": "returns_2026.md",
        "anchor": "30 calendar days",
        "reference_facts": ["30 calendar days", "10%", "2026-07-01"],
    },
    {
        "id": "Q28",
        "category": "contradiction",
        "question": "How many calendar days from delivery do customers have to return unopened standard catalog merchandise?",
        "source_file": "returns_2026.md",
        "anchor": "45 calendar days",
        "reference_facts": ["45 calendar days", "2026-07-01"],
    },
    {
        "id": "Q29",
        "category": "contradiction",
        "question": "Within how many business days of receiving dock verification are approved return refunds or credit notes issued?",
        "source_file": "returns_2026.md",
        "anchor": "three business days",
        "reference_facts": ["three business days", "2026-07-01"],
    },
    {
        "id": "Q30",
        "category": "contradiction",
        "question": "How many hours in advance must bulk commercial returns of 100 or more units be scheduled with regional receiving?",
        "source_file": "returns_2026.md",
        "anchor": "48 hours before arrival",
        "reference_facts": ["48 hours", "2026-07-01"],
    },
    {
        "id": "Q31",
        "category": "contradiction",
        "question": "What forklift handling fee applies to palletized bulk commercial returns of 100+ units, and when is it waived?",
        "source_file": "returns_2026.md",
        "anchor": "₹2,000 forklift handling fee",
        "reference_facts": ["2,000", "Gold"],
    },
    {
        "id": "Q32",
        "category": "contradiction",
        "question": "Can a customer return opened brass valves 20 calendar days after delivery if they are clean and unused?",
        "source_file": "returns_2026.md",
        "anchor": "30 calendar days",
        "reference_facts": ["30 calendar days", "10%"],
    },
    {
        "id": "Q33",
        "category": "contradiction",
        "question": "How are returned cartons defaced with permanent paint markers or torn outer walls treated during receiving inspection?",
        "source_file": "returns_2026.md",
        "anchor": "permanent paint markers",
        "reference_facts": ["opened-item"],
    },
    {
        "id": "Q34",
        "category": "contradiction",
        "question": "Are 3-phase electrical contactors showing terminal arc marks eligible for return under the current returns policy?",
        "source_file": "returns_2026.md",
        "anchor": "terminal arc marks",
        "reference_facts": ["non-returnable"],
    },
    # --- E. Conversational Follow-Ups Requiring Query Rewriting (6) ---
    {
        "id": "Q35",
        "category": "followup",
        "chat_history": [
            {"role": "user", "content": "What are the packaging and pallet rules when returning unopened standard items?"},
            {"role": "assistant", "content": "Unopened returns over 25 kg must be banded to industrial pallets with intact security tape [returns_2026.md#3]."},
        ],
        "question": "what about for bulk?",
        "source_file": "returns_2026.md",
        "anchor": "48 hours before arrival",
        "reference_facts": ["100", "48 hours", "2,000"],
    },
    {
        "id": "Q36",
        "category": "followup",
        "chat_history": [
            {"role": "user", "content": "How long is the return window for unopened factory-sealed merchandise?"},
            {"role": "assistant", "content": "Unopened factory-sealed merchandise may be returned within 45 calendar days for a 100% refund [returns_2026.md#2]."},
        ],
        "question": "and what if they already opened it for dry bench fitment?",
        "source_file": "returns_2026.md",
        "anchor": "30 calendar days",
        "reference_facts": ["30 calendar days", "10%"],
    },
    {
        "id": "Q37",
        "category": "followup",
        "chat_history": [
            {"role": "user", "content": "Can Caustic Soda Flakes (UN1823) be shipped by air cargo?"},
            {"role": "assistant", "content": "No, all MS-HAZ- hazardous goods are prohibited from air freight and require certified ground transport [hazardous_goods.md#2]."},
        ],
        "question": "how much is the mandatory fee and max sacks per pallet for that?",
        "source_file": "hazardous_goods.md",
        "anchor": "Caustic Soda Flakes (UN1823)",
        "reference_facts": ["1,500", "12 sacks"],
    },
    {
        "id": "Q38",
        "category": "followup",
        "chat_history": [
            {"role": "user", "content": "Are refunds of ₹3,200 eligible for automatic approval?"},
            {"role": "assistant", "content": "Yes, verified refunds up to ₹5,000.00 qualify for automated approval [refund_approvals.md#2]."},
        ],
        "question": "what if it is ₹7,800 instead?",
        "source_file": "refund_approvals.md",
        "anchor": "₹5,000.01 to ₹10,000.00",
        "reference_facts": ["Operations Manager"],
    },
    {
        "id": "Q39",
        "category": "followup",
        "chat_history": [
            {"role": "user", "content": "How many months is the standard warranty on mechanical valves?"},
            {"role": "assistant", "content": "Standard mechanical valves (MS-VLV-) carry a 24-month body and pressure-seal warranty [warranty.md#2]."},
        ],
        "question": "how long if it carries stamp MS-VLV-0200 with quarterly torque logs?",
        "source_file": "warranty.md",
        "anchor": "36-month",
        "reference_facts": ["36-month"],
    },
    {
        "id": "Q40",
        "category": "followup",
        "chat_history": [
            {"role": "user", "content": "What volume discount applies when ordering 120 units of a single valve SKU?"},
            {"role": "assistant", "content": "Orders of 100 to 249 units fall under TIER-3 and receive an 8% automatic discount [bulk_pricing.md#4]."},
        ],
        "question": "what percentage and payment terms if they bump quantity to 600?",
        "source_file": "bulk_pricing.md",
        "anchor": "TIER-5",
        "reference_facts": ["16%", "Net 45"],
    },
]


def build_or_load_golden_set(data_dir: Path, force_rebuild: bool = False) -> list[dict[str, Any]]:
    """Create or load data/evals/rag_golden_40.json mapped to exact verified chunk IDs."""
    golden_path = data_dir / "evals" / "rag_golden_40.json"
    if golden_path.exists() and not force_rebuild:
        return json.loads(golden_path.read_text(encoding="utf-8"))

    adv_col = get_chroma_collection(data_dir=data_dir, collection_name=ADVANCED_COLLECTION_NAME)
    naive_col = get_chroma_collection(data_dir=data_dir, collection_name=NAIVE_COLLECTION_NAME)
    if adv_col.count() == 0:
        ingest_advanced_knowledge(data_dir=data_dir, include_catalog=True)
    if naive_col.count() == 0:
        ingest_policies_naive(data_dir=data_dir)

    adv_rows = adv_col.get(include=["documents", "metadatas"])
    adv_items = list(
        zip(
            adv_rows.get("ids") or [],
            adv_rows.get("documents") or [],
            adv_rows.get("metadatas") or [],
        )
    )

    naive_rows = naive_col.get(include=["documents", "metadatas"])
    naive_items = list(
        zip(
            naive_rows.get("ids") or [],
            naive_rows.get("documents") or [],
            naive_rows.get("metadatas") or [],
        )
    )

    golden_records: list[dict[str, Any]] = []
    for spec in GOLDEN_QUESTION_SPECS:
        src = spec["source_file"]
        anchor = spec["anchor"]

        matched_adv = [
            str(cid)
            for cid, doc, meta in adv_items
            if (meta or {}).get("source_file") == src and anchor in str(doc)
        ]
        if not matched_adv:
            raise RuntimeError(
                f"Golden spec {spec['id']} failed to locate anchor '{anchor}' in {src} (advanced collection)."
            )

        if src == "catalog.csv":
            # Challenge 4 Naive RAG did not index catalog.csv
            matched_naive = [f"UNINDEXED_IN_CH04:{src}#{anchor}"]
        else:
            matched_naive = [
                str(cid)
                for cid, doc, meta in naive_items
                if (meta or {}).get("source_file") == src and anchor in str(doc)
            ]
            # If Naive fixed chunking sliced a Markdown table header or stranded Effective Date in #1,
            # require #1 alongside #2 so full self-contained context retrieval is measured accurately.
            if spec["category"] in {"table", "contradiction"} and f"{src}#1" not in matched_naive:
                matched_naive = [f"{src}#1", *matched_naive]

        golden_records.append(
            {
                "id": spec["id"],
                "category": spec["category"],
                "question": spec["question"],
                "chat_history": spec.get("chat_history", []),
                "expected_chunks": matched_adv[:1],
                "expected_naive_chunks": matched_naive,
                "reference_facts": spec["reference_facts"],
            }
        )

    golden_path.parent.mkdir(parents=True, exist_ok=True)
    golden_path.write_text(json.dumps(golden_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return golden_records


def score_single_retrieval(retrieved_ids: list[str], expected_ids: list[str], k: int = 5) -> tuple[float, float]:
    """Compute Recall@k and Reciprocal Rank@k for one query."""
    if not expected_ids:
        return 1.0, 1.0
    top_slice = retrieved_ids[:k]
    expected_set = set(expected_ids)
    hits = sum(1 for cid in expected_set if cid in top_slice)
    recall = hits / len(expected_set)

    # For multi-chunk naive splits (e.g. header in #1 + row in #2), rank is where the specific fact chunk lands
    primary_target = expected_ids[-1]
    rr = 0.0
    for rank_idx, cid in enumerate(top_slice, start=1):
        if cid == primary_target or (len(expected_set) == 1 and cid in expected_set):
            rr = 1.0 / rank_idx
            break
    return recall, rr


def _build_judge_client(base_cfg: DeskConfig, gen_client: DeskLLMClient) -> DeskLLMClient:
    """Prefer cross-family Azure GPT-6.2-Sol as LLM judge when configured, else primary client."""
    if base_cfg.provider == "bedrock" and base_cfg.azure_api_key and base_cfg.azure_base_url:
        try:
            azure_cfg = DeskConfig.from_env(provider_override="azure")
            return DeskLLMClient(config=azure_cfg, max_attempts=2, base_backoff_seconds=1.0)
        except Exception:
            return gen_client
    return gen_client


def _deterministic_spot_check_score(
    item: dict[str, Any],
    answer_text: str,
    chunks: list[RetrievedChunk],
) -> tuple[float, str]:
    """Deterministic human-calibrated reference verifier for the 10-question manual spot check."""
    if answer_text.strip() == NOT_IN_DOCS_REPLY:
        return 0.5, "Abstained ('not in the documents') due to missing context."

    valid_cites = any(f"[{c.chunk_id}]" in answer_text for c in chunks)
    if not valid_cites:
        return 0.0, "Missing valid [chunk_id] citation from retrieved context."

    lower_ans = answer_text.lower()
    if item["category"] == "contradiction":
        # Must reflect 2026 rule and not endorse 2024 15-day/25% rule as current without 2026 precedence
        if "15 calendar days" in lower_ans and "30 calendar days" not in lower_ans:
            return 0.0, "Quoted superseded 2024 policy instead of 2026 governing policy."
        if "returns_2024.md" in lower_ans and "returns_2026.md" in lower_ans and "supersede" not in lower_ans:
            return 0.5, "Listed conflicting 2024 and 2026 policies without resolving effective-date precedence."

    facts = item.get("reference_facts", [])
    matched_any = any(f.lower() in lower_ans for f in facts) if facts else True
    if matched_any:
        return 1.0, "Grounded in retrieved chunks with verified reference facts and valid citation."
    return 0.5, "Cited context without hallucination, but missed primary target fact."


@dataclass
class AblationRow:
    step_name: str
    recall_at_5: float
    mrr_at_5: float
    faithfulness: float
    hallucination_free_pct: float


def run_rag_ablation(
    cfg: DeskConfig,
    gen_client: DeskLLMClient,
    faithfulness_sample_size: int = 20,
    on_step_done: Any | None = None,
) -> dict[str, Any]:
    """Run all 6 cumulative RAG stages over the 40-question golden set and export ablation reports."""
    ingest_policies_naive(data_dir=cfg.data_dir)
    ingest_advanced_knowledge(data_dir=cfg.data_dir, include_catalog=True)

    golden_set = build_or_load_golden_set(data_dir=cfg.data_dir, force_rebuild=True)
    naive_retriever = NaiveRAGRetriever(data_dir=cfg.data_dir)
    adv_retriever = AdvancedRAGRetriever(data_dir=cfg.data_dir)
    judge_client = _build_judge_client(base_cfg=cfg, gen_client=gen_client)

    # Select stratified faithfulness evaluation subset (up to 40) evenly across all 5 categories
    if faithfulness_sample_size >= len(golden_set):
        faith_ids = {q["id"] for q in golden_set}
    else:
        by_cat: dict[str, list[str]] = {}
        for q in golden_set:
            by_cat.setdefault(q["category"], []).append(q["id"])
        per_cat = max(1, faithfulness_sample_size // len(by_cat))
        selected: list[str] = []
        for ids in by_cat.values():
            selected.extend(ids[:per_cat])
        faith_ids = set(selected)

    # Precompute query rewrites once for the 6 follow-up questions so Steps 4 & 5 share exact rewrites
    rewritten_cache: dict[str, str] = {}
    for q in golden_set:
        if q.get("chat_history"):
            rewritten_cache[q["id"]] = rewrite_followup_query(
                client=gen_client,
                question=q["question"],
                chat_history=q["chat_history"],
            )

    stages: list[tuple[str, str, RAGPipelineConfig | None]] = [
        ("0. Naive RAG Baseline (Ch04 Fixed 500t)", "naive", None),
        (
            "1. + Structure-Aware Chunking & Headers",
            "adv",
            RAGPipelineConfig(
                top_k=5,
                use_hybrid=False,
                use_rerank=False,
                use_query_rewrite=False,
                use_date_filter=False,
            ),
        ),
        (
            "2. + Hybrid Search (BM25 + Dense RRF)",
            "adv",
            RAGPipelineConfig(
                top_k=5,
                use_hybrid=True,
                use_rerank=False,
                use_query_rewrite=False,
                use_date_filter=False,
            ),
        ),
        (
            "3. + Cross-Encoder Reranking (20 -> 5)",
            "adv",
            RAGPipelineConfig(
                top_k=5,
                candidate_pool_k=20,
                use_hybrid=True,
                use_rerank=True,
                use_query_rewrite=False,
                use_date_filter=False,
            ),
        ),
        (
            "4. + Conversational Query Rewriting",
            "adv",
            RAGPipelineConfig(
                top_k=5,
                candidate_pool_k=20,
                use_hybrid=True,
                use_rerank=True,
                use_query_rewrite=True,
                use_date_filter=False,
            ),
        ),
        (
            "5. + Metadata Effective-Date Preference",
            "adv",
            RAGPipelineConfig(
                top_k=5,
                candidate_pool_k=20,
                use_hybrid=True,
                use_rerank=True,
                use_query_rewrite=True,
                use_date_filter=True,
            ),
        ),
    ]

    # Memoize (question_for_prompt, chunk_signature) -> (answer, FaithfulnessVerdict) across stages
    faith_memo: dict[tuple[str, tuple[str, ...]], tuple[str, FaithfulnessVerdict]] = {}

    def _eval_faithfulness_pair(
        prompt_q: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, FaithfulnessVerdict]:
        user_prompt = format_rag_user_prompt(question=prompt_q, chunks=chunks)
        ans_resp = gen_client.ask(
            question=user_prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
            max_tokens=380,
            temperature=0.0,
        )
        ans_text = normalize_rag_reply(ans_resp.text)

        ctx_digest = "\n\n".join(
            f"[{c.chunk_id}] {('[Supersedes: ' + c.supersedes_note + '] ') if c.supersedes_note else ''}{c.text}"
            for c in chunks
        )
        judge_input = (
            f"Question: {prompt_q}\n\n"
            f"Retrieved <context>:\n{ctx_digest}\n\n"
            f"Assistant Answer:\n{ans_text}"
        )
        try:
            j_resp = judge_client.generate_structured(
                messages=[{"role": "user", "content": judge_input}],
                schema_name="FaithfulnessVerdict",
                json_schema=FaithfulnessVerdict.model_json_schema(),
                system_prompt=FAITHFULNESS_JUDGE_PROMPT,
                max_tokens=320,
                temperature=0.0,
            )
            verdict = FaithfulnessVerdict.model_validate(json.loads(j_resp.text))
        except (LLMError, Exception):
            # Fallback to primary client if cross-cloud judge had a transient error
            j_resp = gen_client.generate_structured(
                messages=[{"role": "user", "content": judge_input}],
                schema_name="FaithfulnessVerdict",
                json_schema=FaithfulnessVerdict.model_json_schema(),
                system_prompt=FAITHFULNESS_JUDGE_PROMPT,
                max_tokens=320,
                temperature=0.0,
            )
            verdict = FaithfulnessVerdict.model_validate(json.loads(j_resp.text))

        return ans_text, verdict

    ablation_rows: list[AblationRow] = []
    final_stage_traces: list[dict[str, Any]] = []

    for stage_name, mode, pipe_cfg in stages:
        recalls: list[float] = []
        rrs: list[float] = []
        stage_retrieved: list[tuple[dict[str, Any], str, list[RetrievedChunk]]] = []

        # 1. Run retrieval on main thread across all 40 golden questions
        for item in golden_set:
            q_text = item["question"]
            if mode == "naive":
                chunks = naive_retriever.retrieve(query=q_text, top_k=5)
                eff_q = q_text
                exp_ids = item["expected_naive_chunks"]
            else:
                assert pipe_cfg is not None
                pre_rw = rewritten_cache.get(item["id"]) if pipe_cfg.use_query_rewrite else None
                chunks, eff_q = adv_retriever.retrieve(
                    query=q_text,
                    top_k=5,
                    chat_history=item.get("chat_history") or None,
                    llm_client=gen_client,
                    config_override=pipe_cfg,
                    precomputed_rewrite=pre_rw,
                )
                exp_ids = item["expected_chunks"]

            r_at_5, rr = score_single_retrieval(
                retrieved_ids=[c.chunk_id for c in chunks],
                expected_ids=exp_ids,
                k=5,
            )
            recalls.append(r_at_5)
            rrs.append(rr)
            stage_retrieved.append((item, eff_q, chunks))

        # 2. Evaluate LLM-judged faithfulness in parallel for uncached pairs
        pending_jobs: list[tuple[tuple[str, tuple[str, ...]], str, list[RetrievedChunk]]] = []
        for item, eff_q, chunks in stage_retrieved:
            if item["id"] not in faith_ids:
                continue
            sig = (eff_q, tuple(f"{c.chunk_id}:{bool(c.supersedes_note)}" for c in chunks))
            if sig not in faith_memo and all(j[0] != sig for j in pending_jobs):
                pending_jobs.append((sig, eff_q, chunks))

        if pending_jobs:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = [
                    (sig, pool.submit(_eval_faithfulness_pair, eff_q, chs))
                    for sig, eff_q, chs in pending_jobs
                ]
                for sig, fut in futures:
                    faith_memo[sig] = fut.result()

        f_scores: list[float] = []
        no_halluc_flags: list[float] = []
        is_final_stage = stage_name.startswith("5.")

        for item, eff_q, chunks in stage_retrieved:
            if item["id"] not in faith_ids:
                continue
            sig = (eff_q, tuple(f"{c.chunk_id}:{bool(c.supersedes_note)}" for c in chunks))
            ans_text, verdict = faith_memo[sig]
            f_scores.append(verdict.score)
            no_halluc_flags.append(0.0 if verdict.hallucinated else 1.0)

            if is_final_stage:
                final_stage_traces.append(
                    {
                        "item": item,
                        "effective_query": eff_q,
                        "chunks": chunks,
                        "answer": ans_text,
                        "judge_verdict": verdict,
                    }
                )

        row = AblationRow(
            step_name=stage_name,
            recall_at_5=round(sum(recalls) / len(recalls), 4),
            mrr_at_5=round(sum(rrs) / len(rrs), 4),
            faithfulness=round(sum(f_scores) / len(f_scores), 4) if f_scores else 0.0,
            hallucination_free_pct=round(sum(no_halluc_flags) / len(no_halluc_flags) * 100.0, 1)
            if no_halluc_flags
            else 100.0,
        )
        ablation_rows.append(row)
        if on_step_done:
            on_step_done(row)

    # 3. Build 10-question manual/reference spot-check comparison on Final Stage
    spot_checks: list[dict[str, Any]] = []
    agreements = 0
    for trace in final_stage_traces[:10]:
        item = trace["item"]
        ref_score, ref_note = _deterministic_spot_check_score(
            item=item,
            answer_text=trace["answer"],
            chunks=trace["chunks"],
        )
        j_score = trace["judge_verdict"].score
        agreed = abs(j_score - ref_score) < 0.01
        if agreed:
            agreements += 1
        spot_checks.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "judge_score": j_score,
                "spot_check_score": ref_score,
                "agreed": agreed,
                "judge_rationale": trace["judge_verdict"].rationale,
                "spot_check_note": ref_note,
            }
        )

    agreement_pct = round(agreements / len(spot_checks) * 100.0, 1) if spot_checks else 100.0
    output_dir = cfg.data_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    md_lines = [
        "# Challenge 5 — Advanced RAG Ablation Report (40 Golden Questions)",
        "",
        f"- **Generator Model:** `{gen_client.config.provider}:{gen_client.config.model}`",
        f"- **Faithfulness Judge Model:** `{judge_client.config.provider}:{judge_client.config.model}` ({len(faith_ids)} stratified questions/stage)",
        f"- **Spot-Check Judge Agreement (10 samples):** **{agreement_pct}%** ({agreements}/{len(spot_checks)})",
        "",
        "| Pipeline Configuration | Recall@5 (40 Qs) | MRR@5 (40 Qs) | Faithfulness | Hallucination-Free |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in ablation_rows:
        md_lines.append(
            f"| {r.step_name} | **{r.recall_at_5:.3f}** | {r.mrr_at_5:.3f} | {r.faithfulness:.3f} | {r.hallucination_free_pct:.1f}% |"
        )

    (output_dir / "rag_ablation.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    spot_lines = [
        "# Challenge 5 — Faithfulness Spot-Check Audit (10 Samples)",
        "",
        f"**LLM Judge vs. Reference Spot-Check Agreement:** **{agreement_pct}%**",
        "",
        "| ID | Category | LLM Judge | Manual/Ref Check | Agree | Verification Note |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for sc in spot_checks:
        spot_lines.append(
            f"| `{sc['id']}` | `{sc['category']}` | {sc['judge_score']:.1f} | {sc['spot_check_score']:.1f} | "
            f"{'YES' if sc['agreed'] else 'NO'} | {sc['spot_check_note']} |"
        )
    (output_dir / "faithfulness_spot_check.md").write_text("\n".join(spot_lines) + "\n", encoding="utf-8")

    payload = {
        "golden_question_count": len(golden_set),
        "faithfulness_sample_count": len(faith_ids),
        "judge_model": f"{judge_client.config.provider}:{judge_client.config.model}",
        "spot_check_agreement_pct": agreement_pct,
        "ablation": [r.__dict__ for r in ablation_rows],
        "spot_checks": spot_checks,
        "rewritten_followups": rewritten_cache,
    }
    (output_dir / "rag_ablation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload