from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from pydantic import BaseModel, ConfigDict, Field  # noqa: E402
from rank_bm25 import BM25Okapi  # noqa: E402

from desk.llm.client import DeskLLMClient, LLMError, LLMResponse  # noqa: E402
from desk.rag.indexer import (  # noqa: E402
    ADVANCED_COLLECTION_NAME,
    NAIVE_COLLECTION_NAME,
    get_chroma_collection,
)

NOT_IN_DOCS_REPLY = "not in the documents"

EXACT_ID_RE = re.compile(
    r"\b(?:MS-[A-Z]{3}-\d{4}|MS-\d{5}|POL-[A-Z]{3}-\d{4}|UN\d{4}|TIER-\d+)\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "please", "so", "that", "the", "their", "them", "they", "this", "to",
    "us", "was", "we", "what", "when", "where", "which", "who", "with", "you", "your",
}

RAG_SYSTEM_PROMPT = """You are Desk, the policy-grounded customer-operations assistant for Meridian Supply Co.

STRICT GROUNDING & CITATION RULES:
1. Answer ONLY using facts explicitly present in the <context> chunks provided with the question. Do NOT use outside knowledge, assumptions, or general B2B conventions.
2. Every single factual claim, number, time window, fee, SKU, or rule in your answer MUST carry an inline citation in the exact format [source_file#chunk_id], for example [returns_2026.md#5] or [catalog.csv#MS-VLV-0200].
3. Cite ONLY chunk IDs that actually appear in the <context> block. Never fabricate filenames or chunk IDs.
4. If a chunk includes a Metadata Filter Note stating that a newer Effective Date policy supersedes an older policy document, answer strictly from the newer governing policy and explicitly state both its effective date and which older policy document/date it supersedes.
5. Do NOT perform unstated live order lookups, database mutations, or speculative multi-step invoice guesses if those facts are absent; if the <context> chunks do NOT contain the information needed to answer the question, reply with the exact phrase:
not in the documents
Output NO other words, punctuation, or explanation when the answer is not in the documents."""

QUERY_REWRITE_SYSTEM_PROMPT = (
    "You rewrite conversational follow-up questions into standalone search queries for "
    "Meridian Supply Co.'s B2B industrial policies and product catalog.\n"
    "Rules:\n"
    "1. Resolve all pronouns ('it', 'those', 'that tier', 'that class') and implicit topic carry-overs "
    "from the prior turns (e.g., if prior turn discussed unopened returns and follow-up asks "
    "'what about for bulk?', rewrite to 'Meridian Supply Co. rules, pallet notice, and fees for bulk commercial item returns').\n"
    "2. Preserve any exact SKUs (MS-XXX-0000), order IDs, UN codes, INR amounts, or quantities.\n"
    "3. Output ONLY the single standalone search query text—no quotes, no preamble, no bullets."
)

_CROSS_ENCODER_CACHE: dict[str, Any] = {}


def extract_exact_identifiers(query: str) -> list[str]:
    """Return deduplicated uppercase SKUs, policy IDs, UN numbers, or tier codes in query."""
    seen: list[str] = []
    for match in EXACT_ID_RE.findall(query):
        code = match.upper()
        if code not in seen:
            seen.append(code)
    return seen


def tokenize_for_bm25(text: str) -> list[str]:
    """Extract full hyphenated identifiers (weighted 2x) plus alphanumeric words."""
    lowered = text.lower()
    compounds = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+", lowered)
    words = re.findall(r"[a-z0-9]+", lowered)
    tokens = [tok for tok in words if tok not in STOPWORDS and len(tok) > 1]
    return compounds + compounds + tokens


def get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Any:
    if model_name not in _CROSS_ENCODER_CACHE:
        from sentence_transformers import CrossEncoder

        _CROSS_ENCODER_CACHE[model_name] = CrossEncoder(model_name, max_length=512)
    return _CROSS_ENCODER_CACHE[model_name]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    similarity: float
    distance: float
    metadata: dict[str, Any]
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    supersedes_note: str = ""


@dataclass(frozen=True)
class RAGPipelineConfig:
    top_k: int = 5
    candidate_pool_k: int = 20
    rrf_k: int = 60
    use_hybrid: bool = True
    use_rerank: bool = True
    reranker_type: str = "cross-encoder"  # "cross-encoder" | "llm"
    use_query_rewrite: bool = True
    use_date_filter: bool = True


class LLMRerankResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ranked_chunk_ids: list[str] = Field(
        description="Chunk IDs ordered from most relevant to least relevant."
    )


def format_rag_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for ch in chunks:
        note_line = (
            f"[Metadata Filter Note: Governing latest policy (Effective Date: "
            f"{ch.metadata.get('effective_date', 'unknown')}); supersedes older policy "
            f"{ch.supersedes_note} which was filtered out by effective_date preference.]\n"
            if ch.supersedes_note
            else ""
        )
        blocks.append(f'<chunk id="{ch.chunk_id}">\n{note_line}{ch.text}\n</chunk>')
    joined_context = "\n\n".join(blocks)
    return (
        f"<context>\n{joined_context}\n</context>\n\n"
        f"Question: {question}\n\n"
        "Answer strictly from <context> with inline [source_file#chunk_id] citations on every claim "
        "(explicitly noting any superseded policy date when a Metadata Filter Note is present), "
        'or reply exactly "not in the documents" if <context> does not contain the answer.'
    )


def normalize_rag_reply(raw_text: str) -> str:
    cleaned = raw_text.strip()
    probe = cleaned.strip("\"'`.").strip().lower()
    if probe == NOT_IN_DOCS_REPLY or (probe.startswith("not in the documents") and len(cleaned) <= 36):
        return NOT_IN_DOCS_REPLY
    return cleaned


def rewrite_followup_query(
    client: DeskLLMClient,
    question: str,
    chat_history: list[dict[str, str]] | None,
) -> str:
    if not chat_history:
        return question.strip()

    recent = chat_history[-6:]
    transcript_lines = []
    for msg in recent:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "").strip()
        if len(content) > 450:
            content = content[:450] + "..."
        transcript_lines.append(f"{role}: {content}")

    user_prompt = (
        "Conversation history:\n"
        + "\n".join(transcript_lines)
        + f"\n\nLatest follow-up message: {question}\n\nStandalone search query:"
    )
    resp = client.ask(
        question=user_prompt,
        system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
        max_tokens=300,
        temperature=0.0,
    )
    rewritten = resp.text.strip().strip("\"'`")
    return rewritten if rewritten else question.strip()


class NaiveRAGRetriever:
    """Challenge 4 baseline dense-only retriever over fixed-size policy chunks."""

    def __init__(
        self,
        data_dir: Path,
        collection_name: str = NAIVE_COLLECTION_NAME,
    ) -> None:
        self.data_dir = data_dir
        self.collection_name = collection_name

    def count(self) -> int:
        collection = get_chroma_collection(
            data_dir=self.data_dir,
            collection_name=self.collection_name,
        )
        return collection.count()

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        collection = get_chroma_collection(
            data_dir=self.data_dir,
            collection_name=self.collection_name,
        )
        total = collection.count()
        if total == 0:
            raise LLMError(
                "Policy vector store is empty. Run 'uv run desk ingest' before querying Desk."
            )

        k = min(max(1, top_k), total)
        results = collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            meta_dict = dict(meta or {})
            dist_f = float(dist)
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    source_file=str(meta_dict.get("source_file", str(cid).split("#")[0])),
                    chunk_index=int(meta_dict.get("chunk_index", 1)),
                    text=str(doc),
                    similarity=round(1.0 - dist_f, 4),
                    distance=round(dist_f, 4),
                    metadata=meta_dict,
                )
            )
        return retrieved


class AdvancedRAGRetriever:
    """Challenge 5 measured retriever: Hybrid BM25+Vector RRF, Reranking, Query Rewriting & Date Filtering."""

    def __init__(
        self,
        data_dir: Path,
        collection_name: str = ADVANCED_COLLECTION_NAME,
        pipeline_config: RAGPipelineConfig | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.collection_name = collection_name
        self.pipeline_config = pipeline_config or RAGPipelineConfig()
        self._bm25: BM25Okapi | None = None
        self._corpus_ids: list[str] = []
        self._corpus_docs: dict[str, str] = {}
        self._corpus_metas: dict[str, dict[str, Any]] = {}

    def count(self) -> int:
        collection = get_chroma_collection(
            data_dir=self.data_dir,
            collection_name=self.collection_name,
        )
        return collection.count()

    def _ensure_bm25_loaded(self) -> None:
        collection = get_chroma_collection(
            data_dir=self.data_dir,
            collection_name=self.collection_name,
        )
        total = collection.count()
        if total == 0:
            raise LLMError(
                "Advanced knowledge store is empty. Run 'uv run desk ingest' first."
            )
        if self._bm25 is not None and len(self._corpus_ids) == total:
            return

        all_rows = collection.get(include=["documents", "metadatas"])
        ids = all_rows.get("ids") or []
        docs = all_rows.get("documents") or []
        metas = all_rows.get("metadatas") or []

        self._corpus_ids = [str(cid) for cid in ids]
        self._corpus_docs = {str(cid): str(doc) for cid, doc in zip(ids, docs)}
        self._corpus_metas = {str(cid): dict(meta or {}) for cid, meta in zip(ids, metas)}

        tokenized_corpus = [tokenize_for_bm25(self._corpus_docs[cid]) for cid in self._corpus_ids]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def _dense_search(self, query: str, limit: int) -> list[RetrievedChunk]:
        collection = get_chroma_collection(
            data_dir=self.data_dir,
            collection_name=self.collection_name,
        )
        total = collection.count()
        if total == 0:
            raise LLMError(
                "Advanced knowledge store is empty. Run 'uv run desk ingest' first."
            )
        n = min(max(1, limit), total)
        res = collection.query(
            query_texts=[query],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        out: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            m = dict(meta or {})
            dist_f = float(dist)
            out.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    source_file=str(m.get("source_file", str(cid).split("#")[0])),
                    chunk_index=int(m.get("chunk_index", 1)),
                    text=str(doc),
                    similarity=round(1.0 - dist_f, 4),
                    distance=round(dist_f, 4),
                    metadata=m,
                )
            )
        return out

    def _hybrid_rrf_search(
        self,
        query: str,
        pool_k: int,
        rrf_k: int,
    ) -> list[RetrievedChunk]:
        self._ensure_bm25_loaded()
        assert self._bm25 is not None

        fetch_depth = max(pool_k * 3, 60)
        dense_hits = self._dense_search(query=query, limit=fetch_depth)
        dense_rank: dict[str, int] = {ch.chunk_id: r for r, ch in enumerate(dense_hits, start=1)}
        dense_by_id: dict[str, RetrievedChunk] = {ch.chunk_id: ch for ch in dense_hits}

        q_tokens = tokenize_for_bm25(query)
        bm25_scores = self._bm25.get_scores(q_tokens) if q_tokens else [0.0] * len(self._corpus_ids)
        scored_bm25 = sorted(
            zip(self._corpus_ids, bm25_scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        bm25_rank: dict[str, int] = {}
        for rank_idx, (cid, score) in enumerate(scored_bm25[:fetch_depth], start=1):
            if score > 0.0:
                bm25_rank[cid] = rank_idx

        # Pin chunks containing exact queried SKUs / policy IDs so generic catalog rows never crowd them out
        exact_ids = extract_exact_identifiers(query)
        exact_rank: dict[str, int] = {}
        if exact_ids:
            exact_matches: list[tuple[str, int]] = []
            for cid in self._corpus_ids:
                upper_doc = self._corpus_docs[cid].upper()
                hit_count = sum(1 for eid in exact_ids if eid in upper_doc)
                if hit_count > 0:
                    exact_matches.append((cid, hit_count))
            exact_matches.sort(key=lambda pair: pair[1], reverse=True)
            for r_idx, (cid, _) in enumerate(exact_matches, start=1):
                exact_rank[cid] = r_idx

        candidate_ids = set(dense_rank.keys()) | set(bm25_rank.keys()) | set(exact_rank.keys())
        fused: list[RetrievedChunk] = []
        for cid in candidate_ids:
            score = 0.0
            if cid in dense_rank:
                score += 1.0 / (rrf_k + dense_rank[cid])
            if cid in bm25_rank:
                score += 1.0 / (rrf_k + bm25_rank[cid])
            if cid in exact_rank:
                score += 1.5 / (rrf_k + exact_rank[cid])

            if cid in dense_by_id:
                base = dense_by_id[cid]
                fused.append(replace(base, rrf_score=round(score, 6)))
            else:
                meta = self._corpus_metas[cid]
                fused.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        source_file=str(meta.get("source_file", cid.split("#")[0])),
                        chunk_index=int(meta.get("chunk_index", 1)),
                        text=self._corpus_docs[cid],
                        similarity=0.0,
                        distance=1.0,
                        metadata=meta,
                        rrf_score=round(score, 6),
                    )
                )

        fused.sort(key=lambda c: (c.rrf_score, c.similarity), reverse=True)
        return fused[:pool_k]

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        cfg: RAGPipelineConfig,
        llm_client: DeskLLMClient | None,
    ) -> list[RetrievedChunk]:
        if len(candidates) <= 1:
            return candidates

        exact_ids = extract_exact_identifiers(query)

        if cfg.reranker_type == "cross-encoder":
            try:
                ce = get_cross_encoder()
                pairs = [(query, c.text) for c in candidates]
                scores = ce.predict(pairs, show_progress_bar=False)
                rescored: list[RetrievedChunk] = []
                for c, sc in zip(candidates, scores):
                    upper_text = c.text.upper()
                    id_bonus = (
                        6.0
                        if (exact_ids and any(eid in upper_text for eid in exact_ids))
                        else 0.0
                    )
                    rescored.append(replace(c, rerank_score=round(float(sc) + id_bonus, 4)))
                rescored.sort(key=lambda c: c.rerank_score, reverse=True)
                return rescored
            except Exception:
                if llm_client is None:
                    return candidates

        if llm_client is not None:
            digest = "\n\n".join(
                f"ID: {c.chunk_id}\n{c.text[:420]}" for c in candidates
            )
            resp = llm_client.generate_structured(
                messages=[
                    {
                        "role": "user",
                        "content": f"Query: {query}\n\nRank these chunk IDs by relevance:\n\n{digest}",
                    }
                ],
                schema_name="LLMRerankResult",
                json_schema=LLMRerankResult.model_json_schema(),
                system_prompt="Rank candidate chunk IDs from highest relevance to lowest relevance for answering the query.",
                max_tokens=400,
            )
            parsed = LLMRerankResult.model_validate(json.loads(resp.text))
            by_id = {c.chunk_id: c for c in candidates}
            ordered: list[RetrievedChunk] = []
            seen: set[str] = set()
            for idx, cid in enumerate(parsed.ranked_chunk_ids):
                if cid in by_id and cid not in seen:
                    ordered.append(replace(by_id[cid], rerank_score=round(100.0 - idx, 2)))
                    seen.add(cid)
            for c in candidates:
                if c.chunk_id not in seen:
                    ordered.append(c)
            return ordered

        return candidates

    @staticmethod
    def _apply_effective_date_preference(
        candidates: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Prefer the latest effective_date document whenever policy revisions collide."""
        max_date_by_topic: dict[str, int] = {}
        superseded_by_topic: dict[str, set[str]] = {}

        for ch in candidates:
            if ch.metadata.get("source_type") != "policy":
                continue
            topic = str(ch.metadata.get("policy_topic", ""))
            dt_int = int(ch.metadata.get("effective_date_int", 0) or 0)
            if not topic or dt_int <= 0:
                continue
            if dt_int > max_date_by_topic.get(topic, 0):
                max_date_by_topic[topic] = dt_int

        for ch in candidates:
            if ch.metadata.get("source_type") != "policy":
                continue
            topic = str(ch.metadata.get("policy_topic", ""))
            dt_int = int(ch.metadata.get("effective_date_int", 0) or 0)
            if topic in max_date_by_topic and 0 < dt_int < max_date_by_topic[topic]:
                sup_label = (
                    f"{ch.source_file} (Doc ID: {ch.metadata.get('doc_id', 'N/A')}, "
                    f"Effective Date: {ch.metadata.get('effective_date', 'N/A')})"
                )
                superseded_by_topic.setdefault(topic, set()).add(sup_label)

        filtered: list[RetrievedChunk] = []
        for ch in candidates:
            if ch.metadata.get("source_type") == "policy":
                topic = str(ch.metadata.get("policy_topic", ""))
                dt_int = int(ch.metadata.get("effective_date_int", 0) or 0)
                max_dt = max_date_by_topic.get(topic, 0)
                if max_dt > 0 and 0 < dt_int < max_dt:
                    continue
                if topic in superseded_by_topic:
                    note = "; ".join(sorted(superseded_by_topic[topic]))
                    ch = replace(ch, supersedes_note=note)
            filtered.append(ch)

        return filtered

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        chat_history: list[dict[str, str]] | None = None,
        llm_client: DeskLLMClient | None = None,
        config_override: RAGPipelineConfig | None = None,
        precomputed_rewrite: str | None = None,
    ) -> tuple[list[RetrievedChunk], str]:
        cfg = config_override or self.pipeline_config
        final_k = top_k if top_k is not None else cfg.top_k

        effective_query = query.strip()
        if cfg.use_query_rewrite and chat_history:
            if precomputed_rewrite:
                effective_query = precomputed_rewrite
            elif llm_client is not None:
                effective_query = rewrite_followup_query(
                    client=llm_client,
                    question=query,
                    chat_history=chat_history,
                )

        pool_size = cfg.candidate_pool_k if (cfg.use_rerank or cfg.use_date_filter) else final_k
        pool_size = max(pool_size, final_k)

        if cfg.use_hybrid:
            candidates = self._hybrid_rrf_search(
                query=effective_query,
                pool_k=pool_size,
                rrf_k=cfg.rrf_k,
            )
        else:
            candidates = self._dense_search(query=effective_query, limit=pool_size)

        if cfg.use_date_filter:
            candidates = self._apply_effective_date_preference(candidates)

        if cfg.use_rerank:
            candidates = self._rerank_candidates(
                query=effective_query,
                candidates=candidates,
                cfg=cfg,
                llm_client=llm_client,
            )

        return candidates[:final_k], effective_query


def answer_with_naive_rag(
    client: DeskLLMClient,
    retriever: NaiveRAGRetriever,
    question: str,
    top_k: int = 4,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    simulate_failure: str | None = None,
) -> tuple[LLMResponse, list[RetrievedChunk]]:
    if simulate_failure:
        resp = client.ask(
            question=question,
            system_prompt=RAG_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
            simulate_failure=simulate_failure,
        )
        return resp, []

    chunks = retriever.retrieve(query=question, top_k=top_k)
    augmented_prompt = format_rag_user_prompt(question=question, chunks=chunks)
    resp = client.ask(
        question=augmented_prompt,
        system_prompt=RAG_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    resp.text = normalize_rag_reply(resp.text)
    return resp, chunks


def answer_with_advanced_rag(
    client: DeskLLMClient,
    retriever: AdvancedRAGRetriever,
    question: str,
    top_k: int = 5,
    chat_history: list[dict[str, str]] | None = None,
    max_tokens: int = 1536,
    temperature: float = 0.0,
    simulate_failure: str | None = None,
) -> tuple[LLMResponse, list[RetrievedChunk], str]:
    if simulate_failure:
        resp = client.ask(
            question=question,
            system_prompt=RAG_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
            simulate_failure=simulate_failure,
        )
        return resp, [], question

    chunks, rewritten_query = retriever.retrieve(
        query=question,
        top_k=top_k,
        chat_history=chat_history,
        llm_client=client,
    )
    augmented_prompt = format_rag_user_prompt(question=rewritten_query, chunks=chunks)
    resp = client.ask(
        question=augmented_prompt,
        system_prompt=RAG_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    resp.text = normalize_rag_reply(resp.text)
    return resp, chunks, rewritten_query