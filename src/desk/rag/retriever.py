from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from desk.llm.client import DeskLLMClient, LLMError, LLMResponse
from desk.rag.indexer import NAIVE_COLLECTION_NAME, get_chroma_collection

NOT_IN_DOCS_REPLY = "not in the documents"

RAG_SYSTEM_PROMPT = """You are Desk, the policy-grounded customer-operations assistant for Meridian Supply Co.

STRICT GROUNDING & CITATION RULES:
1. Answer ONLY using facts explicitly present in the <context> chunks provided with the question. Do NOT use outside knowledge, assumptions, or general B2B conventions.
2. Every single factual claim, number, time window, fee, or rule in your answer MUST carry an inline citation in the exact format [filename.md#chunk_number], for example [returns_2026.md#2] or [warranty.md#1].
3. Cite ONLY chunk IDs that actually appear in the <context> block. Never fabricate filenames or chunk numbers.
4. If multiple <context> chunks contain conflicting rules or numbers and the retrieved chunks lack information to resolve which one governs, state what each cited chunk says without guessing.
5. If the <context> chunks do NOT contain the answer to the question, reply with the exact phrase:
not in the documents
Output NO other words, punctuation, or explanation when the answer is not in the documents."""

@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    source_file: str
    chunk_index: int
    text: str
    similarity: float
    distance: float
    metadata: dict[str, Any]

def format_rag_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for ch in chunks:
        blocks.append(f'<chunk id="{ch.chunk_id}">\n{ch.text}\n</chunk>')
    joined_context = "\n\n".join(blocks)
    return (
        f"<context>\n{joined_context}\n</context>\n\n"
        f"Question: {question}\n\n"
        "Answer strictly from <context> with inline [filename.md#chunk] citations on every claim, "
        'or reply exactly "not in the documents" if <context> does not contain the answer.'
    )

def normalize_rag_reply(raw_text: str) -> str:
    cleaned = raw_text.strip()
    probe = cleaned.strip("\"'`.").strip().lower()
    if probe == NOT_IN_DOCS_REPLY or probe.startswith("not in the documents"):
        # Collapse bare "Not in the documents." variations to exact canonical phrase
        if len(cleaned) <= 32:
            return NOT_IN_DOCS_REPLY
    return cleaned

class NaiveRAGRetriever:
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
            sim_f = round(1.0 - dist_f, 4)
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    source_file=str(meta_dict.get("source_file", cid.split("#")[0])),
                    chunk_index=int(meta_dict.get("chunk_index", 1)),
                    text=str(doc),
                    similarity=sim_f,
                    distance=round(dist_f, 4),
                    metadata=meta_dict,
                )
            )
        return retrieved

def answer_with_naive_rag(
    client: DeskLLMClient,
    retriever: NaiveRAGRetriever,
    question: str,
    top_k: int = 4,
    max_tokens: int = 1024,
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