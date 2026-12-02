from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from desk.config import CHAT_SYSTEM_PROMPT
from desk.llm.client import DeskLLMClient, LLMResponse, estimate_token_count
from desk.rag.retriever import AdvancedRAGRetriever, NaiveRAGRetriever, RetrievedChunk

if TYPE_CHECKING:
    from desk.agent.loop import AgentBudget, AgentStepTrace
    from desk.tools.runner import ToolCallRecord, ToolRegistry


def _sanitize_session_name(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if cleaned.lower().endswith(".json"):
        cleaned = cleaned[:-5]
    safe = re.sub(r"[^a-zA-Z0-9._-]", "_", cleaned).strip("._")
    if not safe:
        raise ValueError("Session name must contain letters or numbers (e.g., shift_01).")
    return safe


@dataclass
class TurnResult:
    response: LLMResponse
    turn_number: int
    dropped_messages: int
    active_history_tokens: int
    cumulative_input_tokens: int
    cumulative_output_tokens: int
    cumulative_cost_usd: float
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    rewritten_query: str = ""
    tool_records: list[ToolCallRecord] = field(default_factory=list)
    blocked_followup_calls: list[dict[str, Any]] = field(default_factory=list)
    agent_steps: list[AgentStepTrace] = field(default_factory=list)
    stopped_by: str = "completed"

    @property
    def turn_total_tokens(self) -> int:
        return self.response.input_tokens + self.response.output_tokens

    @property
    def cumulative_total_tokens(self) -> int:
        return self.cumulative_input_tokens + self.cumulative_output_tokens

    def format_turn_stats(self) -> str:
        window_note = (
            f" | window_dropped={self.dropped_messages} msgs" if self.dropped_messages > 0 else ""
        )
        rag_note = (
            f" | rag_chunks={len(self.retrieved_chunks)}" if self.retrieved_chunks else ""
        )
        step_note = (
            f" | agent_steps={len(self.agent_steps)} ({self.stopped_by})"
            if self.agent_steps
            else (f" | tools_called={len(self.tool_records)}" if self.tool_records else "")
        )
        line_turn = (
            f"--- Turn {self.turn_number}: in={self.response.input_tokens} tok | "
            f"out={self.response.output_tokens} tok | turn_total={self.turn_total_tokens} tok | "
            f"latency={self.response.latency_ms / 1000:.2f}s{step_note}{rag_note}{window_note} ---"
        )
        line_total = (
            f"--- Running Total: in={self.cumulative_input_tokens} tok | "
            f"out={self.cumulative_output_tokens} tok | "
            f"total={self.cumulative_total_tokens} tok | "
            f"est_cost=${self.cumulative_cost_usd:.6f} ---"
        )
        return f"{line_turn}\n{line_total}"


class ChatSession:
    def __init__(
        self,
        client: DeskLLMClient,
        sessions_dir: Path,
        system_prompt: str = CHAT_SYSTEM_PROMPT,
        max_history_tokens: int = 4000,
        retriever: AdvancedRAGRetriever | NaiveRAGRetriever | None = None,
        rag_top_k: int = 5,
        tool_registry: ToolRegistry | None = None,
        agent_budget: AgentBudget | None = None,
    ) -> None:
        self.client = client
        self.sessions_dir = sessions_dir
        self.system_prompt = system_prompt
        self.max_history_tokens = max_history_tokens
        self.retriever = retriever
        self.rag_top_k = rag_top_k
        self.tool_registry = tool_registry
        self.agent_budget = agent_budget
        self.messages: list[dict[str, str]] = []
        self.turn_count = 0
        self.cumulative_input_tokens = 0
        self.cumulative_output_tokens = 0
        self.cumulative_cost_usd = 0.0
        self.total_dropped_messages = 0

    def count_history_tokens(self) -> int:
        total = estimate_token_count(self.system_prompt)
        for msg in self.messages:
            total += 4 + estimate_token_count(msg.get("content", ""))
        return total

    def trim_history(self) -> int:
        dropped = 0
        while len(self.messages) > 1 and self.count_history_tokens() > self.max_history_tokens:
            if (
                len(self.messages) >= 2
                and self.messages[0].get("role") == "user"
                and self.messages[1].get("role") == "assistant"
            ):
                del self.messages[:2]
                dropped += 2
            else:
                self.messages.pop(0)
                dropped += 1

        while len(self.messages) > 1 and self.messages[0].get("role") != "user":
            self.messages.pop(0)
            dropped += 1

        self.total_dropped_messages += dropped
        return dropped

    def send_turn(
        self,
        user_input: str,
        on_token: Callable[[str], None] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> TurnResult:
        prior_history = [dict(m) for m in self.messages]
        self.messages.append({"role": "user", "content": user_input})
        dropped = self.trim_history()
        trimmed_prior = [dict(m) for m in self.messages[:-1]]

        retrieved_chunks: list[RetrievedChunk] = []
        rewritten_query = user_input
        tool_records: list[ToolCallRecord] = []
        agent_steps: list[AgentStepTrace] = []
        stopped_by = "completed"

        try:
            if self.tool_registry is not None:
                from desk.agent.loop import run_agent_loop

                run_res = run_agent_loop(
                    client=self.client,
                    registry=self.tool_registry,
                    question=user_input,
                    prior_history=trimmed_prior,
                    budget=self.agent_budget,
                    temperature=0.0,
                )
                response = run_res.response
                agent_steps = run_res.steps
                stopped_by = run_res.stopped_by
                tool_records = [r for s in run_res.steps for r in s.tool_records]
                if on_token and response.text:
                    on_token(response.text)
            else:
                outbound_messages = [dict(m) for m in self.messages]
                active_system_prompt = self.system_prompt

                if self.retriever is not None:
                    from desk.rag.retriever import RAG_SYSTEM_PROMPT, format_rag_user_prompt

                    if isinstance(self.retriever, AdvancedRAGRetriever):
                        retrieved_chunks, rewritten_query = self.retriever.retrieve(
                            query=user_input,
                            top_k=self.rag_top_k,
                            chat_history=prior_history if prior_history else None,
                            llm_client=self.client,
                        )
                    else:
                        retrieved_chunks = self.retriever.retrieve(query=user_input, top_k=self.rag_top_k)

                    outbound_messages[-1] = {
                        "role": "user",
                        "content": format_rag_user_prompt(
                            question=rewritten_query,
                            chunks=retrieved_chunks,
                        ),
                    }
                    active_system_prompt = RAG_SYSTEM_PROMPT

                response = self.client.stream_generate(
                    messages=outbound_messages,
                    system_prompt=active_system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    on_token=on_token,
                )
                if self.retriever is not None:
                    from desk.rag.retriever import normalize_rag_reply

                    response.text = normalize_rag_reply(response.text)
        except Exception:
            if self.messages and self.messages[-1].get("role") == "user":
                self.messages.pop()
            raise

        self.messages.append({"role": "assistant", "content": response.text})
        self.turn_count += 1
        self.cumulative_input_tokens += response.input_tokens
        self.cumulative_output_tokens += response.output_tokens
        self.cumulative_cost_usd += response.cost_usd

        return TurnResult(
            response=response,
            turn_number=self.turn_count,
            dropped_messages=dropped,
            active_history_tokens=self.count_history_tokens(),
            cumulative_input_tokens=self.cumulative_input_tokens,
            cumulative_output_tokens=self.cumulative_output_tokens,
            cumulative_cost_usd=self.cumulative_cost_usd,
            retrieved_chunks=retrieved_chunks,
            rewritten_query=rewritten_query,
            tool_records=tool_records,
            agent_steps=agent_steps,
            stopped_by=stopped_by,
        )

    def reset(self) -> None:
        self.messages.clear()
        self.turn_count = 0
        self.cumulative_input_tokens = 0
        self.cumulative_output_tokens = 0
        self.cumulative_cost_usd = 0.0
        self.total_dropped_messages = 0

    def save(self, name: str) -> Path:
        safe_name = _sanitize_session_name(name)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self.sessions_dir / f"{safe_name}.json"

        payload: dict[str, Any] = {
            "session_name": safe_name,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "provider": self.client.config.provider,
            "model": self.client.config.model,
            "max_history_tokens": self.max_history_tokens,
            "system_prompt": self.system_prompt,
            "stats": {
                "turn_count": self.turn_count,
                "cumulative_input_tokens": self.cumulative_input_tokens,
                "cumulative_output_tokens": self.cumulative_output_tokens,
                "cumulative_cost_usd": round(self.cumulative_cost_usd, 8),
                "total_dropped_messages": self.total_dropped_messages,
            },
            "messages": self.messages,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def load(self, name: str) -> Path:
        safe_name = _sanitize_session_name(name)
        path = self.sessions_dir / f"{safe_name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Saved session not found: {path}")

        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded_messages = payload.get("messages", [])
        if not isinstance(loaded_messages, list):
            raise ValueError(f"Corrupted session file (messages is not a list): {path}")

        self.messages = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in loaded_messages
            if isinstance(m, dict) and "role" in m and "content" in m
        ]
        if payload.get("system_prompt"):
            self.system_prompt = str(payload["system_prompt"])

        stats = payload.get("stats", {})
        self.turn_count = int(stats.get("turn_count", len(self.messages) // 2))
        self.cumulative_input_tokens = int(stats.get("cumulative_input_tokens", 0))
        self.cumulative_output_tokens = int(stats.get("cumulative_output_tokens", 0))
        self.cumulative_cost_usd = float(stats.get("cumulative_cost_usd", 0.0))
        self.total_dropped_messages = int(stats.get("total_dropped_messages", 0))
        return path