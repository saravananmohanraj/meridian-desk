from __future__ import annotations

import copy
import json
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import boto3
import tiktoken
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from desk.config import DEFAULT_SYSTEM_PROMPT, DeskConfig, estimate_cost_usd

RETRYABLE_BEDROCK_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ModelTimeoutException",
    "ServiceUnavailableException",
    "InternalServerException",
    "RequestTimeout",
}

STRIP_SCHEMA_KEYS = {
    "default",
    "title",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
}


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def compute_cached_cost_usd(
    model: str,
    uncached_in_tokens: int,
    cache_write_tokens: int,
    cache_read_tokens: int,
    output_tokens: int,
    provider: str = "bedrock",
) -> tuple[float, float]:
    """Return (actual_cached_cost_usd, uncached_baseline_cost_usd)."""
    total_in = uncached_in_tokens + cache_write_tokens + cache_read_tokens
    baseline = estimate_cost_usd(model, total_in, output_tokens)
    if cache_write_tokens == 0 and cache_read_tokens == 0:
        return baseline, baseline

    in_rate = estimate_cost_usd(model, 1_000_000, 0) / 1_000_000.0
    out_cost = estimate_cost_usd(model, 0, output_tokens)
    if provider == "bedrock":
        # Anthropic Bedrock: cache write = 1.25x base input, cache read = 0.10x base input (90% savings)
        in_cost = in_rate * (uncached_in_tokens + 1.25 * cache_write_tokens + 0.10 * cache_read_tokens)
    else:
        # Azure OpenAI: cached prompt tokens = 0.50x base input
        in_cost = in_rate * (uncached_in_tokens + 0.50 * cache_read_tokens)
    return round(in_cost + out_cost, 8), baseline


def to_strict_json_schema(raw_schema: dict[str, Any]) -> dict[str, Any]:
    schema = copy.deepcopy(raw_schema)

    def _transform(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return {"$ref": node["$ref"]}
            cleaned = {k: _transform(v) for k, v in node.items() if k not in STRIP_SCHEMA_KEYS}
            if cleaned.get("type") == "object" or "properties" in cleaned:
                props = cleaned.get("properties", {})
                cleaned["type"] = "object"
                cleaned["properties"] = props
                cleaned["required"] = list(props.keys())
                cleaned["additionalProperties"] = False
            return cleaned
        if isinstance(node, list):
            return [_transform(item) for item in node]
        return node

    return _transform(schema)


class LLMError(RuntimeError):
    """Clean operational error surfaced to the CLI when an LLM request fails."""


class SimulatedTransientError(Exception):
    """Used to verify retry and exponential backoff behavior deterministically."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    model: str
    provider: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    uncached_baseline_cost_usd: float = 0.0

    def format_footer(self) -> str:
        cache_tag = (
            f" | cache(r={self.cache_read_tokens},w={self.cache_write_tokens})"
            if (self.cache_read_tokens or self.cache_write_tokens)
            else ""
        )
        return (
            f"--- Usage: in={self.input_tokens} tok{cache_tag} | out={self.output_tokens} tok | "
            f"latency={self.latency_ms:.0f}ms ({self.latency_ms / 1000:.2f}s) | "
            f"est_cost=${self.cost_usd:.6f} | model={self.provider}:{self.model} ---"
        )


class DeskLLMClient:
    def __init__(
        self,
        config: DeskConfig,
        max_attempts: int = 4,
        base_backoff_seconds: float = 1.0,
    ) -> None:
        self.config = config
        self.max_attempts = max_attempts
        self.base_backoff_seconds = base_backoff_seconds

    def ask(
        self,
        question: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        simulate_failure: str | None = None,
    ) -> LLMResponse:
        return self.generate(
            messages=[{"role": "user", "content": question}],
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            simulate_failure=simulate_failure,
        )

    def generate(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        simulate_failure: str | None = None,
        enable_prompt_cache: bool = False,
    ) -> LLMResponse:
        self._validate_credentials()
        last_error_msg = "Unknown LLM error"

        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                if simulate_failure == "429":
                    raise SimulatedTransientError("HTTP 429 Too Many Requests (simulated rate limit)")
                if simulate_failure == "timeout":
                    raise SimulatedTransientError("Request timed out waiting for upstream model (simulated)")

                if self.config.provider == "bedrock":
                    text, uncached_in, out_tok, c_write, c_read = self._call_bedrock(
                        messages=messages,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        enable_prompt_cache=enable_prompt_cache,
                    )
                else:
                    text, uncached_in, out_tok, c_write, c_read = self._call_azure(
                        messages=messages,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )

                latency_ms = (time.perf_counter() - t0) * 1000.0
                total_in = uncached_in + c_write + c_read
                cost_usd, baseline_usd = compute_cached_cost_usd(
                    self.config.model, uncached_in, c_write, c_read, out_tok, self.config.provider
                )
                return LLMResponse(
                    text=text,
                    input_tokens=total_in,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    model=self.config.model,
                    provider=self.config.provider,
                    cache_read_tokens=c_read,
                    cache_write_tokens=c_write,
                    uncached_baseline_cost_usd=baseline_usd,
                )
            except Exception as exc:
                last_error_msg = self._handle_retry_or_raise(exc, attempt)

        raise LLMError(
            f"Desk request failed after {self.max_attempts} attempts "
            f"[{self.config.provider}:{self.config.model}]: {last_error_msg}"
        )

    def generate_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        simulate_failure: str | None = None,
        allow_tool_calls: bool = True,
        enable_prompt_cache: bool = False,
    ) -> LLMResponse:
        self._validate_credentials()
        last_error_msg = "Unknown tool-calling LLM error"
        effective_sys = (
            system_prompt
            if allow_tool_calls
            else (
                f"{system_prompt}\n\n"
                "CRITICAL RUNTIME OVERRIDE: Tool execution is now DISABLED. "
                "Do NOT emit any tool_use calls. Write a clear final prose response using ONLY "
                "the findings already present in the conversation."
            )
        )

        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                if simulate_failure == "429":
                    raise SimulatedTransientError("HTTP 429 Too Many Requests (simulated rate limit)")
                if simulate_failure == "timeout":
                    raise SimulatedTransientError("Request timed out waiting for upstream model (simulated)")

                if self.config.provider == "bedrock":
                    text, tool_calls, uncached_in, out_tok, c_write, c_read = self._call_bedrock_with_tools(
                        messages=messages,
                        tools=tools,
                        system_prompt=effective_sys,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        enable_prompt_cache=enable_prompt_cache and allow_tool_calls,
                    )
                else:
                    text, tool_calls, uncached_in, out_tok, c_write, c_read = self._call_azure_with_tools(
                        messages=messages,
                        tools=tools,
                        system_prompt=effective_sys,
                        max_tokens=max_tokens,
                        allow_tool_calls=allow_tool_calls,
                    )

                if not allow_tool_calls:
                    tool_calls = []

                latency_ms = (time.perf_counter() - t0) * 1000.0
                total_in = uncached_in + c_write + c_read
                cost_usd, baseline_usd = compute_cached_cost_usd(
                    self.config.model, uncached_in, c_write, c_read, out_tok, self.config.provider
                )
                return LLMResponse(
                    text=text,
                    input_tokens=total_in,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    model=self.config.model,
                    provider=self.config.provider,
                    tool_calls=tool_calls,
                    cache_read_tokens=c_read,
                    cache_write_tokens=c_write,
                    uncached_baseline_cost_usd=baseline_usd,
                )
            except Exception as exc:
                last_error_msg = self._handle_retry_or_raise(exc, attempt)

        raise LLMError(
            f"Desk tool request failed after {self.max_attempts} attempts "
            f"[{self.config.provider}:{self.config.model}]: {last_error_msg}"
        )

    def generate_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        json_schema: dict[str, Any],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self._validate_credentials()
        strict_schema = to_strict_json_schema(json_schema)
        last_error_msg = "Unknown structured output error"

        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                if self.config.provider == "bedrock":
                    text, in_tok, out_tok = self._call_bedrock_structured(
                        messages=messages,
                        schema_name=schema_name,
                        strict_schema=strict_schema,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                else:
                    text, in_tok, out_tok = self._call_azure_structured(
                        messages=messages,
                        schema_name=schema_name,
                        strict_schema=strict_schema,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                    )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                cost_usd = estimate_cost_usd(self.config.model, in_tok, out_tok)
                return LLMResponse(
                    text=text,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    model=self.config.model,
                    provider=self.config.provider,
                    uncached_baseline_cost_usd=cost_usd,
                )
            except Exception as exc:
                last_error_msg = self._handle_retry_or_raise(exc, attempt)

        raise LLMError(
            f"Desk structured request failed after {self.max_attempts} attempts "
            f"[{self.config.provider}:{self.config.model}]: {last_error_msg}"
        )

    def stream_generate(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        on_token: Callable[[str], None] | None = None,
        simulate_failure: str | None = None,
    ) -> LLMResponse:
        self._validate_credentials()
        last_error_msg = "Unknown streaming error"

        for attempt in range(1, self.max_attempts + 1):
            t0 = time.perf_counter()
            try:
                if simulate_failure == "429":
                    raise SimulatedTransientError("HTTP 429 Too Many Requests (simulated rate limit)")
                if simulate_failure == "timeout":
                    raise SimulatedTransientError("Request timed out waiting for upstream model (simulated)")

                if self.config.provider == "bedrock":
                    text, in_tok, out_tok = self._stream_bedrock(
                        messages=messages,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        on_token=on_token,
                    )
                else:
                    text, in_tok, out_tok = self._stream_azure(
                        messages=messages,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        on_token=on_token,
                    )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                cost_usd = estimate_cost_usd(self.config.model, in_tok, out_tok)
                return LLMResponse(
                    text=text,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    cost_usd=cost_usd,
                    model=self.config.model,
                    provider=self.config.provider,
                    uncached_baseline_cost_usd=cost_usd,
                )
            except Exception as exc:
                last_error_msg = self._handle_retry_or_raise(exc, attempt)

        raise LLMError(
            f"Desk streaming request failed after {self.max_attempts} attempts "
            f"[{self.config.provider}:{self.config.model}]: {last_error_msg}"
        )

    def _handle_retry_or_raise(self, exc: Exception, attempt: int) -> str:
        is_retryable, reason = self._classify_exception(exc)
        if not is_retryable:
            raise LLMError(f"Non-retryable {self.config.provider} error ({self.config.model}): {reason}") from exc
        if attempt < self.max_attempts:
            delay = self.base_backoff_seconds * (2 ** (attempt - 1)) + random.uniform(0.05, 0.25)
            print(f"\n[Retry {attempt}/{self.max_attempts}] {reason} — retrying in {delay:.2f}s...", file=sys.stderr)
            time.sleep(delay)
        return reason

    def _validate_credentials(self) -> None:
        if self.config.provider == "bedrock":
            if not (self.config.aws_access_key_id and self.config.aws_secret_access_key):
                raise LLMError("Missing AWS credentials in .env.")
        elif self.config.provider == "azure":
            if not (self.config.azure_base_url and self.config.azure_api_key):
                raise LLMError("Missing Azure credentials in .env.")

    def _make_bedrock_client(self) -> Any:
        boto_cfg = BotocoreConfig(
            connect_timeout=self.config.timeout_seconds,
            read_timeout=self.config.timeout_seconds,
            retries={"max_attempts": 1, "mode": "standard"},
        )
        return boto3.client(
            "bedrock-runtime",
            region_name=self.config.aws_region,
            aws_access_key_id=self.config.aws_access_key_id,
            aws_secret_access_key=self.config.aws_secret_access_key,
            config=boto_cfg,
        )

    @staticmethod
    def _to_bedrock_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "tool_results":
                blocks: list[dict[str, Any]] = [
                    {
                        "type": "tool_result",
                        "tool_use_id": r["tool_call_id"],
                        "content": str(r["content"]),
                        "is_error": bool(r.get("is_error", False)),
                    }
                    for r in msg.get("results", [])
                ]
                note = str(msg.get("note") or "").strip()
                if note:
                    blocks.append({"type": "text", "text": note})
                converted.append({"role": "user", "content": blocks})
            elif role == "assistant" and msg.get("tool_calls"):
                blocks = []
                txt = str(msg.get("content") or "").strip()
                if txt:
                    blocks.append({"type": "text", "text": txt})
                for tc in msg["tool_calls"]:
                    raw_args = tc.get("arguments", {})
                    input_obj = raw_args if isinstance(raw_args, dict) else {"_raw": raw_args}
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": input_obj})
                converted.append({"role": "assistant", "content": blocks})
            else:
                converted.append({"role": str(role), "content": str(msg.get("content", ""))})
        return converted

    @staticmethod
    def _to_azure_messages(messages: list[dict[str, Any]], system_prompt: str) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg.get("role")
            if role == "tool_results":
                for r in msg.get("results", []):
                    converted.append({"role": "tool", "tool_call_id": r["tool_call_id"], "content": str(r["content"])})
                note = str(msg.get("note") or "").strip()
                if note:
                    converted.append({"role": "user", "content": note})
            elif role == "assistant" and msg.get("tool_calls"):
                txt = str(msg.get("content") or "").strip()
                oai_calls = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                            if isinstance(tc.get("arguments"), dict)
                            else str(tc.get("arguments", "{}")),
                        },
                    }
                    for tc in msg["tool_calls"]
                ]
                converted.append({"role": "assistant", "content": txt if txt else None, "tool_calls": oai_calls})
            else:
                converted.append({"role": str(role), "content": str(msg.get("content", ""))})
        return converted

    def _call_bedrock(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        enable_prompt_cache: bool = False,
    ) -> tuple[str, int, int, int, int]:
        bedrock = self._make_bedrock_client()
        sys_field: Any = (
            [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
            if enable_prompt_cache
            else system_prompt
        )
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": sys_field,
            "messages": messages,
        }
        try:
            response = bedrock.invoke_model(
                modelId=self.config.model,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(payload),
            )
        except ClientError as exc:
            if enable_prompt_cache and "cache_control" in str(exc):
                payload["system"] = system_prompt
                response = bedrock.invoke_model(
                    modelId=self.config.model,
                    contentType="application/json",
                    accept="application/json",
                    body=json.dumps(payload),
                )
            else:
                raise

        body = json.loads(response["body"].read())
        text_parts = [b.get("text", "") for b in body.get("content", []) if b.get("type") == "text"]
        usage = body.get("usage", {})
        return (
            "".join(text_parts).strip(),
            int(usage.get("input_tokens", 0) or 0),
            int(usage.get("output_tokens", 0) or 0),
            int(usage.get("cache_creation_input_tokens", 0) or 0),
            int(usage.get("cache_read_input_tokens", 0) or 0),
        )

    def _call_bedrock_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        enable_prompt_cache: bool = False,
    ) -> tuple[str, list[dict[str, Any]], int, int, int, int]:
        bedrock = self._make_bedrock_client()
        bedrock_tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tools
        ]
        if enable_prompt_cache and bedrock_tools:
            bedrock_tools[-1] = {**bedrock_tools[-1], "cache_control": {"type": "ephemeral"}}

        sys_field: Any = (
            [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
            if enable_prompt_cache
            else system_prompt
        )
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": sys_field,
            "messages": self._to_bedrock_messages(messages),
        }
        if bedrock_tools:
            payload["tools"] = bedrock_tools

        try:
            response = bedrock.invoke_model(
                modelId=self.config.model,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(payload),
            )
        except ClientError as exc:
            if enable_prompt_cache and "cache_control" in str(exc):
                payload["system"] = system_prompt
                if bedrock_tools and "cache_control" in bedrock_tools[-1]:
                    bedrock_tools[-1].pop("cache_control", None)
                response = bedrock.invoke_model(
                    modelId=self.config.model,
                    contentType="application/json",
                    accept="application/json",
                    body=json.dumps(payload),
                )
            else:
                raise

        body = json.loads(response["body"].read())
        usage = body.get("usage", {})
        uncached_in = int(usage.get("input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        c_write = int(usage.get("cache_creation_input_tokens", 0) or 0)
        c_read = int(usage.get("cache_read_input_tokens", 0) or 0)

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in body.get("content", []):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    {"id": str(block.get("id", "")), "name": str(block.get("name", "")), "arguments": block.get("input", {})}
                )
        return "".join(text_parts).strip(), tool_calls, uncached_in, out_tok, c_write, c_read

    def _call_bedrock_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        strict_schema: dict[str, Any],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        bedrock = self._make_bedrock_client()
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": messages,
            "tools": [
                {
                    "name": schema_name,
                    "description": f"Emit structured payload strictly conforming to {schema_name}.",
                    "input_schema": strict_schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": schema_name},
        }
        response = bedrock.invoke_model(
            modelId=self.config.model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )
        body = json.loads(response["body"].read())
        usage = body.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        for block in body.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") == schema_name:
                tool_input = block.get("input", {})
                return (
                    tool_input if isinstance(tool_input, str) else json.dumps(tool_input, ensure_ascii=False),
                    in_tok,
                    out_tok,
                )
        return "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text").strip(), in_tok, out_tok

    def _stream_bedrock(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        on_token: Callable[[str], None] | None,
    ) -> tuple[str, int, int]:
        bedrock = self._make_bedrock_client()
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": messages,
        }
        response = bedrock.invoke_model_with_response_stream(
            modelId=self.config.model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )
        chunks: list[str] = []
        in_tok = 0
        out_tok = 0
        for event in response.get("body", []):
            chunk_obj = event.get("chunk")
            if not chunk_obj:
                continue
            data = json.loads(chunk_obj["bytes"].decode("utf-8"))
            et = data.get("type")
            if et == "message_start":
                in_tok = int(data.get("message", {}).get("usage", {}).get("input_tokens", in_tok) or in_tok)
            elif et == "content_block_delta":
                piece = data.get("delta", {}).get("text", "")
                if piece:
                    chunks.append(piece)
                    if on_token:
                        on_token(piece)
            elif et == "message_delta":
                out_tok = int(data.get("usage", {}).get("output_tokens", out_tok) or out_tok)
        full_text = "".join(chunks).strip()
        return full_text, in_tok or estimate_token_count(system_prompt), out_tok or estimate_token_count(full_text)

    def _call_azure(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int, int, int]:
        client = OpenAI(base_url=self.config.azure_base_url, api_key=self.config.azure_api_key, timeout=self.config.timeout_seconds, max_retries=0)
        response = client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],  # type: ignore[arg-type]
            max_completion_tokens=max(max_tokens, 256),
        )
        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        prompt_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
        details = getattr(response.usage, "prompt_tokens_details", None)
        c_read = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        return text, max(0, prompt_tok - c_read), out_tok, 0, c_read

    def _call_azure_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        allow_tool_calls: bool = True,
    ) -> tuple[str, list[dict[str, Any]], int, int, int, int]:
        client = OpenAI(base_url=self.config.azure_base_url, api_key=self.config.azure_api_key, timeout=self.config.timeout_seconds, max_retries=0)
        azure_tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tools
        ]
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._to_azure_messages(messages=messages, system_prompt=system_prompt),
            "max_completion_tokens": max(max_tokens, 512),
        }
        if azure_tools:
            kwargs["tools"] = azure_tools
            if not allow_tool_calls:
                kwargs["tool_choice"] = "none"

        response = client.chat.completions.create(**kwargs)
        msg = response.choices[0].message if response.choices else None
        text = (msg.content or "").strip() if msg else ""
        tool_calls: list[dict[str, Any]] = []
        if msg and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                try:
                    parsed_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    parsed_args = {"_malformed_json": tc.function.arguments}
                tool_calls.append({"id": str(tc.id), "name": str(tc.function.name), "arguments": parsed_args})

        prompt_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
        details = getattr(response.usage, "prompt_tokens_details", None)
        c_read = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        return text, tool_calls, max(0, prompt_tok - c_read), out_tok, 0, c_read

    def _call_azure_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        strict_schema: dict[str, Any],
        system_prompt: str,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        client = OpenAI(base_url=self.config.azure_base_url, api_key=self.config.azure_api_key, timeout=self.config.timeout_seconds, max_retries=0)
        full_messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}, *messages]
        try:
            response = client.chat.completions.create(
                model=self.config.model,
                messages=full_messages,  # type: ignore[arg-type]
                max_completion_tokens=max(max_tokens, 512),
                response_format={"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": strict_schema}},
            )
        except BadRequestError:
            response = client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "system", "content": f"{system_prompt}\nReturn JSON matching:\n{json.dumps(strict_schema)}"}, *messages],  # type: ignore[arg-type]
                max_completion_tokens=max(max_tokens, 512),
                response_format={"type": "json_object"},
            )
        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        return text, int(getattr(response.usage, "prompt_tokens", 0) or 0), int(getattr(response.usage, "completion_tokens", 0) or 0)

    def _stream_azure(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        on_token: Callable[[str], None] | None,
    ) -> tuple[str, int, int]:
        client = OpenAI(base_url=self.config.azure_base_url, api_key=self.config.azure_api_key, timeout=self.config.timeout_seconds, max_retries=0)
        stream = client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "system", "content": system_prompt}, *messages],  # type: ignore[arg-type]
            max_completion_tokens=max(max_tokens, 256),
            stream=True,
        )
        chunks: list[str] = []
        for chunk in stream:
            if getattr(chunk, "choices", None):
                piece = getattr(chunk.choices[0].delta, "content", None) or ""
                if piece:
                    chunks.append(piece)
                    if on_token:
                        on_token(piece)
        full_text = "".join(chunks).strip()
        return full_text, estimate_token_count(system_prompt), estimate_token_count(full_text)

    @staticmethod
    def _classify_exception(exc: Exception) -> tuple[bool, str]:
        if isinstance(exc, SimulatedTransientError):
            return True, str(exc)
        if isinstance(exc, (ReadTimeoutError, ConnectTimeoutError, EndpointConnectionError)):
            return True, f"Network/Timeout error: {exc}"
        if isinstance(exc, NoCredentialsError):
            return False, "AWS credentials not found"
        if isinstance(exc, ClientError):
            err = exc.response.get("Error", {})
            code = err.get("Code", "Unknown")
            msg = err.get("Message", str(exc))
            http_status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            return (code in RETRYABLE_BEDROCK_CODES or http_status in {429, 500, 502, 503, 504}), f"Bedrock {code} (HTTP {http_status}): {msg}"
        if isinstance(exc, RateLimitError):
            return True, f"Rate limit (HTTP 429): {exc.message}"
        if isinstance(exc, (APITimeoutError, APIConnectionError)):
            return True, f"Connection/Timeout error: {exc}"
        if isinstance(exc, InternalServerError):
            return True, f"Server error (HTTP {exc.status_code}): {exc.message}"
        if isinstance(exc, AuthenticationError):
            return False, f"Authentication failed: {exc.message}"
        if isinstance(exc, APIStatusError):
            return exc.status_code in {408, 429, 500, 502, 503, 504}, f"API HTTP {exc.status_code}: {exc.message}"
        return False, str(exc)