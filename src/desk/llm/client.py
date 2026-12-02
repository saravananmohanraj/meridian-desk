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


def to_strict_json_schema(raw_schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Pydantic JSON Schema so Bedrock and Azure strict json_schema both accept it."""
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

    def format_footer(self) -> str:
        return (
            f"--- Usage: in={self.input_tokens} tok | out={self.output_tokens} tok | "
            f"latency={self.latency_ms:.0f}ms ({self.latency_ms / 1000:.2f}s) | "
            f"est_cost=${self.cost_usd:.6f} | model={self.provider}:{self.model} ---"
        )


class DeskLLMClient:
    def __init__(
        self,
        config: DeskConfig,
        max_attempts: int = 3,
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
        messages = [{"role": "user", "content": question}]
        return self.generate(
            messages=messages,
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
                    text, in_tok, out_tok = self._call_bedrock(
                        messages=messages,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                else:
                    text, in_tok, out_tok = self._call_azure(
                        messages=messages,
                        system_prompt=system_prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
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
    ) -> LLMResponse:
        """Invoke raw provider function-calling API and return text plus any requested tool_calls."""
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
                    text, tool_calls, in_tok, out_tok = self._call_bedrock_with_tools(
                        messages=messages,
                        tools=tools,
                        system_prompt=effective_sys,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                else:
                    text, tool_calls, in_tok, out_tok = self._call_azure_with_tools(
                        messages=messages,
                        tools=tools,
                        system_prompt=effective_sys,
                        max_tokens=max_tokens,
                        allow_tool_calls=allow_tool_calls,
                    )

                if not allow_tool_calls:
                    tool_calls = []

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
                    tool_calls=tool_calls,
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
        """Invoke provider-native structured output / schema enforcement mode."""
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
                )

            except Exception as exc:
                last_error_msg = self._handle_retry_or_raise(exc, attempt)

        raise LLMError(
            f"Desk streaming request failed after {self.max_attempts} attempts "
            f"[{self.config.provider}:{self.config.model}]: {last_error_msg}"
        )

    @staticmethod
    def _strip_json_fences(raw: str) -> str:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return text

    def _handle_retry_or_raise(self, exc: Exception, attempt: int) -> str:
        is_retryable, reason = self._classify_exception(exc)
        if not is_retryable:
            raise LLMError(
                f"Non-retryable {self.config.provider} error ({self.config.model}): {reason}"
            ) from exc

        if attempt < self.max_attempts:
            delay = self.base_backoff_seconds * (2 ** (attempt - 1)) + random.uniform(0.05, 0.25)
            print(
                f"\n[Retry {attempt}/{self.max_attempts}] {reason} — retrying in {delay:.2f}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
        else:
            print(
                f"\n[Attempt {attempt}/{self.max_attempts}] {reason} — max retries exhausted.",
                file=sys.stderr,
            )
        return reason

    def _validate_credentials(self) -> None:
        if self.config.provider == "bedrock":
            if not (self.config.aws_access_key_id and self.config.aws_secret_access_key):
                raise LLMError(
                    "Missing AWS credentials. Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in .env."
                )
        elif self.config.provider == "azure":
            if not (self.config.azure_base_url and self.config.azure_api_key):
                raise LLMError(
                    "Missing Azure credentials. Set AZURE_OPENAI_BASE_URL and AZURE_OPENAI_API_KEY in .env."
                )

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
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": input_obj,
                        }
                    )
                converted.append({"role": "assistant", "content": blocks})
            else:
                converted.append({"role": str(role), "content": str(msg.get("content", ""))})
        return converted

    @staticmethod
    def _to_azure_messages(
        messages: list[dict[str, Any]],
        system_prompt: str,
    ) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            role = msg.get("role")
            if role == "tool_results":
                for r in msg.get("results", []):
                    converted.append(
                        {
                            "role": "tool",
                            "tool_call_id": r["tool_call_id"],
                            "content": str(r["content"]),
                        }
                    )
                note = str(msg.get("note") or "").strip()
                if note:
                    converted.append({"role": "user", "content": note})
            elif role == "assistant" and msg.get("tool_calls"):
                txt = str(msg.get("content") or "").strip()
                oai_calls = []
                for tc in msg["tool_calls"]:
                    args = tc.get("arguments", {})
                    arg_str = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
                    oai_calls.append(
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": arg_str},
                        }
                    )
                converted.append(
                    {
                        "role": "assistant",
                        "content": txt if txt else None,
                        "tool_calls": oai_calls,
                    }
                )
            else:
                converted.append({"role": str(role), "content": str(msg.get("content", ""))})
        return converted

    def _call_bedrock(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        bedrock = self._make_bedrock_client()
        # Omit temperature: claude-sonnet-5-5 on Bedrock rejects deprecated temperature param
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": messages,
        }
        response = bedrock.invoke_model(
            modelId=self.config.model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(payload),
        )
        body = json.loads(response["body"].read())
        text_parts = [
            block.get("text", "")
            for block in body.get("content", [])
            if block.get("type") == "text"
        ]
        usage = body.get("usage", {})
        return (
            "".join(text_parts).strip(),
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )

    def _call_bedrock_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, list[dict[str, Any]], int, int]:
        bedrock = self._make_bedrock_client()
        bedrock_tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in tools
        ]
        # Omit temperature: claude-sonnet-5-5 on Bedrock rejects deprecated temperature param
        payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": self._to_bedrock_messages(messages),
        }
        if bedrock_tools:
            payload["tools"] = bedrock_tools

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

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in body.get("content", []):
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id", "")),
                        "name": str(block.get("name", "")),
                        "arguments": block.get("input", {}),
                    }
                )

        return "".join(text_parts).strip(), tool_calls, in_tok, out_tok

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

        # 1) Try native JSON Schema structured output (output_config)
        native_payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": system_prompt,
            "messages": messages,
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": strict_schema,
                }
            },
        }
        try:
            response = bedrock.invoke_model(
                modelId=self.config.model,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(native_payload),
            )
            body = json.loads(response["body"].read())
            usage = body.get("usage", {})
            in_tok = int(usage.get("input_tokens", 0))
            out_tok = int(usage.get("output_tokens", 0))
            text_parts = [
                block.get("text", "")
                for block in body.get("content", [])
                if block.get("type") == "text"
            ]
            return self._strip_json_fences("".join(text_parts)), in_tok, out_tok
        except ClientError as exc:
            err_code = exc.response.get("Error", {}).get("Code", "")
            if err_code != "ValidationException":
                raise

        # 2) Fallback: schema-typed tool with tool_choice="auto" (claude-sonnet-5-5 disallows "tool"/"any")
        tool_system = (
            f"{system_prompt}\n\n"
            f"IMPORTANT: Return your final answer exclusively by calling the `{schema_name}` tool "
            "with arguments strictly matching its JSON schema. Do not reply with plain prose."
        )
        tool_payload: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "system": tool_system,
            "messages": messages,
            "tools": [
                {
                    "name": schema_name,
                    "description": f"Emit structured payload strictly conforming to {schema_name}.",
                    "input_schema": strict_schema,
                }
            ],
            "tool_choice": {"type": "auto"},
        }
        response = bedrock.invoke_model(
            modelId=self.config.model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(tool_payload),
        )
        body = json.loads(response["body"].read())
        usage = body.get("usage", {})
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))

        for block in body.get("content", []):
            if block.get("type") == "tool_use" and block.get("name") == schema_name:
                tool_input = block.get("input", {})
                serialized = (
                    tool_input
                    if isinstance(tool_input, str)
                    else json.dumps(tool_input, ensure_ascii=False)
                )
                return serialized, in_tok, out_tok

        text_parts = [b.get("text", "") for b in body.get("content", []) if b.get("type") == "text"]
        return self._strip_json_fences("".join(text_parts)), in_tok, out_tok

    def _stream_bedrock(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
        on_token: Callable[[str], None] | None,
    ) -> tuple[str, int, int]:
        bedrock = self._make_bedrock_client()
        # Omit temperature: claude-sonnet-5-5 on Bedrock rejects deprecated temperature param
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
            event_type = data.get("type")

            if event_type == "message_start":
                usage = data.get("message", {}).get("usage", {})
                in_tok = int(usage.get("input_tokens", in_tok) or in_tok)
            elif event_type == "content_block_delta":
                delta = data.get("delta", {})
                if delta.get("type") == "text_delta":
                    piece = delta.get("text", "")
                    if piece:
                        chunks.append(piece)
                        if on_token:
                            on_token(piece)
            elif event_type == "message_delta":
                usage = data.get("usage", {})
                out_tok = int(usage.get("output_tokens", out_tok) or out_tok)

            metrics = data.get("amazon-bedrock-invocationMetrics")
            if metrics:
                in_tok = in_tok or int(metrics.get("inputTokenCount", 0) or 0)
                out_tok = out_tok or int(metrics.get("outputTokenCount", 0) or 0)

        full_text = "".join(chunks).strip()
        if in_tok == 0:
            in_tok = estimate_token_count(system_prompt) + sum(
                estimate_token_count(str(m.get("content", ""))) for m in messages
            )
        if out_tok == 0:
            out_tok = estimate_token_count(full_text)
        return full_text, in_tok, out_tok

    def _call_azure(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int, int]:
        client = OpenAI(
            base_url=self.config.azure_base_url,
            api_key=self.config.azure_api_key,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )
        full_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *messages,
        ]
        completion_budget = max(max_tokens, 256)
        response = client.chat.completions.create(
            model=self.config.model,
            messages=full_messages,  # type: ignore[arg-type]
            max_completion_tokens=completion_budget,
        )
        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        in_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
        return text, in_tok, out_tok

    def _call_azure_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        allow_tool_calls: bool = True,
    ) -> tuple[str, list[dict[str, Any]], int, int]:
        client = OpenAI(
            base_url=self.config.azure_base_url,
            api_key=self.config.azure_api_key,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )
        azure_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in tools
        ]
        full_messages = self._to_azure_messages(messages=messages, system_prompt=system_prompt)
        completion_budget = max(max_tokens, 512)
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": full_messages,
            "max_completion_tokens": completion_budget,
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
                raw_arg_str = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_arg_str)
                except json.JSONDecodeError:
                    parsed_args = {"_malformed_json": raw_arg_str}
                tool_calls.append(
                    {
                        "id": str(tc.id),
                        "name": str(tc.function.name),
                        "arguments": parsed_args,
                    }
                )

        in_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
        return text, tool_calls, in_tok, out_tok

    def _call_azure_structured(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        strict_schema: dict[str, Any],
        system_prompt: str,
        max_tokens: int,
    ) -> tuple[str, int, int]:
        client = OpenAI(
            base_url=self.config.azure_base_url,
            api_key=self.config.azure_api_key,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )
        full_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *messages,
        ]
        completion_budget = max(max_tokens, 512)
        try:
            response = client.chat.completions.create(
                model=self.config.model,
                messages=full_messages,  # type: ignore[arg-type]
                max_completion_tokens=completion_budget,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": strict_schema,
                    },
                },
            )
        except BadRequestError:
            schema_prompt = (
                f"{system_prompt}\n\nReturn ONLY raw JSON conforming strictly to this schema:\n"
                f"{json.dumps(strict_schema)}"
            )
            response = client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "system", "content": schema_prompt}, *messages],  # type: ignore[arg-type]
                max_completion_tokens=completion_budget,
                response_format={"type": "json_object"},
            )

        text = (response.choices[0].message.content or "").strip() if response.choices else ""
        in_tok = int(getattr(response.usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(response.usage, "completion_tokens", 0) or 0)
        return self._strip_json_fences(text), in_tok, out_tok

    def _stream_azure(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str,
        max_tokens: int,
        on_token: Callable[[str], None] | None,
    ) -> tuple[str, int, int]:
        client = OpenAI(
            base_url=self.config.azure_base_url,
            api_key=self.config.azure_api_key,
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )
        full_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *messages,
        ]
        completion_budget = max(max_tokens, 256)
        try:
            stream = client.chat.completions.create(
                model=self.config.model,
                messages=full_messages,  # type: ignore[arg-type]
                max_completion_tokens=completion_budget,
                stream=True,
                stream_options={"include_usage": True},
            )
        except BadRequestError:
            stream = client.chat.completions.create(
                model=self.config.model,
                messages=full_messages,  # type: ignore[arg-type]
                max_completion_tokens=completion_budget,
                stream=True,
            )

        chunks: list[str] = []
        in_tok = 0
        out_tok = 0

        for chunk in stream:
            if getattr(chunk, "choices", None):
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None) or ""
                if piece:
                    chunks.append(piece)
                    if on_token:
                        on_token(piece)
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                in_tok = int(getattr(usage, "prompt_tokens", 0) or in_tok)
                out_tok = int(getattr(usage, "completion_tokens", 0) or out_tok)

        full_text = "".join(chunks).strip()
        if in_tok == 0:
            in_tok = estimate_token_count(system_prompt) + sum(
                estimate_token_count(str(m.get("content", ""))) for m in messages
            )
        if out_tok == 0:
            out_tok = estimate_token_count(full_text)
        return full_text, in_tok, out_tok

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
            if code in RETRYABLE_BEDROCK_CODES or http_status in {429, 500, 502, 503, 504}:
                return True, f"Bedrock {code} (HTTP {http_status}): {msg}"
            return False, f"Bedrock {code} (HTTP {http_status}): {msg}"

        if isinstance(exc, RateLimitError):
            return True, f"Rate limit (HTTP 429): {exc.message}"
        if isinstance(exc, (APITimeoutError, APIConnectionError)):
            return True, f"Connection/Timeout error: {exc}"
        if isinstance(exc, InternalServerError):
            return True, f"Server error (HTTP {exc.status_code}): {exc.message}"
        if isinstance(exc, AuthenticationError):
            return False, f"Authentication failed (HTTP 401/403): {exc.message}"
        if isinstance(exc, APIStatusError):
            retryable = exc.status_code in {408, 429, 500, 502, 503, 504}
            return retryable, f"API HTTP {exc.status_code}: {exc.message}"

        return False, str(exc)