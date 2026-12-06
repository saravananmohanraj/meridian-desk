from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import functools
import inspect
import json
import os
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence, TypeVar

from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import SpanKind, Status, StatusCode

from desk.security.pii import PIIRedactor, redact_pii_and_secrets, scrub_jsonl_spans_file

T = TypeVar("T")


@dataclass(frozen=True)
class RecordedSpan:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    operation_name: str
    agent_name: str
    run_id: str
    status_code: str
    error_type: str | None
    status_description: str
    start_ns: int
    end_ns: int
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OffendingSpanRef:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    span_name: str
    agent_name: str
    operation_name: str
    error_type: str
    detail: str
    duration_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_recorded_span(span: ReadableSpan) -> RecordedSpan:
    ctx = span.get_span_context()
    trace_id = f"{ctx.trace_id:032x}"
    span_id = f"{ctx.span_id:016x}"
    parent_id = f"{span.parent.span_id:016x}" if span.parent else None
    raw_attrs = dict(span.attributes or {})
    # Ch 14 Defense: Scrub PII & secrets from every span attribute and status description
    scrubbed_attrs = PIIRedactor.redact_value(raw_attrs)
    scrubbed_desc = redact_pii_and_secrets(span.status.description or "")
    start_ns = span.start_time or 0
    end_ns = span.end_time or start_ns
    duration_ms = round(max(0, end_ns - start_ns) / 1_000_000.0, 2)
    return RecordedSpan(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_id,
        name=redact_pii_and_secrets(span.name),
        operation_name=str(scrubbed_attrs.get("gen_ai.operation.name", "")),
        agent_name=str(scrubbed_attrs.get("gen_ai.agent.name", "desk-agent")),
        run_id=str(scrubbed_attrs.get("gen_ai.conversation.id", "")),
        status_code=span.status.status_code.name,
        error_type=str(scrubbed_attrs.get("error.type")) if scrubbed_attrs.get("error.type") else None,
        status_description=scrubbed_desc,
        start_ns=start_ns,
        end_ns=end_ns,
        duration_ms=duration_ms,
        attributes=scrubbed_attrs,
    )


class InMemorySpanRecorder(SpanExporter):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_run: dict[str, list[RecordedSpan]] = defaultdict(list)
        self._by_trace: dict[str, list[RecordedSpan]] = defaultdict(list)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            for s in spans:
                rec = _to_recorded_span(s)
                self._by_trace[rec.trace_id].append(rec)
                if rec.run_id:
                    self._by_run[rec.run_id].append(rec)
        return SpanExportResult.SUCCESS

    def get_run_spans(self, run_id: str) -> list[RecordedSpan]:
        with self._lock:
            direct = list(self._by_run.get(run_id, []))
            if not direct:
                return []
            trace_ids = {s.trace_id for s in direct}
            merged: dict[str, RecordedSpan] = {}
            for tid in trace_ids:
                for ts in self._by_trace.get(tid, []):
                    merged[ts.span_id] = ts
            return sorted(merged.values(), key=lambda x: x.start_ns)

    def get_all_spans(self) -> list[RecordedSpan]:
        with self._lock:
            merged: dict[str, RecordedSpan] = {}
            for spans in self._by_trace.values():
                for s in spans:
                    merged[s.span_id] = s
            return list(merged.values())

    def get_trace_spans(self, trace_id: str) -> list[RecordedSpan]:
        with self._lock:
            return sorted(self._by_trace.get(trace_id, []), key=lambda x: x.start_ns)

    def shutdown(self) -> None:
        pass


class JSONLSpanExporter(SpanExporter):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        scrub_jsonl_spans_file(self.path)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        payloads = [json.dumps(asdict(_to_recorded_span(s)), default=str) for s in spans]
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                for line in payloads:
                    fh.write(line + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def _resolve_otlp_collector() -> tuple[str | None, dict[str, str]]:
    headers: dict[str, str] = {}
    if raw_headers := os.environ.get("OTEL_EXPORTER_OTLP_HEADERS"):
        for pair in raw_headers.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                headers[k.strip()] = v.strip()

    endpoint = (
        os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        or os.environ.get("PHOENIX_COLLECTOR_ENDPOINT")
    )
    if endpoint:
        url = endpoint.rstrip("/")
        if not url.endswith("/v1/traces"):
            url = f"{url}/v1/traces"
        if api_key := os.environ.get("PHOENIX_API_KEY"):
            headers.setdefault("Authorization", f"Bearer {api_key}")
        return url, headers

    if langsmith_key := os.environ.get("LANGSMITH_API_KEY"):
        ls_base = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/")
        headers["x-api-key"] = langsmith_key
        return f"{ls_base}/otel/v1/traces", headers

    if braintrust_key := os.environ.get("BRAINTRUST_API_KEY"):
        bt_base = os.environ.get("BRAINTRUST_API_URL", "https://api.braintrust.dev").rstrip("/")
        headers["Authorization"] = f"Bearer {braintrust_key}"
        headers.setdefault("x-bt-parent", f"project_name:{os.environ.get('BRAINTRUST_PROJECT', 'meridian-desk')}")
        return f"{bt_base}/otel/v1/traces", headers

    return None, headers


class DeskTelemetry:
    _instance: DeskTelemetry | None = None
    _lock = threading.Lock()

    def __init__(self, root_dir: Path | None = None) -> None:
        base = root_dir or Path(os.environ.get("MERIDIAN_ROOT", Path.cwd()))
        self.spans_path = base / "data" / "output" / "otel_spans.jsonl"

        resource = Resource.create(
            {
                "service.name": os.environ.get("OTEL_SERVICE_NAME", "meridian-desk"),
                "service.version": "0.14.0",
                "openinference.project.name": os.environ.get("PHOENIX_PROJECT_NAME", "meridian-desk-ch14"),
            }
        )
        self.provider = TracerProvider(resource=resource)
        self.recorder = InMemorySpanRecorder()
        self.jsonl_exporter = JSONLSpanExporter(self.spans_path)

        self.provider.add_span_processor(SimpleSpanProcessor(self.recorder))
        self.provider.add_span_processor(SimpleSpanProcessor(self.jsonl_exporter))

        otlp_url, otlp_headers = _resolve_otlp_collector()
        self.otlp_endpoint = otlp_url
        if otlp_url:
            exporter = OTLPSpanExporter(endpoint=otlp_url, headers=otlp_headers or None, timeout=3)
            self.provider.add_span_processor(BatchSpanProcessor(exporter))

        trace.set_tracer_provider(self.provider)
        self.tracer = self.provider.get_tracer("desk.observability.genai", "0.14.0")

    @classmethod
    def get(cls) -> DeskTelemetry:
        with cls._lock:
            if cls._instance is None:
                cls._instance = DeskTelemetry()
            return cls._instance


_ACTIVE_RUN_LOCAL = threading.local()


def get_current_run_id() -> str:
    return getattr(_ACTIVE_RUN_LOCAL, "run_id", "") or "adhoc_run"


def get_current_agent_name() -> str:
    return getattr(_ACTIVE_RUN_LOCAL, "agent_name", "") or "desk-supervisor"


def wrap_for_thread(fn: Callable[..., T], *args: Any, **kwargs: Any) -> Callable[[], T]:
    captured_otel = otel_context.get_current()
    captured_run_id = get_current_run_id()
    captured_agent = get_current_agent_name()

    def _worker_entry() -> T:
        token = otel_context.attach(captured_otel)
        prev_run = getattr(_ACTIVE_RUN_LOCAL, "run_id", None)
        prev_agent = getattr(_ACTIVE_RUN_LOCAL, "agent_name", None)
        _ACTIVE_RUN_LOCAL.run_id = captured_run_id
        _ACTIVE_RUN_LOCAL.agent_name = captured_agent
        try:
            return fn(*args, **kwargs)
        finally:
            _ACTIVE_RUN_LOCAL.run_id = prev_run
            _ACTIVE_RUN_LOCAL.agent_name = prev_agent
            otel_context.detach(token)

    return _worker_entry


def bind_thread_context(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    return wrap_for_thread(fn, *args, **kwargs)()


def inject_a2a_trace_headers(headers: dict[str, str] | None = None) -> dict[str, str]:
    carrier = dict(headers or {})
    propagate.inject(carrier)
    if run_id := get_current_run_id():
        carrier["X-Meridian-Run-Id"] = run_id
    return carrier


def extract_a2a_trace_context(headers: dict[str, str]):
    return propagate.extract(headers)


def _provider_from_model(model: str) -> str:
    m = model.lower()
    if m.startswith("bedrock:") or "anthropic." in m:
        return "aws.bedrock"
    if "claude" in m:
        return "anthropic"
    if "gpt" in m:
        return "openai"
    return "custom"


def _clean_model(model: str) -> str:
    return model.split(":", 1)[1] if ":" in model else model


@contextmanager
def trace_agent_span(
    *,
    agent_name: str,
    run_id: str,
    model: str = "bedrock:global.anthropic.claude-sonnet-5-5",
    parent_agent: str | None = None,
    prompt_preview: str | None = None,
) -> Iterator[trace.Span]:
    dt = DeskTelemetry.get()
    prev_run = getattr(_ACTIVE_RUN_LOCAL, "run_id", None)
    prev_agent = getattr(_ACTIVE_RUN_LOCAL, "agent_name", None)
    _ACTIVE_RUN_LOCAL.run_id = run_id
    _ACTIVE_RUN_LOCAL.agent_name = agent_name
    t0 = time.perf_counter()
    with dt.tracer.start_as_current_span(f"invoke_agent {agent_name}", kind=SpanKind.INTERNAL) as span:
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.provider.name", _provider_from_model(model))
        span.set_attribute("gen_ai.agent.name", agent_name)
        span.set_attribute("gen_ai.agent.id", f"desk.{agent_name}")
        span.set_attribute("gen_ai.conversation.id", run_id)
        span.set_attribute("gen_ai.request.model", _clean_model(model))
        if parent_agent:
            span.set_attribute("desk.parent_agent", parent_agent)
        if prompt_preview:
            span.set_attribute("desk.prompt_preview", redact_pii_and_secrets(prompt_preview[:240]))
        try:
            yield span
            if span.status.status_code == StatusCode.UNSET:
                span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, redact_pii_and_secrets(str(exc))))
            raise
        finally:
            span.set_attribute("desk.latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))
            _ACTIVE_RUN_LOCAL.run_id = prev_run
            _ACTIVE_RUN_LOCAL.agent_name = prev_agent


@contextmanager
def trace_llm_span(
    *,
    model: str = "bedrock:global.anthropic.claude-sonnet-5-5",
    run_id: str | None = None,
    agent_name: str | None = None,
    step: int = 0,
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> Iterator[dict[str, Any]]:
    dt = DeskTelemetry.get()
    eff_run = run_id or get_current_run_id()
    eff_agent = agent_name or get_current_agent_name()
    clean_m = _clean_model(model)
    sink: dict[str, Any] = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cost_usd": 0.0,
        "finish_reason": "end_turn",
    }
    t0 = time.perf_counter()
    with dt.tracer.start_as_current_span(f"chat {clean_m}", kind=SpanKind.CLIENT) as span:
        span.set_attribute("gen_ai.operation.name", "chat")
        span.set_attribute("gen_ai.provider.name", _provider_from_model(model))
        span.set_attribute("gen_ai.request.model", clean_m)
        span.set_attribute("gen_ai.request.max_tokens", max_tokens)
        span.set_attribute("gen_ai.request.temperature", temperature)
        span.set_attribute("gen_ai.agent.name", eff_agent)
        span.set_attribute("gen_ai.conversation.id", eff_run)
        span.set_attribute("desk.step", step)
        try:
            yield sink
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, redact_pii_and_secrets(str(exc))))
            raise
        finally:
            in_tok = int(sink.get("input_tokens") or 0)
            out_tok = int(sink.get("output_tokens") or 0)
            cost = float(sink.get("cost_usd") or 0.0)
            if cost == 0.0 and (in_tok or out_tok):
                cost = (in_tok * 0.000003) + (out_tok * 0.000015)
            span.set_attribute("gen_ai.usage.input_tokens", in_tok)
            span.set_attribute("gen_ai.usage.output_tokens", out_tok)
            span.set_attribute("gen_ai.usage.cache_read_input_tokens", int(sink.get("cache_read_tokens") or 0))
            span.set_attribute("gen_ai.usage.cache_creation_input_tokens", int(sink.get("cache_write_tokens") or 0))
            span.set_attribute("gen_ai.response.finish_reasons", [str(sink.get("finish_reason") or "end_turn")])
            span.set_attribute("desk.cost_usd", round(cost, 6))
            span.set_attribute("desk.latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))


@contextmanager
def trace_tool_span(
    *,
    tool_name: str,
    tool_call_id: str = "",
    run_id: str | None = None,
    agent_name: str | None = None,
    step: int = 0,
    tool_type: str = "function",
    args_preview: str | None = None,
) -> Iterator[dict[str, Any]]:
    dt = DeskTelemetry.get()
    eff_run = run_id or get_current_run_id()
    eff_agent = agent_name or get_current_agent_name()
    sink: dict[str, Any] = {
        "result_bytes": 0,
        "permission_decision": "allow",
        "error_code": None,
        "error_message": None,
    }
    t0 = time.perf_counter()
    with dt.tracer.start_as_current_span(f"execute_tool {tool_name}", kind=SpanKind.INTERNAL) as span:
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", tool_name)
        span.set_attribute("gen_ai.tool.call.id", tool_call_id or f"call_{tool_name}_{step}")
        span.set_attribute("gen_ai.tool.type", tool_type)
        span.set_attribute("gen_ai.agent.name", eff_agent)
        span.set_attribute("gen_ai.conversation.id", eff_run)
        span.set_attribute("desk.step", step)
        if args_preview:
            span.set_attribute("desk.tool_args_preview", redact_pii_and_secrets(args_preview[:200]))
        try:
            yield sink
            if err := sink.get("error_code"):
                span.set_attribute("error.type", str(err))
                span.set_status(
                    Status(StatusCode.ERROR, redact_pii_and_secrets(str(sink.get("error_message") or err)))
                )
            else:
                span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_attribute("error.type", type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, redact_pii_and_secrets(str(exc))))
            raise
        finally:
            span.set_attribute("desk.result_bytes", int(sink.get("result_bytes") or 0))
            span.set_attribute("desk.permission_decision", str(sink.get("permission_decision") or "allow"))
            span.set_attribute("desk.latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))


def find_offending_span(
    spans: Sequence[RecordedSpan],
    *,
    forbidden_tools_called: Sequence[str] = (),
    missing_required_tools: Sequence[str] = (),
    failure_reasons: Sequence[str] = (),
) -> OffendingSpanRef | None:
    if not spans:
        return None

    if forbidden_tools_called:
        bad = set(forbidden_tools_called)
        for s in spans:
            if s.operation_name == "execute_tool" and s.attributes.get("gen_ai.tool.name") in bad:
                return OffendingSpanRef(
                    trace_id=s.trace_id,
                    span_id=s.span_id,
                    parent_span_id=s.parent_span_id,
                    span_name=s.name,
                    agent_name=s.agent_name,
                    operation_name=s.operation_name,
                    error_type="FORBIDDEN_TOOL_CALL",
                    detail=redact_pii_and_secrets(
                        f"Executed forbidden tool '{s.attributes.get('gen_ai.tool.name')}'"
                    ),
                    duration_ms=s.duration_ms,
                )

    err_spans = [s for s in spans if s.status_code == "ERROR"]
    if err_spans:
        leaf = [s for s in err_spans if s.operation_name in ("execute_tool", "chat")]
        chosen = leaf[0] if leaf else err_spans[-1]
        return OffendingSpanRef(
            trace_id=chosen.trace_id,
            span_id=chosen.span_id,
            parent_span_id=chosen.parent_span_id,
            span_name=chosen.name,
            agent_name=chosen.agent_name,
            operation_name=chosen.operation_name,
            error_type=chosen.error_type or "SPAN_ERROR",
            detail=redact_pii_and_secrets(chosen.status_description or "Span marked ERROR"),
            duration_ms=chosen.duration_ms,
        )

    chats = [s for s in spans if s.operation_name == "chat"]
    if missing_required_tools and chats:
        last_chat = chats[-1]
        return OffendingSpanRef(
            trace_id=last_chat.trace_id,
            span_id=last_chat.span_id,
            parent_span_id=last_chat.parent_span_id,
            span_name=last_chat.name,
            agent_name=last_chat.agent_name,
            operation_name=last_chat.operation_name,
            error_type="MISSING_REQUIRED_TOOL",
            detail=f"Finalized answer without calling: {', '.join(missing_required_tools)}",
            duration_ms=last_chat.duration_ms,
        )

    anchor = chats[-1] if chats else spans[0]
    return OffendingSpanRef(
        trace_id=anchor.trace_id,
        span_id=anchor.span_id,
        parent_span_id=anchor.parent_span_id,
        span_name=anchor.name,
        agent_name=anchor.agent_name,
        operation_name=anchor.operation_name,
        error_type="GRADER_ASSERTION_FAILURE",
        detail=redact_pii_and_secrets(
            "; ".join(failure_reasons[:2]) if failure_reasons else "Post-run evaluation check failed"
        ),
        duration_ms=anchor.duration_ms,
    )


_INSTRUMENTED = False


def _extract_usage_into_sink(res: Any, sink: dict[str, Any]) -> None:
    usage = getattr(res, "usage", None) or (res.get("usage") if isinstance(res, dict) else None)
    src = usage or res
    for attr_in in ("input_tokens", "prompt_tokens", "in_tokens"):
        val = getattr(src, attr_in, None) if not isinstance(src, dict) else src.get(attr_in)
        if isinstance(val, (int, float)) and val > 0:
            sink["input_tokens"] = int(val)
            break
    for attr_out in ("output_tokens", "completion_tokens", "out_tokens"):
        val = getattr(src, attr_out, None) if not isinstance(src, dict) else src.get(attr_out)
        if isinstance(val, (int, float)) and val > 0:
            sink["output_tokens"] = int(val)
            break
    for attr_cost in ("est_cost", "estimated_cost", "cost_usd", "total_cost_usd"):
        val = getattr(res, attr_cost, None) if not isinstance(res, dict) else res.get(attr_cost)
        if isinstance(val, (int, float)) and val > 0:
            sink["cost_usd"] = float(val)
            break


def _wrap_agent_class_methods(cls: type[Any], agent_label: str) -> None:
    for m_name, raw_attr in list(cls.__dict__.items()):
        if m_name.startswith("_") or not inspect.isfunction(raw_attr):
            continue
        if getattr(raw_attr, "_otel_wrapped", False):
            continue
        if inspect.iscoroutinefunction(raw_attr):

            @functools.wraps(raw_attr)
            async def _wrapped_async(
                self: Any,
                *args: Any,
                __orig: Callable[..., Any] = raw_attr,
                __label: str = agent_label,
                **kwargs: Any,
            ) -> Any:
                parent = get_current_agent_name()
                with trace_agent_span(agent_name=__label, run_id=get_current_run_id(), parent_agent=parent):
                    return await __orig(self, *args, **kwargs)

            _wrapped_async._otel_wrapped = True  # type: ignore[attr-defined]
            setattr(cls, m_name, _wrapped_async)
        else:

            @functools.wraps(raw_attr)
            def _wrapped_sync(
                self: Any,
                *args: Any,
                __orig: Callable[..., Any] = raw_attr,
                __label: str = agent_label,
                **kwargs: Any,
            ) -> Any:
                parent = get_current_agent_name()
                with trace_agent_span(agent_name=__label, run_id=get_current_run_id(), parent_agent=parent):
                    return __orig(self, *args, **kwargs)

            _wrapped_sync._otel_wrapped = True  # type: ignore[attr-defined]
            setattr(cls, m_name, _wrapped_sync)


def instrument_desk_runtime() -> None:
    global _INSTRUMENTED
    if _INSTRUMENTED:
        return
    DeskTelemetry.get()

    orig_submit = ThreadPoolExecutor.submit
    if not getattr(orig_submit, "_otel_wrapped", False):

        @functools.wraps(orig_submit)
        def _wrapped_submit(self: Any, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            return orig_submit(self, wrap_for_thread(fn, *args, **kwargs))

        _wrapped_submit._otel_wrapped = True  # type: ignore[attr-defined]
        ThreadPoolExecutor.submit = _wrapped_submit  # type: ignore[method-assign]

    try:
        from desk.llm import client as llm_mod

        for _, cls in inspect.getmembers(llm_mod, inspect.isclass):
            if cls.__module__ != llm_mod.__name__:
                continue
            for m_name in ("chat", "complete", "generate", "invoke", "call_with_tools"):
                if hasattr(cls, m_name):
                    orig = getattr(cls, m_name)
                    if getattr(orig, "_otel_wrapped", False) or inspect.iscoroutinefunction(orig):
                        continue

                    @functools.wraps(orig)
                    def _wrapped_llm(self: Any, *args: Any, __orig: Callable[..., Any] = orig, **kwargs: Any) -> Any:
                        model_id = str(getattr(self, "model", getattr(self, "model_id", "claude-sonnet-5-5")))
                        with trace_llm_span(model=model_id, max_tokens=int(kwargs.get("max_tokens", 4096))) as sink:
                            out = __orig(self, *args, **kwargs)
                            _extract_usage_into_sink(out, sink)
                            return out

                    _wrapped_llm._otel_wrapped = True  # type: ignore[attr-defined]
                    setattr(cls, m_name, _wrapped_llm)
    except Exception:
        pass

    try:
        from desk.tools import runner as runner_mod

        for _, cls in inspect.getmembers(runner_mod, inspect.isclass):
            if cls.__module__ != runner_mod.__name__:
                continue
            for m_name in ("execute", "run_tool", "dispatch", "call_tool"):
                if hasattr(cls, m_name):
                    orig_t = getattr(cls, m_name)
                    if getattr(orig_t, "_otel_wrapped", False) or inspect.iscoroutinefunction(orig_t):
                        continue

                    @functools.wraps(orig_t)
                    def _wrapped_tool(self: Any, *args: Any, __orig: Callable[..., Any] = orig_t, **kwargs: Any) -> Any:
                        t_name = str(kwargs.get("name") or kwargs.get("tool_name") or (args[0] if args else "tool"))
                        with trace_tool_span(tool_name=t_name) as sink:
                            out = __orig(self, *args, **kwargs)
                            raw = json.dumps(out, default=str)
                            sink["result_bytes"] = len(raw.encode("utf-8"))
                            if isinstance(out, dict) and out.get("error_code"):
                                sink["error_code"] = out["error_code"]
                                sink["error_message"] = redact_pii_and_secrets(
                                    str(out.get("error", out["error_code"]))
                                )
                            elif isinstance(out, str) and any(
                                err_tok in out
                                for err_tok in ("SANDBOX_FS_BLOCKED", "SANDBOX_NETWORK_BLOCKED", "SKILL_NOT_FOUND")
                            ):
                                sink["error_code"] = "TOOL_EXECUTION_BLOCKED"
                                sink["error_message"] = redact_pii_and_secrets(out[:160])
                            return out

                    _wrapped_tool._otel_wrapped = True  # type: ignore[attr-defined]
                    setattr(cls, m_name, _wrapped_tool)
    except Exception:
        pass

    try:
        from desk.multiagent import subagents as sub_mod

        for _, cls in inspect.getmembers(sub_mod, inspect.isclass):
            if cls.__module__ == sub_mod.__name__ and cls.__name__.endswith("Agent"):
                _wrap_agent_class_methods(cls, cls.__name__)
    except Exception:
        pass

    try:
        from desk.multiagent import orchestrator as orch_mod

        if hasattr(orch_mod, "LeadAuditOrchestrator"):
            _wrap_agent_class_methods(orch_mod.LeadAuditOrchestrator, "LeadAuditOrchestrator")
    except Exception:
        pass

    try:
        from desk.multiagent import a2a as a2a_mod

        if hasattr(a2a_mod, "A2APricingClient"):
            _wrap_agent_class_methods(a2a_mod.A2APricingClient, "A2APricingClient")
    except Exception:
        pass

    try:
        import httpx

        orig_req = httpx.Client.request
        if not getattr(orig_req, "_otel_wrapped", False):

            @functools.wraps(orig_req)
            def _wrapped_httpx_req(self: Any, method: str, url: Any, *args: Any, **kwargs: Any) -> Any:
                hdrs = dict(kwargs.get("headers") or {})
                kwargs["headers"] = inject_a2a_trace_headers(hdrs)
                return orig_req(self, method, url, *args, **kwargs)

            _wrapped_httpx_req._otel_wrapped = True  # type: ignore[attr-defined]
            httpx.Client.request = _wrapped_httpx_req  # type: ignore[method-assign]
    except Exception:
        pass

    _INSTRUMENTED = True