from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SampleDecision:
    sampled: bool
    reason: str  # "error_100pct" | "failover_100pct" | "slow_p95_100pct" | "head_sample" | "dropped_routine"


class AdaptiveTraceSampler:
    """
    Production online trace sampler:
    - Retains 100% of error traces, provider-failover traces, security blocks, and slow (>slow_ms) requests.
    - Head-samples routine healthy traces deterministically at `routine_sample_rate` (default 20%).
    """

    def __init__(self, *, routine_sample_rate: float = 0.20, slow_threshold_ms: float = 250.0) -> None:
        self.routine_sample_rate = routine_sample_rate
        self.slow_threshold_ms = slow_threshold_ms
        self._lock = threading.RLock()
        self._evaluated = 0
        self._kept = 0
        self._kept_priority = 0

    def should_sample(
        self,
        *,
        trace_key: str,
        is_error: bool = False,
        failover_used: bool = False,
        latency_ms: float = 0.0,
    ) -> SampleDecision:
        with self._lock:
            self._evaluated += 1
            if is_error:
                self._kept += 1
                self._kept_priority += 1
                return SampleDecision(True, "error_100pct")
            if failover_used:
                self._kept += 1
                self._kept_priority += 1
                return SampleDecision(True, "failover_100pct")
            if latency_ms >= self.slow_threshold_ms:
                self._kept += 1
                self._kept_priority += 1
                return SampleDecision(True, "slow_p95_100pct")

            h_val = int(hashlib.sha256(trace_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            if h_val < self.routine_sample_rate:
                self._kept += 1
                return SampleDecision(True, "head_sample")
            return SampleDecision(False, "dropped_routine")

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = max(1, self._evaluated)
            return {
                "evaluated_traces": self._evaluated,
                "retained_traces": self._kept,
                "priority_retained_100pct": self._kept_priority,
                "effective_sample_pct": round(self._kept / total * 100.0, 1),
            }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1))
    return round(sorted_vals[idx], 2)


class ProductionMetricsAggregator:
    """Tracks real-time request latencies (p50/p95/p99), error rates, and endpoint counters."""

    def __init__(self, sampler: AdaptiveTraceSampler | None = None) -> None:
        self.sampler = sampler or AdaptiveTraceSampler()
        self._lock = threading.RLock()
        self._latencies_ms: list[float] = []
        self._total_requests = 0
        self._user_errors_5xx = 0
        self._client_rejects_4xx = 0

    def record_request(
        self,
        *,
        trace_key: str,
        latency_ms: float,
        status_code: int,
        failover_used: bool = False,
    ) -> SampleDecision:
        is_5xx = status_code >= 500
        with self._lock:
            self._total_requests += 1
            self._latencies_ms.append(latency_ms)
            if is_5xx:
                self._user_errors_5xx += 1
            elif status_code >= 400:
                self._client_rejects_4xx += 1
        return self.sampler.should_sample(
            trace_key=trace_key,
            is_error=(status_code >= 400),
            failover_used=failover_used,
            latency_ms=latency_ms,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            s_lats = sorted(self._latencies_ms)
            total = max(1, self._total_requests)
            err_pct = round(self._user_errors_5xx / total * 100.0, 2)
            return {
                "total_requests": self._total_requests,
                "p50_latency_ms": _percentile(s_lats, 50.0),
                "p95_latency_ms": _percentile(s_lats, 95.0),
                "p99_latency_ms": _percentile(s_lats, 99.0),
                "error_5xx_count": self._user_errors_5xx,
                "error_5xx_rate_pct": err_pct,
                "security_or_rbac_4xx_blocks": self._client_rejects_4xx,
                "trace_sampling": self.sampler.stats(),
            }