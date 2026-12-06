# Meridian Desk — Production On-Call Runbook (`ch15`)

## 1. Service Level Objectives (SLOs)
| SLI | Target SLO | Alert Threshold |
|---|---|---|
| Interactive `/v1/chat/stream` Availability | `>= 99.9%` | User-facing error rate `> 0.5%` over 5m |
| Interactive Latency (`p95`) under 50-user load | `<= 500 ms` (gateway overhead) | `p95 > 800 ms` over 5m |
| Background Job Submission (`POST /v1/jobs/submit`) | `p95 <= 100 ms` (`202 Accepted`) | Queue depth `> 100` or stale leases `> 0` |
| Cross-Tenant Isolation & Trace PII Leaks | `100%` isolated / `0` leaks | Any `TENANT_ISOLATION_VIOLATION` (`SEV-1`) |

## 2. Quick Triage Commands
```powershell
# 1. Inspect p50/p95 latency, error %, provider health, worker leases & online sampling
uv run desk dashboard

# 2. Inspect 7-day spend by tenant & model tier
uv run desk tenant-spend --days 7

# 3. Emergency 1-step prompt/config rollback (<10ms)
uv run desk rollback