# Meridian Desk — Stage 7 Production Architecture (`ch15`)

## 1. End-to-End Topology

```text
  [ Enterprise Tenants: kaveri_heavy | deccan_hydraulics | vindhya_turbines ]
         │  Headers: X-Tenant-ID, X-User-ID, X-User-Role, X-Session-ID
         ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Stateless FastAPI API Tier (Horizontal Replicas behind ALB / Nginx)     │
  │  • POST /v1/chat/stream (SSE)      • POST /v1/webhooks/approvals (HMAC) │
  │  • POST /v1/jobs/submit (202)      • GET  /v1/jobs/{id}[/events|/result]│
  │  • GET  /v1/tenants/{id}/spend     • GET  /v1/metrics/dashboard         │
  └──────┬──────────────────────────┬───────────────────────────┬───────────┘
         │ contextvars TenantCtx    │ Durable Lease Queue       │ Prompt/Config
         ▼                          ▼                           ▼
  ┌─────────────────────┐  ┌─────────────────────────┐  ┌───────────────────┐
  │ AI Gateway (LiteLLM)│  │ Horizontal Worker Pool  │  │ Release Registry  │
  │ • Haiku vs Sonnet   │  │ • worker-01..worker-N   │  │ • SemVer + SHA256 │
  │ • Failover Circuit  │  │ • Lease + Heartbeat     │  │ • CI Eval Gate    │
  │ • Tenant $ Budgets  │  │ • Shard Checkpoints     │  │ • Canary / Shadow │
  │ • Tenant SHA Cache  │  │ • Ephemeral Sandboxes   │  │ • 1-Step Rollback │
  └──┬───────┬───────┬──┘  └───────────┬─────────────┘  └───────────────────┘
     │       │       │                 │
     ▼       ▼       ▼                 ▼
 [Bedrock][Anthropic][Azure]  ┌─────────────────────────────────────────────┐
 (Primary)(Failover1)(Fail2)  │ Load-Balanced MCP Pool (mcp-01..mcp-03)     │
                              │ Health-checked round-robin + circuit break  │
                              └─────────────────────┬───────────────────────┘
                                                    ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Multi-Tenant Persistence & Observability Plane                          │
  │  • Postgres / WAL State: jobs, checkpoints, workflows, spend_ledger     │
  │  • Redis / Event Bus: job leases, SSE pub/sub, rate-limit counters      │
  │  • Isolated Vector & Memory Partitions: docs_{tenant_id}, mem_{tenant}  │
  │  • Online Adaptive OTel Sampler -> Zero-PII Collector (Phoenix/OTLP)    │
  └─────────────────────────────────────────────────────────────────────────┘