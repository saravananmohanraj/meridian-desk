FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app

COPY pyproject.toml uv.lock* README.md* AGENTS.md ./
COPY src ./src
COPY skills ./skills
COPY data ./data

RUN uv sync --no-dev

EXPOSE 8000

# Default: Stateless HTTP MCP Server (/mcp and /healthz)
# Swap to `desk workflow serve-webhook --host 0.0.0.0 --port 8000` for Ch11 HITL webhooks
# or `desk a2a-serve --host 0.0.0.0 --port 8000` for Ch12 A2A Pricing Agent
CMD ["uv", "run", "desk", "mcp-serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8000"]