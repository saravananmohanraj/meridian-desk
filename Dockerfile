FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app

COPY pyproject.toml uv.lock* README.md* ./
COPY src ./src
COPY data ./data
COPY skills ./skills
COPY AGENTS.md ./

RUN uv sync --no-dev

EXPOSE 8765
CMD ["uv", "run", "desk", "mcp-serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8765"]