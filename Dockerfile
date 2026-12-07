FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app

COPY pyproject.toml uv.lock* README.md* NOTES.md* AGENTS.md ./
COPY src ./src
COPY skills ./skills
COPY data ./data

RUN uv venv && uv pip install --torch-backend cpu .
ENV PATH="/app/.venv/bin:$PATH"

RUN DESK_DATA_DIR=/app/data DESK_PROVIDER=bedrock AWS_REGION=us-east-1 AWS_ACCESS_KEY_ID=dummy AWS_SECRET_ACCESS_KEY=dummy desk ingest || rm -rf /app/data/chroma

EXPOSE 8000
CMD ["sh", "-c", "(if [ ! -f /app/data/chroma/chroma.sqlite3 ]; then desk ingest || true; fi) & exec desk mcp-serve --transport http --host 0.0.0.0 --port 8000"]