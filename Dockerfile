FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
COPY data data
RUN uv sync --locked --no-dev --no-cache && uv run --no-dev python -c "from support_agent import policies; policies.store()"
RUN useradd app && mkdir -p runs && chown -R app runs
USER app
EXPOSE 8000
# The language model runs outside: set OLLAMA_HOST, or LLM_PROVIDER and a key.
CMD [".venv/bin/uvicorn", "support_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
