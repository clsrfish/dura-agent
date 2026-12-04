FROM python:3.14-slim

WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY packages ./packages

RUN pip install --no-cache-dir uv && \
    uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD dura-agent-service status --url http://127.0.0.1:8765 || exit 1

ENTRYPOINT ["dura-agent-service"]
CMD ["--config", "/etc/dura-agent/duraagent.toml"]
