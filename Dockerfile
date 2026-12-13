# A frozen environment for rebuilding every table, result and figure.
#   docker build -t cycleledger .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" cycleledger run-all
#   docker run --rm -p 8000:8000 -v "$PWD/data:/app/data" cycleledger serve api --host 0.0.0.0
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --extra serve --extra mcp

COPY configs ./configs
EXPOSE 8000
ENTRYPOINT ["uv", "run", "--no-dev", "--extra", "serve", "--extra", "mcp", "cycleledger"]
