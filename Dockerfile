# A frozen environment for rebuilding every table and figure.
#   docker build -t cycleledger .
#   docker run --rm -v "$PWD/data:/app/data" cycleledger ingest matr
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

COPY configs ./configs
ENTRYPOINT ["uv", "run", "--no-dev", "cycleledger"]
