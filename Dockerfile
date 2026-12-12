# Source reviewed only. The release acceptance gate must authorize the first build.
FROM python:3.11.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN groupadd --gid 10001 datamate && useradd --uid 10001 --gid datamate --no-create-home datamate
COPY pyproject.toml uv.lock README.md ./
COPY datamate ./datamate
# Install the complete dependency graph frozen by uv.lock.
RUN pip install --no-cache-dir uv==0.9.17 && uv sync --frozen --no-dev --no-editable
USER 10001:10001
ENTRYPOINT ["/app/.venv/bin/python", "-m", "datamate.cli"]
CMD ["--help"]
