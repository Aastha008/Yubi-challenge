# syntax=docker/dockerfile:1.7

# Stage 1: Build wheelhouse & compile dependencies reproducibly
FROM python:3.12.16-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock pyproject.toml ./
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip==26.1.2 setuptools==84.0.0 wheel==0.48.0 \
    && pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
RUN pip install --no-deps --no-build-isolation -e .


# Stage 2: Minimal offline runtime image
FROM python:3.12.16-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PATH="/opt/venv/bin:$PATH" \
    VOICE_SAFETY_OFFLINE=1

RUN groupadd --gid 10001 auditor \
    && useradd --uid 10001 --gid auditor --shell /bin/bash --create-home auditor

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /build/pyproject.toml /app/pyproject.toml
COPY --from=builder /build/requirements.lock /app/requirements.lock
COPY --from=builder /build/src /app/src
COPY --from=builder /build/tests /app/tests

RUN mkdir -p /app/artifacts && chown -R auditor:auditor /app

USER auditor

# Default CLI run: adversarial eval + 10k burst benchmark (tests run separately via `pytest tests/ -q`)
CMD ["python", "-m", "src.cli", "run-all", "--calls", "10000", "--eval-calls", "400", "--workers", "4", "--seed", "42", "--output-dir", "/app/artifacts"]
