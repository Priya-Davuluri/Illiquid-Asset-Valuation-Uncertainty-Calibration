# Base image pinned by immutable multi-arch SHA-256 digest (python:3.12-slim-bookworm)
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# libgomp1 is required by LightGBM at runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install strictly pinned core dependencies without compiling unused .pyc files,
# and strip third-party test suites in the same layer to minimize export/unpack size.
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --no-deps --no-compile --require-hashes --progress-bar off -r /app/requirements.lock \
    && find /usr/local/lib/python3.12/site-packages -type d -name tests -prune -exec rm -rf {} +

# Copy application source, tests, scripts, and sample data after dependency layers
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY tests /app/tests
COPY scripts /app/scripts
COPY data/sample /app/data/sample

RUN mkdir -p /app/outputs

CMD ["python", "-m", "valuation.cli", "demo"]
