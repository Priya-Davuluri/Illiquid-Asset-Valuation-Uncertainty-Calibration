# Base image pinned by immutable multi-arch SHA-256 digest (python:3.12-slim-bookworm)
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install strictly pinned core dependencies (0 unpinned apt packages);
# expose scikit-learn's hash-pinned libgomp for LightGBM and strip third-party tests.
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --no-deps --no-compile --require-hashes --progress-bar off -r /app/requirements.lock \
    && find /usr/local/lib/python3.12/site-packages -type d -name tests -prune -exec rm -rf {} + \
    && GOMP_SO="$(find /usr/local/lib/python3.12/site-packages/scikit_learn.libs -name 'libgomp*.so.*' | head -n 1)" \
    && test -n "$GOMP_SO" \
    && ln -sf "$GOMP_SO" /usr/local/lib/libgomp.so.1 \
    && ldconfig

ENV LD_LIBRARY_PATH=/usr/local/lib

# Copy application source, tests, scripts, and sample data after dependency layers
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY tests /app/tests
COPY scripts /app/scripts
COPY data/sample /app/data/sample

RUN mkdir -p /app/outputs

CMD ["python", "-m", "valuation.cli", "demo"]
