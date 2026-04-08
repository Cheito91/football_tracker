# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 – builder: install Python deps into a venv
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps required by OpenCV headless & torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --no-cache-dir --prefix=/install -r requirements.txt

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 – runtime image
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="Deep Machina" \
      description="Football tracker – 2D radar pipeline"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/install/bin:$PATH" \
    PYTHONPATH="/app"

# Copy installed packages from builder
COPY --from=builder /install /install

# Runtime system libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy source code
COPY football_tracker/ ./football_tracker/
COPY assets/           ./assets/
COPY scripts/          ./scripts/

# Install the package itself (no deps re-install)
COPY pyproject.toml .
RUN pip install --no-deps -e .

# Default: show CLI help
ENTRYPOINT ["football-tracker"]
CMD ["--help"]
