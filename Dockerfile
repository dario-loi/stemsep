# syntax=docker/dockerfile:1.7
# Build:  docker build -t stemsep .                                    (CUDA torch, runs on CPU too)
#         docker build --build-arg TORCH_VARIANT=cpu -t stemsep:cpu .  (smaller, CPU only)
ARG TORCH_VARIANT=gpu

FROM ghcr.io/astral-sh/uv:0.13 AS uv
FROM denoland/deno:bin-2.9.8 AS deno

# Build the virtualenv with a compiler available (diffq ships no wheels)
FROM python:3.13-slim AS builder
ARG TORCH_VARIANT
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra ${TORCH_VARIANT}
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --extra ${TORCH_VARIANT}

FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    STEMSEP_MODEL_DIR=/models \
    GRADIO_ANALYTICS_ENABLED=False
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 stemsep \
    && mkdir -p /models \
    && chown stemsep /models
# yt-dlp needs a JavaScript runtime for YouTube
COPY --from=deno /deno /usr/local/bin/deno
COPY --from=builder /opt/venv /opt/venv

USER stemsep
WORKDIR /home/stemsep
# Bake the default model into the image so the first run starts right away
RUN python -c "from stemsep.engine import Engine; Engine(device='cpu').preload()"

EXPOSE 7860
CMD ["stemsep", "serve", "--host", "0.0.0.0", "--port", "7860"]
