FROM node:22-bookworm-slim AS jsruntime
FROM ghcr.io/astral-sh/uv:0.9.11 AS uv
# The code without the gameplay videos. They get a layer of their own below, which releases share.
FROM busybox:stable AS code
COPY app /src/app
RUN rm -rf /src/app/media/arcade
FROM python:3.12-slim-trixie
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    CLIPR_ENV_FILE="" CLIPR_DATA_DIR=/data CLIPR_BETA_BIND=0.0.0.0 \
    UV_NO_DEV=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:${PATH}"
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=jsruntime /usr/local/bin/node /usr/local/bin/node
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY app/media/arcade ./app/media/arcade
COPY --from=code /src/app ./app
COPY tools ./tools
COPY fonts ./fonts
COPY *.py ./
RUN useradd --create-home --uid 10001 clipr && mkdir -p /data && chown clipr:clipr /data
USER clipr
EXPOSE 8000
CMD ["python", "-B", "serve_beta.py"]
