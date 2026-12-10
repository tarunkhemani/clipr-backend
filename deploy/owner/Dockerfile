ARG APP_IMAGE
FROM node:22-bookworm-slim AS cli
ARG CODEX_VERSION=0.175.0
RUN npm install --prefix /opt/freeclip-codex --no-audit --no-fund "@openai/codex@${CODEX_VERSION}" \
    && /opt/freeclip-codex/node_modules/.bin/codex --version
FROM ${APP_IMAGE}
COPY --from=cli /opt/freeclip-codex /opt/freeclip-codex
ENV CLIPR_CODEX_BINARY=/opt/freeclip-codex/node_modules/.bin/codex
RUN /opt/freeclip-codex/node_modules/.bin/codex --version
