FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/pjrpjr/iron-atoms"
LABEL org.opencontainers.image.description="Iron-Router zero-dependency OpenAI cost-saving proxy (60-95% LLM savings), Ed25519 savings clearing, 8 mathematical micro-kernels, and standalone STDIO MCP server."
LABEL org.opencontainers.image.licenses="MIT"
LABEL io.modelcontextprotocol.server.name="io.github.pjrpjr/iron-atoms"

RUN apt-get update && apt-get install -y --no-install-recommends openssl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY packages/iron-atoms-core /app/packages/iron-atoms-core
RUN pip install --no-cache-dir --no-deps /app/packages/iron-atoms-core

EXPOSE 8787
ENTRYPOINT ["iron-atoms-core"]
CMD ["mcp-serve"]
