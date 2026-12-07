FROM python:3.12-slim

ARG INSTALL_SEMANTIC=0

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
COPY bench/ bench/
COPY corpus/ corpus/

RUN if [ "$INSTALL_SEMANTIC" = "1" ]; then \
      pip install --no-cache-dir -e ".[proxy,semantic]"; \
    else \
      pip install --no-cache-dir -e ".[proxy]"; \
    fi \
    && python -m bench.train --out .llmfw/clf.npz \
    && python -m bench.run --split eval --mutations --out results \
    && chmod -R a+rwX /app

ENV PORT=8000 \
    HF_HOME=/tmp/hf_cache \
    LLMFW_POLICY=agent

EXPOSE 8000

CMD ["sh", "-c", "uvicorn llmfw.proxy:app --host 0.0.0.0 --port ${PORT:-8000}"]
