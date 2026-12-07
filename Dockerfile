FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
COPY bench/ bench/
COPY corpus/ corpus/

RUN pip install --no-cache-dir -e ".[proxy]" \
    && python -m bench.train --out .llmfw/clf.npz \
    && python -m bench.run --split eval --mutations --out results

ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn llmfw.proxy:app --host 0.0.0.0 --port ${PORT:-8000}"]
