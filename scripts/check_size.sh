#!/usr/bin/env bash
# Fail if the repository (working tree, excluding VCS/caches) exceeds 10 MB.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIMIT=$((10 * 1024 * 1024))

SIZE=$(du -sb \
  --exclude=.git \
  --exclude=.venv \
  --exclude=venv \
  --exclude=__pycache__ \
  --exclude=.pytest_cache \
  --exclude=.ruff_cache \
  --exclude=results \
  --exclude=.llmfw \
  --exclude=build \
  --exclude=dist \
  --exclude='*.egg-info' \
  "$ROOT" | cut -f1)

HUMAN=$(numfmt --to=iec --suffix=B "$SIZE")

echo "repository size: $HUMAN (budget: 10.0MB, measured without .git/caches)"

if [ "$SIZE" -gt "$LIMIT" ]; then
  echo "FAIL: repository exceeds the 10 MB budget" >&2
  exit 1
fi

if [ -d "$ROOT/.git" ]; then
  git -C "$ROOT" count-objects -vH
fi

echo "OK: within budget"
