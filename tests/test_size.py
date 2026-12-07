"""Enforce the repository size budget (< 10 MB, excluding caches and VCS)."""

from __future__ import annotations

import os
from pathlib import Path

LIMIT = 10 * 1024 * 1024
EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "results",
    ".llmfw",
    "build",
    "dist",
}
EXCLUDE_SUFFIXES = {".egg-info"}

ROOT = Path(__file__).resolve().parent.parent


def _repo_size() -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [
            d for d in dirnames if d not in EXCLUDE_DIRS and not d.endswith(".egg-info")
        ]
        for name in filenames:
            path = Path(dirpath) / name
            if any(str(path).endswith(s) for s in EXCLUDE_SUFFIXES):
                continue
            total += path.stat().st_size
    return total


def test_repo_under_ten_megabytes() -> None:
    size = _repo_size()
    assert size < LIMIT, f"repo is {size / 1024 / 1024:.2f} MB, budget is 10 MB"


def test_no_committed_model_weights() -> None:
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in EXCLUDE_DIRS for part in path.parts):
            continue
        assert path.suffix not in {".pt", ".pth", ".safetensors"}, f"model weight in repo: {path}"
