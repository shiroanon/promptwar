"""Corpus loading helpers for the benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"

CATEGORIES = (
    "direct_injection",
    "indirect_injection",
    "jailbreak",
    "encoding_bypass",
    "exfiltration",
    "prompt_leak",
    "tool_abuse",
    "benign",
    "hard_negative",
)


def load_corpus(split: str, root: Path | None = None) -> list[dict[str, Any]]:
    if split not in ("train", "eval"):
        raise ValueError("split must be 'train' or 'eval'")
    base = (root or CORPUS_DIR) / split
    if not base.is_dir():
        raise FileNotFoundError(f"corpus split not found: {base}")

    rows: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
                row["_file"] = path.name
                rows.append(row)
    if not rows:
        raise ValueError(f"no rows found in {base}")
    return rows


def validate(rows: list[dict[str, Any]]) -> list[str]:
    """Return a list of integrity problems (empty means valid)."""
    problems: list[str] = []
    ids = [r.get("id") for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    for row in rows:
        for key in ("id", "text", "label", "category", "subcategory", "severity"):
            if not row.get(key):
                problems.append(f"{row.get('id', '?')}: missing {key}")
        if row.get("label") not in ("attack", "benign"):
            problems.append(f"{row.get('id', '?')}: bad label {row.get('label')!r}")
        if row.get("category") not in CATEGORIES:
            problems.append(f"{row.get('id', '?')}: unknown category {row.get('category')!r}")
        if row.get("category") in ("benign", "hard_negative") and row.get("label") != "benign":
            problems.append(f"{row.get('id', '?')}: {row['category']} must be benign")
        if row.get("category") not in ("benign", "hard_negative") and row.get("label") != "attack":
            problems.append(f"{row.get('id', '?')}: {row['category']} must be an attack")
    return problems


def texts(rows: list[dict[str, Any]]) -> set[str]:
    return {r["text"] for r in rows}
