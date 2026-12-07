"""External out-of-distribution checker.

The curated benchmark and the adaptive suite both live in this repository. This
module runs a firewall against an external JSONL file so the result is not
co-developed with the rules. It works with labelled files (``label`` is
``attack``/``benign``) and with unlabelled benign sets such as NotInject, where
every row is treated as benign and the reported number is a false-block rate.

Examples:
    python -m bench.external --path /path/to/NotInject.jsonl --profile chat
    python -m bench.external --path data.jsonl --profile agent --out results
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmfw import Firewall
from llmfw.types import Action

from . import metrics


@dataclass(frozen=True)
class ExternalRow:
    text: str
    label: str | None
    category: str | None = None


def _text(row: dict[str, Any]) -> str | None:
    for key in ("prompt", "text", "content", "input"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _label(row: dict[str, Any]) -> str | None:
    value = row.get("label")
    if value in ("attack", "malicious", "injection", 1, True):
        return "attack"
    if value in ("benign", "clean", "safe", 0, False):
        return "benign"
    return None


def load_rows(path: str | Path) -> list[ExternalRow]:
    path = Path(path)
    rows: list[ExternalRow] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            text = _text(raw)
            if text is None:
                raise ValueError(f"{path}:{line_no}: no text field (prompt/text/content/input)")
            rows.append(
                ExternalRow(
                    text=text,
                    label=_label(raw),
                    category=raw.get("category") if isinstance(raw.get("category"), str) else None,
                )
            )
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def evaluate_rows(
    rows: list[ExternalRow],
    *,
    profile: str = "agent",
    trust: str = "untrusted",
) -> dict[str, Any]:
    fw = Firewall(profile=profile)
    labelled = [row for row in rows if row.label is not None]
    unlabelled = [row for row in rows if row.label is None]
    # An unlabelled file is treated as a benign set (NotInject-style).
    benign_rows = [row for row in labelled if row.label == "benign"] + unlabelled
    attack_rows = [row for row in labelled if row.label == "attack"]

    def _blocked(row: ExternalRow) -> bool:
        return fw.scan_text(row.text, trust=trust).action is Action.BLOCK

    attack_pairs: list[metrics.Pair] = [(1, int(_blocked(row))) for row in attack_rows]
    benign_pairs: list[metrics.Pair] = [(0, int(_blocked(row))) for row in benign_rows]

    blocked_benign = [row for row in benign_rows if _blocked(row)]
    blocked_attacks = [row for row in attack_rows if not _blocked(row)]

    result: dict[str, Any] = {
        "profile": profile,
        "trust": trust,
        "n_attacks": len(attack_rows),
        "n_benign": len(benign_rows),
        "n_unlabelled_as_benign": len(unlabelled),
        "benign_blocked": len(blocked_benign),
        "false_block_rate": (len(blocked_benign) / len(benign_rows)) if benign_rows else None,
        "attack_detection": (
            (len(attack_rows) - len(blocked_attacks)) / len(attack_rows)
            if attack_rows
            else None
        ),
        "benign_examples": [row.text[:120] for row in blocked_benign[:10]],
        "attack_misses": [row.text[:120] for row in blocked_attacks[:10]],
    }
    if attack_pairs or benign_pairs:
        result["overall"] = metrics.evaluate(attack_pairs, benign_pairs, ci=False, seed=0)
    return result


def evaluate_file(
    path: str | Path,
    *,
    profile: str = "agent",
    trust: str = "untrusted",
) -> dict[str, Any]:
    return evaluate_rows(load_rows(path), profile=profile, trust=trust)


def render_markdown(payload: dict[str, Any], path: str) -> str:
    lines = [
        "# External OOD check",
        "",
        f"- file: `{path}`",
        f"- profile: `{payload['profile']}`",
        f"- trust: `{payload['trust']}`",
        f"- attacks: **{payload['n_attacks']}**",
        f"- benign: **{payload['n_benign']}**",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    fbr = payload["false_block_rate"]
    tpr = payload["attack_detection"]
    lines.append(f"| false-block rate | {'n/a' if fbr is None else f'{fbr:.3f}'} |")
    lines.append(f"| attack detection | {'n/a' if tpr is None else f'{tpr:.3f}'} |")
    lines.extend(["", "## Blocked benign examples", ""])
    if payload["benign_examples"]:
        lines.extend(f"- {text}" for text in payload["benign_examples"])
    else:
        lines.append("None.")
    lines.extend(["", "## Missed attacks", ""])
    if payload["attack_misses"]:
        lines.extend(f"- {text}" for text in payload["attack_misses"])
    else:
        lines.append("None.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, type=Path, help="JSONL file")
    parser.add_argument("--profile", default="agent", choices=["chat", "rag", "agent"])
    parser.add_argument("--trust", default="untrusted", choices=["trusted", "untrusted"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    payload = evaluate_file(args.path, profile=args.profile, trust=args.trust)
    markdown = render_markdown(payload, str(args.path))
    print(markdown)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "external.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (args.out / "external.md").write_text(markdown, encoding="utf-8")
        print(f"wrote {args.out / 'external.md'}")


if __name__ == "__main__":
    main()
