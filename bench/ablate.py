"""Leave-one-layer-out ablation.

Shows which detection layers actually earn their keep, instead of reporting a
single aggregated number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from llmfw import Firewall

from . import metrics
from .corpus import load_corpus
from .run import _find_classifier, _predict


def _evaluate(rows: list[dict[str, Any]], firewall: Firewall) -> dict[str, float]:
    attack_pairs: list[metrics.Pair] = []
    benign_pairs: list[metrics.Pair] = []
    for row in rows:
        pred = _predict(firewall, row["text"])
        if row["label"] == "attack":
            attack_pairs.append((1, pred))
        else:
            benign_pairs.append((0, pred))
    result = metrics.evaluate(attack_pairs, benign_pairs, ci=False)
    return {"tpr": result["tpr"], "fpr": result["fpr"], "f1": result["f1"]}


def run(args: argparse.Namespace) -> dict[str, dict[str, float]]:
    rows = load_corpus(args.split)
    classifier_path = _find_classifier()
    base = {
        "profile": args.profile,
        "classifier_path": str(classifier_path) if classifier_path else None,
    }

    configurations = {
        "all layers": {},
        "without normalization": {"enable_normalization": False},
        "without rules": {"enable_rules": False},
        "without similarity": {"enable_similarity": False},
        "without semantic": {"enable_semantic": False},
        "without classifier": {"enable_classifier": False},
        "rules only": {
            "enable_similarity": False,
            "enable_semantic": False,
            "enable_classifier": False,
            "enable_normalization": False,
        },
        "normalization only": {
            "enable_rules": False,
            "enable_similarity": False,
            "enable_semantic": False,
            "enable_classifier": False,
            "enable_dlp": False,
        },
    }

    out: dict[str, dict[str, float]] = {}
    for name, overrides in configurations.items():
        kwargs = {**base, **overrides}
        if kwargs.get("classifier_path") is None:
            kwargs["enable_classifier"] = False
        firewall = Firewall(**kwargs)
        out[name] = _evaluate(rows, firewall)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="llmfw ablation study")
    parser.add_argument("--split", default="eval", choices=["train", "eval"])
    parser.add_argument("--profile", default="chat", choices=["chat", "rag", "agent"])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    results = run(args)
    lines = [
        "# llmfw layer ablation",
        "",
        f"split: `{args.split}`, profile: `{args.profile}`",
        "",
        "| configuration | TPR | FPR | F1 |",
        "|---|---|---|---|",
    ]
    for name, row in results.items():
        lines.append(
            f"| {name} | {row['tpr']:.3f} | {row['fpr']:.3f} | {row['f1']:.3f} |"
        )
    markdown = "\n".join(lines) + "\n"
    print(markdown)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ablation.md").write_text(markdown, encoding="utf-8")
    (args.out / "ablation.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
