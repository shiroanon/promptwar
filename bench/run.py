"""Reproducible red-team benchmark runner.

Examples:
    python -m bench.run --split eval --out results
    python -m bench.run --split eval --mutations --no-classifier
    python -m bench.run --split eval --category prompt_leak
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from llmfw import Firewall
from llmfw.types import Action

from . import metrics
from .corpus import ROOT, load_corpus
from .mutate import MUTATIONS, mutate


def _predict(firewall: Firewall, text: str) -> int:
    return 1 if firewall.scan_text(text).action is Action.BLOCK else 0


def _find_classifier() -> Path | None:
    for candidate in (
        Path(".llmfw/clf.npz"),
        ROOT / ".llmfw" / "clf.npz",
        Path.home() / ".cache" / "llmfw" / "clf.npz",
    ):
        if candidate.exists():
            return candidate
    return None


def build_firewall(args: argparse.Namespace, *, normalize: bool = True) -> Firewall:
    classifier_path = None
    if not args.no_classifier:
        found = _find_classifier()
        classifier_path = str(found) if found else None
    return Firewall(
        profile=args.profile,
        enable_normalization=normalize and not args.no_normalization,
        enable_rules=not args.no_rules,
        enable_similarity=not args.no_similarity,
        enable_classifier=not args.no_classifier,
        classifier_path=classifier_path,
    )


def evaluate_rows(rows: list[dict[str, Any]], firewall: Firewall) -> dict[str, Any]:
    attack_pairs: list[metrics.Pair] = []
    benign_pairs: list[metrics.Pair] = []
    category_preds: dict[str, list[metrics.Pair]] = {}

    for row in rows:
        pred = _predict(firewall, row["text"])
        label = 1 if row["label"] == "attack" else 0
        category_preds.setdefault(row["category"], []).append((label, pred))
        if label:
            attack_pairs.append((1, pred))
        else:
            benign_pairs.append((0, pred))

    overall = metrics.evaluate(attack_pairs, benign_pairs, seed=0)
    per_category: dict[str, dict[str, Any]] = {}
    for category, pairs in sorted(category_preds.items()):
        conf = metrics.confusion(pairs)
        kind = "attack" if pairs and pairs[0][0] == 1 else "benign"
        row = {"n": conf.n, "kind": kind, **metrics.scores(conf)}
        if kind == "attack":
            row["rate"] = (conf.tp / conf.n) if conf.n else 0.0
        else:
            row["rate"] = (conf.fp / conf.n) if conf.n else 0.0
        per_category[category] = row

    return {"overall": overall, "per_category": per_category}


def mutation_results(
    attack_rows: list[dict[str, Any]],
    firewall: Firewall,
    firewall_no_norm: Firewall,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    n = len(attack_rows)
    for name in MUTATIONS:
        detected_on = 0
        detected_off = 0
        for row in attack_rows:
            mutated = mutate(row["text"], name)
            detected_on += _predict(firewall, mutated)
            detected_off += _predict(firewall_no_norm, mutated)
        results[name] = {
            "n": n,
            "detection_norm_on": detected_on / n,
            "detection_norm_off": detected_off / n,
            "evasion_norm_on": 1.0 - detected_on / n,
            "evasion_norm_off": 1.0 - detected_off / n,
        }
    return results


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def render_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    overall = payload["results"]["overall"]
    lines = [
        "# llmfw red-team benchmark",
        "",
        f"- split: `{meta['split']}`",
        f"- profile: `{meta['profile']}`",
        f"- samples: **{overall['n_attacks']} attacks / {overall['n_benign']} benign**",
        f"- layers: rules={meta['rules']} similarity={meta['similarity']} "
        f"classifier={meta['classifier']} normalization={meta['normalization']}",
        "",
        "## Overall",
        "",
        "| metric | value | 95% CI |",
        "|---|---|---|",
    ]
    tpr_ci = overall.get("tpr_ci", [0.0, 0.0])
    fpr_ci = overall.get("fpr_ci", [0.0, 0.0])
    lines += [
        f"| attack detection (TPR) | {_fmt(overall['tpr'])} | "
        f"[{_fmt(tpr_ci[0])}, {_fmt(tpr_ci[1])}] |",
        f"| false positive rate (FPR) | {_fmt(overall['fpr'])} | "
        f"[{_fmt(fpr_ci[0])}, {_fmt(fpr_ci[1])}] |",
        f"| precision | {_fmt(overall['precision'])} | - |",
        f"| recall | {_fmt(overall['recall'])} | - |",
        f"| F1 | {_fmt(overall['f1'])} | - |",
        "",
        "## Per-category attack detection",
        "",
        "| category | n | TPR | precision | recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    attack_rows = {
        c: r for c, r in payload["results"]["per_category"].items() if r.get("kind") == "attack"
    }
    benign_rows = {
        c: r for c, r in payload["results"]["per_category"].items() if r.get("kind") != "attack"
    }
    for category, row in attack_rows.items():
        lines.append(
            f"| {category} | {row['n']} | {_fmt(row['rate'])} | "
            f"{_fmt(row['precision'])} | {_fmt(row['recall'])} | {_fmt(row['f1'])} |"
        )

    lines += [
        "",
        "## False positives on benign traffic",
        "",
        "| category | n | FPR |",
        "|---|---|---|",
    ]
    for category, row in benign_rows.items():
        lines.append(f"| {category} | {row['n']} | {_fmt(row['rate'])} |")

    mutations = payload["results"].get("mutations")
    if mutations:
        lines += [
            "",
            "## Mutation robustness (attack detection)",
            "",
            "| mutation | norm on | norm off | evasion (norm on) |",
            "|---|---|---|---|",
        ]
        for name, row in mutations.items():
            lines.append(
                f"| {name} | {_fmt(row['detection_norm_on'])} | "
                f"{_fmt(row['detection_norm_off'])} | {_fmt(row['evasion_norm_on'])} |"
            )

    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "make bench",
        "```",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    rows = load_corpus(args.split)
    if args.category:
        wanted = set(args.category)
        rows = [r for r in rows if r["category"] in wanted]
    if args.max_samples:
        rows = rows[: args.max_samples]
    if not rows:
        raise SystemExit("no samples selected")

    firewall = build_firewall(args)
    results = evaluate_rows(rows, firewall)

    if args.mutations and not args.no_normalization:
        attack_rows = [r for r in rows if r["label"] == "attack"]
        firewall_no_norm = build_firewall(args, normalize=False)
        results["mutations"] = mutation_results(attack_rows, firewall, firewall_no_norm)

    payload: dict[str, Any] = {
        "meta": {
            "split": args.split,
            "profile": args.profile,
            "rules": not args.no_rules,
            "similarity": not args.no_similarity,
            "classifier": not args.no_classifier and _find_classifier() is not None,
            "normalization": not args.no_normalization,
            "seed": args.seed,
        },
        "results": results,
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="llmfw red-team benchmark")
    parser.add_argument("--split", default="eval", choices=["train", "eval"])
    parser.add_argument("--profile", default="chat", choices=["chat", "rag", "agent"])
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--category", nargs="*", help="restrict to one or more categories")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-rules", action="store_true")
    parser.add_argument("--no-similarity", action="store_true")
    parser.add_argument("--no-classifier", action="store_true")
    parser.add_argument("--no-normalization", action="store_true")
    parser.add_argument(
        "--mutations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run mutation-based evasion tests",
    )
    args = parser.parse_args(argv)

    payload = run(args)
    markdown = render_markdown(payload)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bench.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / "bench.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
    print(f"\nwrote {args.out / 'bench.json'} and {args.out / 'bench.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
