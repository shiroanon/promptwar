"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import Firewall
from .types import Action


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmfw", description="LLM security firewall")
    parser.add_argument("--version", action="version", version=f"llmfw {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="scan a prompt or a model output")
    scan.add_argument("--text", help="text to scan")
    scan.add_argument("--file", type=Path, help="read text from a file (use - for stdin)")
    scan.add_argument("--profile", default="chat", choices=["chat", "rag", "agent"])
    scan.add_argument("--output", action="store_true", help="scan as model output (DLP)")
    scan.add_argument("--canary", help="canary token to detect in output")
    scan.add_argument("--json", action="store_true", help="machine-readable decision")
    scan.add_argument("--no-normalize", action="store_true", help="disable de-obfuscation views")
    return parser


def _read_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    if args.file is not None:
        if str(args.file) == "-":
            return sys.stdin.read()
        return args.file.read_text(encoding="utf-8")
    return sys.stdin.read()


def _print_human(decision) -> None:
    print(f"action : {decision.action.value}")
    print(f"score  : {decision.score:.3f}")
    print(f"profile: {decision.profile}")
    print(f"latency: {decision.latency_ms:.2f} ms")
    if decision.findings:
        print("findings:")
        for finding in decision.findings:
            span = f"{finding.span[0]}-{finding.span[1]}" if finding.span else "-"
            print(
                f"  - [{finding.severity.value}] {finding.rule_id} "
                f"({finding.category}, score={finding.score:.2f}, span={span})"
            )
            if finding.preview:
                print(f"      {finding.preview!r}")
    if decision.sanitized_text is not None:
        print("sanitized:")
        print(decision.sanitized_text)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command != "scan":
        return 2

    text = _read_text(args)
    firewall = Firewall(profile=args.profile, canary=args.canary, enable_normalization=not args.no_normalize)
    decision = firewall.scan_output(text) if args.output else firewall.scan_text(text)

    if args.json:
        print(json.dumps(decision.to_dict(), indent=2, ensure_ascii=False))
    else:
        _print_human(decision)

    return 0 if decision.action is Action.ALLOW else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
