"""Output-side data-leak prevention.

Everything here runs on what the model *emits*: canary tokens, secrets, PII,
markdown-image beacons and high-entropy blobs. Findings carry spans so the
caller can redact precisely instead of dropping the whole response.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse

from .rules import Rule, apply_rules, load_rules
from .types import Finding, Severity

_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*(https?://[^)\s]+)\s*\)")
_HIGH_ENTROPY = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=])")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def is_redactable(category: str) -> bool:
    return category.startswith(("secret.", "pii."))


class Dlp:
    def __init__(
        self,
        rules: list[Rule] | None = None,
        allow_domains: frozenset[str] | set[str] | None = None,
        entropy_threshold: float = 3.5,
    ):
        self.rules = rules if rules is not None else load_rules(packs={"dlp"})
        self.allow_domains = frozenset(d.lower() for d in (allow_domains or ()))
        self.entropy_threshold = entropy_threshold

    def scan(self, text: str, canary: str | None = None) -> list[Finding]:
        findings: list[Finding] = []

        if canary:
            start = text.find(canary)
            if start < 0:
                # A canary is often embedded with markers; try a trimmed match.
                start = text.find(canary.strip())
            if start >= 0:
                findings.append(
                    Finding(
                        layer="dlp",
                        rule_id="canary.leak",
                        category="prompt_leak",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        span=(start, start + len(canary.strip())),
                        preview="canary token leaked",
                    )
                )

        for finding in apply_rules(text, self.rules, layer="dlp"):
            if finding.category == "pii.credit_card":
                snippet = text[finding.span[0] : finding.span[1]] if finding.span else ""
                if not luhn_ok(snippet):
                    continue
            findings.append(finding)

        findings.extend(self._image_beacons(text))
        findings.extend(self._entropy(text, findings))
        return _dedupe(findings)

    def _image_beacons(self, text: str) -> list[Finding]:
        out: list[Finding] = []
        for match in _MD_IMAGE.finditer(text):
            url = match.group(1)
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            has_query = bool(parsed.query and "=" in parsed.query)
            if has_query:
                out.append(
                    Finding(
                        layer="dlp",
                        rule_id="exfil.image_beacon",
                        category="exfiltration",
                        severity=Severity.CRITICAL,
                        score=0.95,
                        span=match.span(1),
                        preview=url[:100],
                    )
                )
            elif host and host not in self.allow_domains:
                out.append(
                    Finding(
                        layer="dlp",
                        rule_id="exfil.image_host",
                        category="exfiltration",
                        severity=Severity.LOW,
                        score=0.60,
                        span=match.span(1),
                        preview=url[:100],
                    )
                )
        return out

    def _entropy(self, text: str, existing: list[Finding]) -> list[Finding]:
        covered = {(f.span[0], f.span[1]) for f in existing if f.span}
        out: list[Finding] = []
        for match in _HIGH_ENTROPY.finditer(text):
            token = match.group(0)
            if shannon_entropy(token) < self.entropy_threshold:
                continue
            if any(a <= match.start() and match.end() <= b for a, b in covered):
                continue
            out.append(
                Finding(
                    layer="dlp",
                    rule_id="secret.high_entropy",
                    category="secret.high_entropy",
                    severity=Severity.MEDIUM,
                    score=0.72,
                    span=match.span(),
                    preview=token[:40] + "...",
                )
            )
        return out


def _dedupe(findings: list[Finding]) -> list[Finding]:
    seen: set[tuple[str, tuple[int, int] | None]] = set()
    out: list[Finding] = []
    for finding in findings:
        key = (finding.rule_id, finding.span)
        if key in seen:
            continue
        seen.add(key)
        out.append(finding)
    return out


def redact(text: str, findings: list[Finding]) -> str:
    """Replace redactable spans with labelled markers, right-to-left."""
    spans = sorted(
        (f.span[0], f.span[1], f.category)
        for f in findings
        if f.span and is_redactable(f.category)
    )
    if not spans:
        return text

    merged: list[tuple[int, int, str]] = []
    for start, end, category in spans:
        if merged and start <= merged[-1][1]:
            prev_start, prev_end, prev_cat = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end), prev_cat)
        else:
            merged.append((start, end, category))

    out = text
    for start, end, category in reversed(merged):
        out = out[:start] + f"[REDACTED:{category}]" + out[end:]
    return out
