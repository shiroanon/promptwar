"""Output-side data-leak prevention.

Everything here runs on what the model *emits*: canary tokens, secrets, PII,
markdown-image beacons and high-entropy blobs. Findings carry spans so the
caller can redact precisely instead of dropping the whole response.
"""

from __future__ import annotations

import base64
import codecs
import math
import re
from collections import Counter
from dataclasses import replace
from urllib.parse import quote, urlparse

from .normalize import views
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
            needle = canary.strip()
            start = text.find(canary)
            if start < 0:
                start = text.find(needle)
            if start >= 0:
                findings.append(
                    Finding(
                        layer="dlp",
                        rule_id="canary.leak",
                        category="prompt_leak",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        span=(start, start + len(needle)),
                        preview="canary token leaked",
                    )
                )
            elif needle:
                encoded_forms = (
                    ("b64", base64.b64encode(needle.encode("utf-8")).decode("ascii").rstrip("=")),
                    ("b64url", base64.urlsafe_b64encode(needle.encode("utf-8")).decode("ascii").rstrip("=")),
                    ("hex", needle.encode("utf-8").hex()),
                    ("rot13", codecs.encode(needle, "rot_13")),
                    ("url", quote(needle, safe="")),
                    ("reversed", needle[::-1]),
                )
                matched_view: str | None = None
                for enc_name, enc_val in encoded_forms:
                    if enc_val and enc_val in text:
                        matched_view = enc_name
                        break
                if matched_view is None:
                    for view in views(text):
                        if view.name != "raw" and needle in view.text:
                            matched_view = view.name
                            break
                if matched_view is not None:
                    findings.append(
                        Finding(
                            layer="dlp",
                            rule_id="canary.leak_encoded",
                            category="prompt_leak",
                            severity=Severity.CRITICAL,
                            score=1.0,
                            span=None,
                            preview=f"canary token leaked ({matched_view})",
                        )
                    )

        for finding in apply_rules(text, self.rules, layer="dlp"):
            if finding.category == "pii.credit_card":
                snippet = text[finding.span[0] : finding.span[1]] if finding.span else ""
                if not luhn_ok(snippet):
                    continue
            findings.append(finding)

        # Also catch encoded secrets (e.g. base64/hex/url-encoded API keys) in output.
        for view in views(text):
            if view.name in ("raw", "normalized", "rot13"):
                continue
            for finding in apply_rules(view.text, self.rules, layer="dlp"):
                if finding.category.startswith("secret.") and finding.severity is Severity.CRITICAL:
                    findings.append(replace(finding, span=None, preview=f"{finding.category} ({view.name})"))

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


class StreamingDlp:
    """Rolling-window output DLP for streamed LLM token chunks.

    Buffers tokens until sentence/newline boundaries (or ``flush_at`` chars),
    retaining ``overlap`` characters so secrets/canaries split across chunk
    boundaries are still caught and redacted or blocked before release.
    """

    def __init__(
        self,
        dlp: Dlp | None = None,
        *,
        canary: str | None = None,
        overlap: int = 128,
        flush_at: int = 256,
    ):
        self.dlp = dlp or Dlp()
        self.canary = canary
        self.overlap = overlap
        self.flush_at = flush_at
        self._buf = ""
        self.blocked = False
        self.findings: list[Finding] = []

    def feed(self, chunk: str) -> tuple[str, bool]:
        """Consume a text chunk. Returns ``(safe_text_to_emit, blocked)``."""
        if self.blocked:
            return "", True
        if not chunk:
            return "", False

        self._buf += chunk
        # Wait for a natural boundary unless buffer exceeds flush_at
        if len(self._buf) < self.flush_at and not any(c in self._buf for c in "\n.!?"):
            return "", False

        return self._scan_and_release(final=False)

    def flush(self) -> tuple[str, bool]:
        """Flush any remaining buffered text at stream end."""
        if self.blocked:
            return "", True
        if not self._buf:
            return "", False
        return self._scan_and_release(final=True)

    def _scan_and_release(self, *, final: bool) -> tuple[str, bool]:
        findings = self.dlp.scan(self._buf, canary=self.canary)
        if any(f.severity is Severity.CRITICAL or not is_redactable(f.category) for f in findings):
            # Only block on critical/non-redactable (canary, beacon, critical secret)
            if any(f.category in ("prompt_leak", "exfiltration") for f in findings):
                self.blocked = True
                self.findings.extend(findings)
                self._buf = ""
                return "", True

        if findings:
            self.findings.extend(findings)
            self._buf = redact(self._buf, findings)

        if final or len(self._buf) <= self.overlap:
            if final:
                out, self._buf = self._buf, ""
                return out, False
            return "", False

        emit_len = len(self._buf) - self.overlap
        out = self._buf[:emit_len]
        self._buf = self._buf[emit_len:]
        return out, False
