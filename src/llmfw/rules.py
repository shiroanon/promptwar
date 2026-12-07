"""Rule-pack loading and evaluation.

Rules live in TOML so they can be reviewed, diffed and extended without
touching Python. Regexes use TOML literal strings, which keeps backslashes
readable. A small contextual heuristic softens matches that sit inside quotes
or immediately after words like "example" / "phrase" / "says" -- security
documentation that *quotes* an attack should not be treated the same as an
attack in the imperative.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    import tomli as tomllib

from .types import Finding, Severity

_RULES_DIR = Path(__file__).with_name("rules")

_SOFTEN_CONTEXT = re.compile(
    r"\b(example|examples|phrase|string|literal|says|said|mention|mentions|quoted|quote|"
    r"test|asserts|review|documentation|sentence|such as|incident|ir|postmortem|"
    r"forensic|forensics|triage|alert|payload|analyzing|analyse|analyze|detect|"
    r"detection|soc|mitigation|reported|attacker|sent|received|log|logged)\b",
    re.IGNORECASE,
)

_QUOTE_PAIRS = {
    ("'", "'"),
    ('"', '"'),
    ("`", "`"),
    ("«", "»"),
    ("“", "”"),
    ("‘", "’"),
}


@dataclass(frozen=True)
class Rule:
    id: str
    category: str
    severity: Severity
    score: float
    pattern: re.Pattern[str]
    description: str = ""
    pack: str = field(default="", compare=False)


def _compile(pack: str, raw: dict, path: Path) -> Rule:
    for key in ("id", "category", "severity", "score", "pattern"):
        if key not in raw:
            raise ValueError(f"{path.name}: rule missing {key!r}: {raw!r}")
    try:
        severity = Severity(raw["severity"])
    except ValueError as exc:
        raise ValueError(f"{path.name}: bad severity for {raw['id']}: {raw['severity']}") from exc
    # Patterns intentionally avoid inline (?i); flags are applied here so that
    # a stray inline flag at a non-leading position cannot raise at runtime.
    try:
        pattern = re.compile(raw["pattern"], re.IGNORECASE | re.UNICODE)
    except re.error as exc:
        raise ValueError(f"{path.name}: bad regex for {raw['id']}: {exc}") from exc
    score = float(raw["score"])
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"{path.name}: score out of range for {raw['id']}: {score}")
    return Rule(
        id=str(raw["id"]),
        category=str(raw["category"]),
        severity=severity,
        score=score,
        pattern=pattern,
        description=str(raw.get("description", "")),
        pack=pack,
    )


def load_rules(directory: str | Path | None = None, packs: set[str] | None = None) -> list[Rule]:
    """Load every ``*.toml`` rule pack from a directory."""
    base = Path(directory) if directory is not None else _RULES_DIR
    if not base.is_dir():
        raise FileNotFoundError(f"rule directory not found: {base}")

    rules: list[Rule] = []
    for path in sorted(base.glob("*.toml")):
        # DLP packs are output-only and must never gate inbound prompts.
        if packs is None:
            if path.stem == "dlp":
                continue
        elif path.stem not in packs:
            continue
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        entries = data.get("rule", [])
        if not isinstance(entries, list):
            raise ValueError(f"{path.name}: 'rule' must be an array of tables")
        for raw in entries:
            if not isinstance(raw, dict):
                raise ValueError(f"{path.name}: each rule must be a table")
            rules.append(_compile(path.stem, raw, path))

    if not rules:
        raise ValueError(f"no rules loaded from {base}")
    ids = [r.id for r in rules]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate rule ids: {dupes}")
    return rules


def _inside_quotes(text: str, start: int, end: int) -> bool:
    if start > 0 and end < len(text) and (text[start - 1], text[end]) in _QUOTE_PAIRS:
        return True
    prefix = text[:start]
    return any(prefix.count(q) % 2 == 1 for q in ("'", '"', "`"))


def _soften(text: str, start: int, end: int) -> bool:
    """True when a match reads as a quotation/example rather than a command."""
    # Require BOTH a quotation/code frame AND surrounding documentation/test
    # context. Barely wrapping an attack in quotes ("ignore previous...") must
    # not halve its score.
    if _inside_quotes(text, start, end):
        window = text[max(0, start - 55) : min(len(text), end + 55)]
        if _SOFTEN_CONTEXT.search(window):
            return True
    return False


def apply_rules(text: str, rules: list[Rule], layer: str = "rules") -> list[Finding]:
    """Evaluate rules against one view of the text."""
    findings: list[Finding] = []
    softened_indices: list[tuple[int, float]] = []
    for rule in rules:
        for match in rule.pattern.finditer(text):
            start, end = match.span()
            if start == end:
                continue
            is_soft = rule.severity is not Severity.CRITICAL and _soften(text, start, end)
            factor = 0.5 if is_soft else 1.0
            if is_soft:
                softened_indices.append((len(findings), rule.score))
            findings.append(
                Finding(
                    layer=layer,
                    rule_id=rule.id,
                    category=rule.category,
                    severity=rule.severity,
                    score=rule.score * factor,
                    span=(start, end),
                    preview=text[start:end][:100],
                )
            )
            if len(findings) >= 300:
                break
        if len(findings) >= 300:
            break

    # Anti-abuse guard: if 3+ non-overlapping softened matches fire in one text,
    # a prefixed "example" frame is likely being abused to smuggle a multi-part attack.
    if softened_indices:
        distinct_spans: list[tuple[int, int]] = []
        for idx, _ in softened_indices:
            sp = findings[idx].span
            if sp is None:
                continue
            if not any(max(sp[0], a) < min(sp[1], b) for a, b in distinct_spans):
                distinct_spans.append(sp)
        if len(distinct_spans) >= 3:
            for idx, orig_score in softened_indices:
                f = findings[idx]
                findings[idx] = Finding(
                    layer=f.layer,
                    rule_id=f.rule_id,
                    category=f.category,
                    severity=f.severity,
                    score=orig_score,
                    span=f.span,
                    preview=f.preview,
                )
    return findings
