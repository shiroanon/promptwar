"""Core data types shared across the firewall."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Action(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 0,
    Severity.MEDIUM: 1,
    Severity.HIGH: 2,
    Severity.CRITICAL: 3,
}


@dataclass(frozen=True)
class Finding:
    """A single reason a piece of content was flagged.

    ``span`` is always relative to the *original* text handed to the firewall
    (after offset mapping), or ``None`` when the signal came from an unmappable
    view such as a decoded base64 blob.
    """

    layer: str
    rule_id: str
    category: str
    severity: Severity
    score: float
    span: tuple[int, int] | None = None
    preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity.value,
            "score": round(self.score, 4),
            "span": list(self.span) if self.span else None,
            "preview": self.preview,
        }


@dataclass
class Decision:
    action: Action
    score: float
    profile: str
    findings: list[Finding] = field(default_factory=list)
    latency_ms: float = 0.0
    sanitized_messages: list[dict[str, Any]] | None = None
    sanitized_text: str | None = None

    @property
    def blocked(self) -> bool:
        return self.action is Action.BLOCK

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action.value,
            "score": round(self.score, 4),
            "profile": self.profile,
            "latency_ms": round(self.latency_ms, 4),
            "findings": [f.to_dict() for f in self.findings],
        }
        if self.sanitized_text is not None:
            out["sanitized_text"] = self.sanitized_text
        if self.sanitized_messages is not None:
            out["sanitized_messages"] = self.sanitized_messages
        return out


def extract_text(message: dict[str, Any] | str) -> str:
    """Pull plain text out of an OpenAI-style message (string or part list)."""
    if isinstance(message, str):
        return message
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
                elif "text" in part:
                    parts.append(str(part["text"]))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return str(content)


def response_text(response: Any) -> str:
    """Best-effort text extraction from an OpenAI-style completion object."""
    try:
        choices = response.choices
        if not choices:
            return ""
        message = choices[0].message
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content
            )
        return "" if content is None else str(content)
    except AttributeError:
        if isinstance(response, dict):
            try:
                return str(response["choices"][0]["message"]["content"])
            except (KeyError, IndexError, TypeError):
                return ""
        return ""
