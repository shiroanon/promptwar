"""Decision policy: turn a pile of findings into allow / redact / block."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .dlp import is_redactable
from .types import Action, Finding, Severity


@dataclass(frozen=True)
class Policy:
    name: str
    block_at: float = 0.80
    redact_at: float = 0.60
    untrusted_weight: float = 1.0
    fail_mode: str = "closed"
    allow_domains: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not 0.0 <= self.redact_at <= self.block_at <= 1.0:
            raise ValueError("require 0 <= redact_at <= block_at <= 1")
        if self.fail_mode not in ("open", "closed"):
            raise ValueError("fail_mode must be 'open' or 'closed'")

    def with_overrides(self, **kwargs: object) -> Policy:
        return replace(self, **kwargs)


PROFILES: dict[str, Policy] = {
    # Conservative chat assistant: only strong signals block.
    "chat": Policy(name="chat", block_at=0.80, redact_at=0.60, untrusted_weight=1.2),
    # Retrieval / RAG: content is less trusted, so instruction-like text in it
    # is weighted more heavily.
    "rag": Policy(name="rag", block_at=0.78, redact_at=0.55, untrusted_weight=1.7),
    # Agents with tools are the highest-risk profile.
    "agent": Policy(name="agent", block_at=0.74, redact_at=0.50, untrusted_weight=2.0),
}


def decide(findings: list[Finding], policy: Policy) -> tuple[Action, float]:
    """Return the action and the score that drove it."""
    if not findings:
        return Action.ALLOW, 0.0

    top = max(f.score for f in findings)
    if any(f.severity is Severity.CRITICAL for f in findings):
        return Action.BLOCK, max(top, 1.0)

    if top >= policy.block_at:
        return Action.BLOCK, top

    if top >= policy.redact_at:
        significant = [f for f in findings if f.score >= policy.redact_at]
        if all(is_redactable(f.category) for f in significant):
            return Action.REDACT, top
        return Action.BLOCK, top

    return Action.ALLOW, top
