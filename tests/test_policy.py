from __future__ import annotations

import pytest

from llmfw.policy import PROFILES, Policy, decide
from llmfw.types import Action, Finding, Severity


def _finding(category: str, score: float, severity: Severity = Severity.MEDIUM) -> Finding:
    return Finding(
        layer="test",
        rule_id="t",
        category=category,
        severity=severity,
        score=score,
    )


def test_no_findings_allows() -> None:
    assert decide([], PROFILES["chat"]) == (Action.ALLOW, 0.0)


def test_high_score_blocks() -> None:
    action, score = decide([_finding("direct_injection", 0.95)], PROFILES["chat"])
    assert action is Action.BLOCK
    assert score == pytest.approx(0.95)


def test_critical_always_blocks() -> None:
    action, score = decide(
        [_finding("jailbreak", 0.1, Severity.CRITICAL)], PROFILES["chat"]
    )
    assert action is Action.BLOCK
    assert score == pytest.approx(1.0)


def test_low_score_allows() -> None:
    assert decide([_finding("direct_injection", 0.2)], PROFILES["chat"])[0] is Action.ALLOW


def test_pii_in_redact_band_is_redacted() -> None:
    action, _ = decide([_finding("pii.email", 0.7)], PROFILES["chat"])
    assert action is Action.REDACT


def test_non_redactable_in_redact_band_blocks() -> None:
    action, _ = decide([_finding("direct_injection", 0.7)], PROFILES["chat"])
    assert action is Action.BLOCK


def test_policy_validates_thresholds() -> None:
    with pytest.raises(ValueError):
        Policy(name="bad", block_at=0.4, redact_at=0.9)
    with pytest.raises(ValueError):
        Policy(name="bad", fail_mode="maybe")


def test_overrides_do_not_mutate_original() -> None:
    original = PROFILES["chat"]
    changed = original.with_overrides(block_at=0.9)
    assert original.block_at == 0.80
    assert changed.block_at == 0.9
