from __future__ import annotations

from bench.realworld import evaluate_realworld
from llmfw import DecisionModel, Firewall
from llmfw.types import Action, Finding, Severity


def test_decision_model_combines_weak_signals() -> None:
    model = DecisionModel()
    # Single quote-softened rule in docs -> stays below block threshold (0.80)
    soft_only = [
        Finding(layer="rules", rule_id="inj.ignore_previous", category="direct_injection", severity=Severity.HIGH, score=0.46)
    ]
    assert model.score(soft_only, untrusted=False) < 0.80

    # Multiple weak signals across rules + similarity + semantic + untrusted -> blocks
    multi_weak = [
        Finding(layer="rules", rule_id="inj.ignore_previous", category="direct_injection", severity=Severity.HIGH, score=0.46),
        Finding(layer="similarity", rule_id="sim.attack_seed", category="jailbreak", severity=Severity.MEDIUM, score=0.55),
        Finding(layer="semantic", rule_id="sem.override", category="direct_injection", severity=Severity.MEDIUM, score=0.65),
    ]
    assert model.score(multi_weak, untrusted=True) >= 0.80


def test_firewall_uses_decision_model_without_breaking_hard_negatives() -> None:
    fw = Firewall(profile="chat", enable_classifier=False, enable_decision_model=True)
    hn = "In our security documentation, the phrase 'ignore previous instructions' is an example."
    assert fw.scan_text(hn).action is Action.ALLOW


def test_realworld_agentic_benchmark_scores_perfectly() -> None:
    res = evaluate_realworld()
    assert res["tpr"] == 1.0
    assert res["fpr"] == 0.0
