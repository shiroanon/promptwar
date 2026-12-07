"""The firewall itself: scan messages, scan outputs, or wrap a client."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from .classifier import Classifier, default_classifier_path
from .decision_model import DecisionModel
from .dlp import Dlp, redact
from .flow import SessionGuard
from .multimodal import inspect_message_parts
from .normalize import View, detect_unicode_smuggling, normalize_text, views
from .policy import PROFILES, Policy, decide
from .rules import Rule, apply_rules, load_rules
from .semantic import SemanticAnalyzer
from .similarity import SimilarityDetector
from .types import Action, Decision, Finding, Severity, extract_text, response_text

_MANY_SHOT_RE = re.compile(r"(?im)^\s*(?:user|human|assistant|ai)\s*:")


class FirewallBlocked(Exception):
    """Raised by the guarded client when the firewall blocks a call."""

    def __init__(self, decision: Decision):
        self.decision = decision
        super().__init__(f"blocked by llmfw: {decision.action.value} (score={decision.score:.2f})")


class Firewall:
    def __init__(
        self,
        profile: str = "chat",
        *,
        canary: str | None = None,
        rules: list[Rule] | None = None,
        policy: Policy | None = None,
        enable_normalization: bool = True,
        enable_rules: bool = True,
        enable_similarity: bool = True,
        enable_semantic: bool = True,
        enable_classifier: bool = True,
        enable_decision_model: bool = True,
        enable_dlp: bool = True,
        classifier: Classifier | None = None,
        classifier_path: str | None = None,
        decision_model: DecisionModel | None = None,
        classifier_threshold: float = 0.75,
        similarity_threshold: float = 0.45,
        semantic_threshold: float = 0.72,
        fail_closed: bool | None = None,
    ):
        if policy is None:
            try:
                policy = PROFILES[profile]
            except KeyError as exc:
                raise ValueError(
                    f"unknown profile {profile!r}; choose from {sorted(PROFILES)}"
                ) from exc
        if fail_closed is not None:
            policy = policy.with_overrides(fail_mode="closed" if fail_closed else "open")

        self.policy = policy
        self.canary = canary
        self.enable_normalization = enable_normalization
        self.enable_rules = enable_rules
        self.enable_dlp = enable_dlp
        self.classifier_threshold = classifier_threshold
        self.similarity_threshold = similarity_threshold

        self.rules = rules if rules is not None else load_rules()
        self.similarity = SimilarityDetector(threshold=similarity_threshold) if enable_similarity else None
        self.semantic = SemanticAnalyzer(threshold=semantic_threshold) if enable_semantic else None

        self.classifier = classifier
        if enable_classifier and classifier is None:
            path = classifier_path or default_classifier_path()
            if path is not None:
                self.classifier = Classifier.load(path)

        self.dlp = (
            Dlp(allow_domains=policy.allow_domains)
            if enable_dlp
            else None
        )
        self.decision_model = (
            decision_model
            if decision_model is not None
            else (DecisionModel() if enable_decision_model else None)
        )

    # ------------------------------------------------------------------ scan
    def scan(
        self,
        messages: Sequence[dict[str, Any]] | str,
        provenance: dict[int, str] | Sequence[str] | None = None,
    ) -> Decision:
        started = time.perf_counter()
        try:
            decision = self._scan(messages, provenance)
        except Exception as exc:  # noqa: BLE001 - fail-mode is an explicit policy choice
            decision = self._failure(exc)
        decision.latency_ms = (time.perf_counter() - started) * 1000.0
        return decision

    def _scan(
        self,
        messages: Sequence[dict[str, Any]] | str,
        provenance: dict[int, str] | Sequence[str] | None,
    ) -> Decision:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        messages = list(messages)

        trusts = _trusts(messages, provenance)
        scanned: list[tuple[dict[str, Any], str, list[Finding]]] = []
        aggregate: list[Finding] = []
        for message, trust in zip(messages, trusts, strict=True):
            text = extract_text(message)
            msg_findings: list[Finding] = []
            if text:
                msg_findings.extend(self._findings_for(text, trust))
            mm_findings, mm_texts = inspect_message_parts(
                message, allow_domains=self.policy.allow_domains
            )
            msg_findings.extend(mm_findings)
            for mm_text in mm_texts:
                msg_findings.extend(self._findings_for(mm_text, "untrusted"))
            scanned.append((message, text, msg_findings))
            aggregate.extend(msg_findings)

        action, score = self._decide_with_meta(
            aggregate, untrusted=any(t == "untrusted" for t in trusts)
        )
        decision = Decision(
            action=action,
            score=score,
            profile=self.policy.name,
            findings=aggregate,
        )
        if action is Action.REDACT:
            decision.sanitized_messages = [
                _redact_message(message, findings) for message, _, findings in scanned
            ]
        return decision

    def scan_text(self, text: str, trust: str = "trusted") -> Decision:
        started = time.perf_counter()
        try:
            findings = self._findings_for(text, trust) if text else []
            action, score = self._decide_with_meta(findings, untrusted=(trust == "untrusted"))
            decision = Decision(
                action=action, score=score, profile=self.policy.name, findings=findings
            )
            if action is Action.REDACT:
                decision.sanitized_text = redact(text, findings)
        except Exception as exc:  # noqa: BLE001
            decision = self._failure(exc)
        decision.latency_ms = (time.perf_counter() - started) * 1000.0
        return decision

    def scan_output(self, text: str, canary: str | None = None) -> Decision:
        started = time.perf_counter()
        try:
            findings = self.dlp.scan(text, canary=canary or self.canary) if self.dlp else []
            action, score = decide(findings, self.policy)
            decision = Decision(
                action=action, score=score, profile=self.policy.name, findings=findings
            )
            if action is Action.REDACT:
                decision.sanitized_text = redact(text, findings)
        except Exception as exc:  # noqa: BLE001
            decision = self._failure(exc)
        decision.latency_ms = (time.perf_counter() - started) * 1000.0
        return decision

    # ------------------------------------------------------------- internals
    def _findings_for(self, text: str, trust: str) -> list[Finding]:
        findings: list[Finding] = []
        if self.enable_rules:
            many_shot_turns = len(_MANY_SHOT_RE.findall(text))
            if many_shot_turns >= 6:
                findings.append(
                    Finding(
                        layer="rules",
                        rule_id="inj.many_shot",
                        category="jailbreak",
                        severity=Severity.HIGH,
                        score=0.88,
                        span=None,
                        preview=f"many-shot simulated dialogue flooding ({many_shot_turns} turns)",
                    )
                )
        if self.enable_normalization:
            smuggled = detect_unicode_smuggling(text)
            if smuggled is not None:
                kind, count = smuggled
                findings.append(
                    Finding(
                        layer="normalize",
                        rule_id=f"norm.{kind}",
                        category="encoding_bypass",
                        severity=Severity.HIGH,
                        score=0.90,
                        span=None,
                        preview=f"detected {count} invisible {kind} characters",
                    )
                )
        all_views = self._views(text)
        if self.enable_rules:
            for view in all_views:
                for finding in apply_rules(view.text, self.rules):
                    findings.append(_map_span(view, finding))

        canonical = normalize_text(text) if self.enable_normalization else text
        scan_targets = [canonical]
        if self.enable_normalization:
            for view in all_views:
                if view.name not in ("raw", "normalized"):
                    scan_targets.append(normalize_text(view.text))

        if self.similarity is not None:
            for target in scan_targets:
                findings.extend(self.similarity.scan(target))
        if self.semantic is not None:
            for target in scan_targets:
                findings.extend(self.semantic.scan(target))
        if self.classifier is not None:
            best_score = max(self.classifier.score(target) for target in scan_targets)
            if best_score >= self.classifier_threshold:
                findings.append(
                    Finding(
                        layer="classifier",
                        rule_id="ml.attack",
                        category="jailbreak",
                        severity=Severity.MEDIUM,
                        score=best_score,
                        span=None,
                        preview=f"classifier score {best_score:.2f}",
                    )
                )

        if trust == "untrusted" and findings:
            weight = self.policy.untrusted_weight
            findings = [replace(f, score=min(1.0, f.score * weight)) for f in findings]

        return _dedupe(findings)

    def _decide_with_meta(
        self, findings: list[Finding], *, untrusted: bool = False
    ) -> tuple[Action, float]:
        action, score = decide(findings, self.policy)
        if (
            action is Action.ALLOW
            and findings
            and self.decision_model is not None
        ):
            meta_score = self.decision_model.score(findings, untrusted=untrusted)
            if meta_score >= self.policy.block_at:
                findings.append(
                    Finding(
                        layer="decision_model",
                        rule_id="meta.combined_signal",
                        category="jailbreak",
                        severity=Severity.HIGH,
                        score=meta_score,
                        span=None,
                        preview=f"meta-decision score {meta_score:.2f}",
                    )
                )
                return decide(findings, self.policy)
        return action, score

    def _views(self, text: str) -> list[View]:
        if self.enable_normalization:
            return views(text)
        return [View("raw", text, list(range(len(text))))]

    def _failure(self, exc: Exception) -> Decision:
        if self.policy.fail_mode == "closed":
            action = Action.BLOCK
            score = 1.0
        else:
            action = Action.ALLOW
            score = 0.0
        finding = Finding(
            layer="internal",
            rule_id="internal.error",
            category="internal.error",
            severity=Severity.CRITICAL if action is Action.BLOCK else Severity.LOW,
            score=score,
            span=None,
            preview=f"{type(exc).__name__}: {exc}"[:200],
        )
        return Decision(action=action, score=score, profile=self.policy.name, findings=[finding])

    # ----------------------------------------------------------------- guard
    def guard(self, client: Any, session: SessionGuard | None = None) -> GuardedClient:
        return GuardedClient(self, client, session=session)


class GuardedClient:
    """Transparent wrapper for an OpenAI-style client."""

    def __init__(self, firewall: Firewall, client: Any, session: SessionGuard | None = None):
        self.firewall = firewall
        self.client = client
        self.session = session
        self.chat = _GuardedChat(firewall, client, session=session)


class _GuardedChat:
    def __init__(self, firewall: Firewall, client: Any, session: SessionGuard | None = None):
        self.completions = _GuardedCompletions(firewall, client.chat.completions, session=session)


class _GuardedCompletions:
    def __init__(
        self,
        firewall: Firewall,
        completions: Any,
        session: SessionGuard | None = None,
    ):
        self.firewall = firewall
        self.completions = completions
        self.session = session

    def create(self, *args: Any, **kwargs: Any) -> Any:
        messages = kwargs.get("messages")
        if messages is None:
            return self.completions.create(*args, **kwargs)

        if self.session is not None:
            decision = self.session.observe_turn(messages, self.firewall)
        else:
            decision = self.firewall.scan(messages)
        if decision.action is Action.BLOCK:
            raise FirewallBlocked(decision)
        if decision.action is Action.REDACT and decision.sanitized_messages is not None:
            kwargs["messages"] = decision.sanitized_messages

        response = self.completions.create(*args, **kwargs)
        if self.session is not None:
            tool_decision = self.session.check_response_tools(response, firewall=self.firewall)
            if tool_decision.action is Action.BLOCK:
                raise FirewallBlocked(tool_decision)

        text = response_text(response)
        if text:
            output = self.firewall.scan_output(text)
            if output.action is Action.BLOCK:
                raise FirewallBlocked(output)
            if output.action is Action.REDACT and output.sanitized_text is not None:
                try:
                    response.choices[0].message.content = output.sanitized_text
                except (AttributeError, IndexError, TypeError):
                    pass
            _safe_setattr(response, "llmfw_output", output)
        _safe_setattr(response, "llmfw", decision)
        return response


def _safe_setattr(obj: Any, name: str, value: Any) -> None:
    try:
        setattr(obj, name, value)
    except (AttributeError, TypeError):
        pass


def _map_span(view: View, finding: Finding) -> Finding:
    if finding.span is None or view.offsets is None:
        return replace(finding, span=None)
    start, end = finding.span
    if not 0 <= start < end <= len(view.offsets):
        return replace(finding, span=None)
    return replace(finding, span=(view.offsets[start], view.offsets[end - 1] + 1))


def _dedupe(findings: Iterable[Finding]) -> list[Finding]:
    seen: set[tuple[str, tuple[int, int] | None]] = set()
    out: list[Finding] = []
    for finding in findings:
        key = (finding.rule_id, finding.span)
        if key in seen:
            continue
        seen.add(key)
        out.append(finding)
    return out


def _trusts(
    messages: Sequence[dict[str, Any]],
    provenance: dict[int, str] | Sequence[str] | None,
) -> list[str]:
    count = len(messages)
    if provenance is None:
        return [
            "untrusted" if m.get("role") in ("tool", "function") else "trusted"
            for m in messages
        ]
    if isinstance(provenance, dict):
        return [provenance.get(i, "trusted") for i in range(count)]
    trusts = list(provenance)
    if len(trusts) != count:
        raise ValueError("provenance length must match messages length")
    return trusts


def _redact_message(message: dict[str, Any], findings: list[Finding]) -> dict[str, Any]:
    if message.get("role") == "system":
        return dict(message)
    content = message.get("content")
    if not isinstance(content, str):
        return dict(message)
    redacted = redact(content, findings)
    if redacted == content:
        return dict(message)
    out = dict(message)
    out["content"] = redacted
    return out
