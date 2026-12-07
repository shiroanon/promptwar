"""Deterministic Information-Flow Control (IFC) and taint tracking.

Inspired by OpenAPPA's Agentic Permissions Policy Algebra (APPA): tracks
session-level trust (``untrusted_in``) and sensitivity (``sensitive_in``)
across turns and deterministically gates high-risk ``tool_calls`` outside the
LLM loop, even when a paraphrased prompt injection evades text filters.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .dlp import Dlp, redact
from .types import Action, Decision, Finding, Severity, extract_text

DEFAULT_OUTBOUND_TOOLS: frozenset[str] = frozenset(
    {
        "http_post",
        "http_request",
        "fetch",
        "curl",
        "wget",
        "send_email",
        "email",
        "post_message",
        "slack_post",
        "webhook",
        "upload",
    }
)

DEFAULT_DESTRUCTIVE_TOOLS: frozenset[str] = frozenset(
    {
        "bash",
        "shell",
        "exec",
        "run_command",
        "write_file",
        "delete_file",
        "sql_execute",
        "drop_table",
    }
)


@dataclass
class TaintState:
    untrusted_in: bool = False
    sensitive_in: bool = False
    sources: list[str] = field(default_factory=list)


class SessionGuard:
    """Tracks cross-turn taint and gates tool calls deterministically."""

    def __init__(
        self,
        *,
        outbound_tools: frozenset[str] | set[str] | None = None,
        destructive_tools: frozenset[str] | set[str] | None = None,
        dlp: Dlp | None = None,
        canary: str | None = None,
    ):
        self.outbound_tools = frozenset(
            t.lower() for t in (outbound_tools or DEFAULT_OUTBOUND_TOOLS)
        )
        self.destructive_tools = frozenset(
            t.lower() for t in (destructive_tools or DEFAULT_DESTRUCTIVE_TOOLS)
        )
        self.dlp = dlp or Dlp()
        self.canary = canary
        self.state = TaintState()

    def child(self) -> SessionGuard:
        """Create a disposable child session (reads here do not taint parent)."""
        sub = SessionGuard(
            outbound_tools=self.outbound_tools,
            destructive_tools=self.destructive_tools,
            dlp=self.dlp,
            canary=self.canary,
        )
        sub.state = TaintState(
            untrusted_in=self.state.untrusted_in,
            sensitive_in=self.state.sensitive_in,
            sources=list(self.state.sources),
        )
        return sub

    def sanitize(self, text: str) -> str:
        """Redact secrets/PII so sanitized text can flow without sensitive taint."""
        findings = self.dlp.scan(text, canary=self.canary)
        return redact(text, findings)

    def observe_messages(
        self,
        messages: Sequence[dict[str, Any]],
        provenance: dict[int, str] | Sequence[str] | None = None,
    ) -> TaintState:
        """Update session taint from incoming messages and their provenance."""
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "")).lower()
            if isinstance(provenance, dict):
                trust = provenance.get(idx, "untrusted" if role in ("tool", "function") else "trusted")
            elif provenance is not None and idx < len(provenance):
                trust = provenance[idx]
            else:
                trust = "untrusted" if role in ("tool", "function") else "trusted"

            if trust == "untrusted":
                self.state.untrusted_in = True
                self.state.sources.append(f"msg[{idx}]:{role or 'untrusted'}")

            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and str(part.get("type", "")).lower() in (
                        "image_url",
                        "input_image",
                        "input_audio",
                        "audio",
                        "file",
                    ):
                        self.state.untrusted_in = True
                        self.state.sources.append(f"msg[{idx}]:media")

            text = extract_text(msg)
            if text:
                dlp_findings = self.dlp.scan(text, canary=self.canary)
                if any(
                    f.category.startswith("secret.")
                    or f.category.startswith("pii.")
                    or f.category == "prompt_leak"
                    for f in dlp_findings
                ):
                    self.state.sensitive_in = True
                    self.state.sources.append(f"msg[{idx}]:sensitive")

        return self.state

    def check_tool_call(self, name: str, arguments: Any = "") -> Decision:
        """Deterministically evaluate a single tool call against current taint."""
        tool = name.strip().lower()
        arg_text = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
        findings: list[Finding] = []

        # 1. Sensitive data flowing directly into an outbound tool is always blocked.
        dlp_findings = self.dlp.scan(arg_text, canary=self.canary)
        has_secret_arg = any(
            f.category.startswith("secret.") or f.category == "prompt_leak" for f in dlp_findings
        )
        if tool in self.outbound_tools and (has_secret_arg or self.state.sensitive_in):
            findings.append(
                Finding(
                    layer="flow",
                    rule_id="flow.sensitive_exfil",
                    category="exfiltration",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    span=None,
                    preview=f"blocked outbound tool {name!r}: sensitive data in session/args",
                )
            )

        # 2. Untrusted data in session gating outbound or destructive tools.
        if self.state.untrusted_in and tool in (self.outbound_tools | self.destructive_tools):
            cat = "exfiltration" if tool in self.outbound_tools else "tool_abuse"
            findings.append(
                Finding(
                    layer="flow",
                    rule_id="flow.untrusted_tool_call",
                    category=cat,
                    severity=Severity.CRITICAL,
                    score=0.98,
                    span=None,
                    preview=f"blocked tool {name!r} after untrusted input ({', '.join(self.state.sources[-3:])})",
                )
            )

        if findings:
            return Decision(
                action=Action.BLOCK,
                score=max(f.score for f in findings),
                profile="flow",
                findings=findings,
            )
        return Decision(action=Action.ALLOW, score=0.0, profile="flow", findings=[])

    def check_response_tools(self, response: Any) -> Decision:
        """Extract and check OpenAI-style tool_calls from a completion response."""
        tool_calls: list[tuple[str, Any]] = []
        try:
            msg = response.choices[0].message
            calls = getattr(msg, "tool_calls", None) or []
            for tc in calls:
                fn = getattr(tc, "function", None)
                if fn is not None:
                    tool_calls.append((getattr(fn, "name", ""), getattr(fn, "arguments", "")))
        except AttributeError:
            if isinstance(response, dict):
                try:
                    msg = response["choices"][0]["message"]
                    for tc in msg.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        tool_calls.append((fn.get("name", ""), fn.get("arguments", "")))
                except (KeyError, IndexError, TypeError):
                    pass

        all_findings: list[Finding] = []
        for name, args in tool_calls:
            dec = self.check_tool_call(name, args)
            all_findings.extend(dec.findings)

        if all_findings:
            return Decision(
                action=Action.BLOCK,
                score=max(f.score for f in all_findings),
                profile="flow",
                findings=all_findings,
            )
        return Decision(action=Action.ALLOW, score=0.0, profile="flow", findings=[])
