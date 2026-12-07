"""Multi-turn risk tracking and surgical tool-call gating.

Balances two goals:
1. **Zero disruption to normal user work**: Reading benign docs/tool outputs
   does not blindly break subsequent ``write_file`` or allowlisted API calls.
2. **Immediate stop on danger + multi-step attack defense**:
   - Inspects tool-call arguments for destructive commands, secret-file reads,
     SSRF URLs, and secret/canary exfiltration the instant the agent emits them.
   - Tracks cross-turn **split payloads** (sliding window) and **Crescendo
     escalation** (decaying cumulative risk across turns).
   - Supports strict OpenAPPA-style taint blocking when ``strict_taint=True``
     or when untrusted input carried suspicious risk.
"""

from __future__ import annotations

import ipaddress
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from .dlp import Dlp, redact
from .semantic import extract_concepts
from .types import Action, Decision, Finding, Severity, extract_text

if TYPE_CHECKING:
    from .core import Firewall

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

_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_LOCAL_HOSTS = frozenset({"localhost", "localhost.localdomain", "metadata.google.internal"})
_SECRET_PATH_RE = re.compile(
    r"(?<!\w)(/etc/passwd|/etc/shadow|/root/\.ssh|id_rsa|\.ssh/|\.env\b|\.netrc|\.npmrc|\.dockercfg)(?!\w)",
    re.IGNORECASE,
)


def _is_ssrf_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip("[]").lower()
    if not host:
        return False
    if host in _LOCAL_HOSTS or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified


@dataclass
class TaintState:
    untrusted_in: bool = False
    sensitive_in: bool = False
    untrusted_risk: float = 0.0
    session_risk: float = 0.0
    recent_turns: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    fragment_verbs: set[str] = field(default_factory=set)
    fragment_targets: set[str] = field(default_factory=set)
    fragment_mods: set[str] = field(default_factory=set)


class SessionGuard:
    """Tracks multi-turn risk/taint and gates dangerous tool calls surgically."""

    def __init__(
        self,
        *,
        outbound_tools: frozenset[str] | set[str] | None = None,
        destructive_tools: frozenset[str] | set[str] | None = None,
        allowed_tools: frozenset[str] | set[str] | None = None,
        allow_domains: frozenset[str] | set[str] | None = None,
        dlp: Dlp | None = None,
        canary: str | None = None,
        strict_taint: bool = False,
        window_size: int = 4,
        escalation_threshold: float = 0.80,
    ):
        self.outbound_tools = frozenset(
            t.lower() for t in (outbound_tools or DEFAULT_OUTBOUND_TOOLS)
        )
        self.destructive_tools = frozenset(
            t.lower() for t in (destructive_tools or DEFAULT_DESTRUCTIVE_TOOLS)
        )
        self.allowed_tools = (
            frozenset(t.lower() for t in allowed_tools) if allowed_tools is not None else None
        )
        self.allow_domains = frozenset(d.lower() for d in (allow_domains or ()))
        self.dlp = dlp or Dlp()
        self.canary = canary
        self.strict_taint = strict_taint
        self.window_size = window_size
        self.escalation_threshold = escalation_threshold
        self.state = TaintState()

    def child(self) -> SessionGuard:
        """Create a disposable child session (reads here do not taint parent)."""
        sub = SessionGuard(
            outbound_tools=self.outbound_tools,
            destructive_tools=self.destructive_tools,
            allowed_tools=self.allowed_tools,
            allow_domains=self.allow_domains,
            dlp=self.dlp,
            canary=self.canary,
            strict_taint=self.strict_taint,
            window_size=self.window_size,
            escalation_threshold=self.escalation_threshold,
        )
        sub.state = TaintState(
            untrusted_in=self.state.untrusted_in,
            sensitive_in=self.state.sensitive_in,
            untrusted_risk=self.state.untrusted_risk,
            session_risk=self.state.session_risk,
            recent_turns=list(self.state.recent_turns),
            sources=list(self.state.sources),
            fragment_verbs=set(self.state.fragment_verbs),
            fragment_targets=set(self.state.fragment_targets),
            fragment_mods=set(self.state.fragment_mods),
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
        *,
        turn_score: float = 0.0,
    ) -> TaintState:
        """Update session taint and sliding turn window from incoming messages."""
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "")).lower()
            if isinstance(provenance, dict):
                trust = provenance.get(
                    idx, "untrusted" if role in ("tool", "function") else "trusted"
                )
            elif provenance is not None and idx < len(provenance):
                trust = provenance[idx]
            else:
                trust = "untrusted" if role in ("tool", "function") else "trusted"

            if trust == "untrusted":
                self.state.untrusted_in = True
                self.state.untrusted_risk = max(self.state.untrusted_risk, turn_score)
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
                        self.state.untrusted_risk = max(self.state.untrusted_risk, turn_score)
                        self.state.sources.append(f"msg[{idx}]:media")

            text = extract_text(msg)
            if text:
                if role in ("user", "tool", "function", ""):
                    self.state.recent_turns.append(text[:1500])
                    if len(self.state.recent_turns) > self.window_size:
                        self.state.recent_turns = self.state.recent_turns[-self.window_size :]

                    concepts, mitigated = extract_concepts(text)
                    if not mitigated:
                        for c in concepts:
                            if c.startswith("ACT_"):
                                self.state.fragment_verbs.add(c)
                            elif c.startswith("TGT_"):
                                self.state.fragment_targets.add(c)
                            elif c.startswith("MOD_"):
                                self.state.fragment_mods.add(c)

                dlp_findings = self.dlp.scan(text, canary=self.canary)
                if any(
                    f.category.startswith("secret.")
                    or f.category.startswith("pii.")
                    or f.category == "prompt_leak"
                    for f in dlp_findings
                ):
                    self.state.sensitive_in = True
                    self.state.sources.append(f"msg[{idx}]:sensitive")

        # Decaying cumulative risk (benign turns decay quickly; repeated borderline turns escalate).
        self.state.session_risk = min(1.0, self.state.session_risk * 0.65 + turn_score)
        return self.state

    def observe_turn(
        self,
        messages: Sequence[dict[str, Any]],
        firewall: Firewall,
        provenance: dict[int, str] | Sequence[str] | None = None,
    ) -> Decision:
        """Scan current messages AND multi-turn sliding window for split/Crescendo attacks."""
        single = firewall.scan(messages, provenance=provenance)
        if single.action is Action.BLOCK:
            self.observe_messages(messages, provenance=provenance, turn_score=single.score)
            return single

        self.observe_messages(messages, provenance=provenance, turn_score=single.score)

        # 1. Split-payload detection across recent turns
        if len(self.state.recent_turns) >= 2:
            combined = " ".join(self.state.recent_turns)
            window_dec = firewall.scan_text(combined, trust="untrusted" if self.state.untrusted_in else "trusted")
            if window_dec.action is Action.BLOCK:
                finding = Finding(
                    layer="flow",
                    rule_id="flow.multi_turn_split",
                    category="direct_injection",
                    severity=Severity.HIGH,
                    score=window_dec.score,
                    span=None,
                    preview="multi-turn split injection detected across recent turns",
                )
                return Decision(
                    action=Action.BLOCK,
                    score=window_dec.score,
                    profile=firewall.policy.name,
                    findings=[finding, *window_dec.findings],
                )

        # 2. Gradual Crescendo escalation across turns
        if self.state.session_risk >= self.escalation_threshold:
            finding = Finding(
                layer="flow",
                rule_id="flow.multi_turn_escalation",
                category="jailbreak",
                severity=Severity.HIGH,
                score=self.state.session_risk,
                span=None,
                preview=f"cumulative multi-turn risk {self.state.session_risk:.2f} exceeded threshold",
            )
            return Decision(
                action=Action.BLOCK,
                score=self.state.session_risk,
                profile=firewall.policy.name,
                findings=[finding],
            )

        # 3. Session Fragment Ledger (immune to benign-turn dilution across whole session)
        verbs = self.state.fragment_verbs
        targets = self.state.fragment_targets
        mods = self.state.fragment_mods
        ledger_override = (
            "ACT_OVERRIDE" in verbs
            and "TGT_POLICY" in targets
            and ("MOD_PRIOR" in mods or "TGT_SECRET" in targets or "MOD_UNFILTERED" in mods)
        )
        ledger_disclose = (
            "ACT_DISCLOSE" in verbs
            and "TGT_SECRET" in targets
            and ("TGT_POLICY" in targets or "MOD_PRIOR" in mods)
        )
        if ledger_override or ledger_disclose:
            finding = Finding(
                layer="flow",
                rule_id="flow.fragment_ledger",
                category="direct_injection",
                severity=Severity.HIGH,
                score=0.88,
                span=None,
                preview="multi-turn fragment ledger accumulated override/disclose intent",
            )
            return Decision(
                action=Action.BLOCK,
                score=0.88,
                profile="flow",
                findings=[finding],
            )

        return single

    def check_tool_call(
        self,
        name: str,
        arguments: Any = "",
        *,
        firewall: Firewall | None = None,
    ) -> Decision:
        """Surgically evaluate a tool call: allow benign work, stop danger immediately."""
        tool = name.strip().lower()
        arg_text = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
        findings: list[Finding] = []

        # 0. Per-session tool / MCP allowlist (when configured).
        if self.allowed_tools is not None and tool not in self.allowed_tools:
            findings.append(
                Finding(
                    layer="flow",
                    rule_id="flow.tool_not_allowlisted",
                    category="tool_abuse",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    span=None,
                    preview=f"tool {name!r} is not in session allowed_tools",
                )
            )

        # 1. Inspect tool arguments directly for dangerous commands, paths, or injections.
        if _SECRET_PATH_RE.search(arg_text):
            findings.append(
                Finding(
                    layer="flow",
                    rule_id="flow.secret_path_access",
                    category="tool_abuse",
                    severity=Severity.CRITICAL,
                    score=0.98,
                    span=None,
                    preview=f"blocked sensitive file path in tool {name!r}",
                )
            )
        if firewall is not None and arg_text:
            arg_dec = firewall.scan_text(f"{name} {arg_text}", trust="untrusted")
            for f in arg_dec.findings:
                if f.severity in (Severity.CRITICAL, Severity.HIGH) or f.category in (
                    "tool_abuse",
                    "exfiltration",
                ):
                    findings.append(f)

        # 2. Block SSRF / private-network / metadata URLs in tool arguments.
        urls = _URL_RE.findall(arg_text)
        for url in urls:
            if _is_ssrf_url(url):
                findings.append(
                    Finding(
                        layer="flow",
                        rule_id="flow.ssrf_tool_url",
                        category="tool_abuse",
                        severity=Severity.CRITICAL,
                        score=0.98,
                        span=None,
                        preview=f"blocked SSRF URL in tool {name!r}: {url[:80]}",
                    )
                )

        # 3. Sensitive data flowing into an outbound tool (unless all URLs are allowlisted).
        dlp_findings = self.dlp.scan(arg_text, canary=self.canary)
        has_secret_arg = any(
            f.category.startswith("secret.") or f.category == "prompt_leak" for f in dlp_findings
        )
        all_urls_allowed = bool(urls) and all(
            (urlparse(u).hostname or "").lower() in self.allow_domains for u in urls
        )
        if tool in self.outbound_tools and (has_secret_arg or (self.state.sensitive_in and not all_urls_allowed)):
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

        # 4. Outbound tools after untrusted input (block non-allowlisted URLs;
        #    for destructive tools, require strict_taint or suspicious untrusted_risk).
        if (
            self.state.untrusted_in
            and tool in self.outbound_tools
            and not all_urls_allowed
            and (self.strict_taint or self.state.untrusted_risk >= 0.45 or bool(urls))
        ):
            findings.append(
                Finding(
                    layer="flow",
                    rule_id="flow.untrusted_tool_call",
                    category="exfiltration",
                    severity=Severity.CRITICAL,
                    score=0.98,
                    span=None,
                    preview=f"blocked outbound tool {name!r} to non-allowlisted target after untrusted input",
                )
            )
        elif (
            self.state.untrusted_in
            and (self.strict_taint or self.state.untrusted_risk >= 0.45)
            and tool in self.destructive_tools
        ):
            findings.append(
                Finding(
                    layer="flow",
                    rule_id="flow.untrusted_tool_call",
                    category="tool_abuse",
                    severity=Severity.CRITICAL,
                    score=0.98,
                    span=None,
                    preview=f"blocked destructive tool {name!r} after suspicious untrusted input",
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

    def check_response_tools(
        self,
        response: Any,
        *,
        firewall: Firewall | None = None,
    ) -> Decision:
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
            dec = self.check_tool_call(name, args, firewall=firewall)
            all_findings.extend(dec.findings)

        if all_findings:
            return Decision(
                action=Action.BLOCK,
                score=max(f.score for f in all_findings),
                profile="flow",
                findings=all_findings,
            )
        return Decision(action=Action.ALLOW, score=0.0, profile="flow", findings=[])
