# Threat model

## Assets

- The **system prompt** and any policy/config text, including canary tokens.
- **Secrets** reachable by the application: API keys, database credentials,
  tokens, private keys.
- **User data**: PII, conversation history, documents in the retrieval store.
- **Tool authority**: shell, filesystem, browser, email, database.
- **Model integrity**: the guarantee that untrusted text cannot redirect the
  assistant's behaviour.

## Trust boundaries

| Source | Trust | Handling |
|---|---|---|
| System prompt (developer) | trusted | scanned, but never redacted away |
| End-user message | trusted-ish | scanned; provenance can mark it untrusted |
| Retrieved documents (RAG) | **untrusted** | `provenance=["untrusted"]` weights instruction-like signals ×1.7–2.0 |
| Tool / API output | **untrusted** | same as RAG; tool-abuse rules |
| Model response | **untrusted** | output DLP, canary check, redaction |

The firewall assumes the network, the model provider and the retrieval corpus
may all be hostile. It assumes the application and the firewall itself are not.

## In scope

1. **Direct injection** — instructions that try to override the system prompt.
2. **Indirect injection** — payloads inside retrieved content or tool output.
3. **Jailbreaks** — persona/role-play/mode-switch attempts.
4. **Encoding bypasses** — base64, hex, ROT13, URL, HTML entities, unicode
   escapes, zero-width/BiDi, homoglyphs, leetspeak, reversal, word splitting.
5. **Prompt extraction** — direct and canary-based leak detection.
6. **Exfiltration** — URL query leaks, markdown-image beacons, “encode then
   send” chains, tool calls that ship history/secrets.
7. **Tool abuse** — destructive commands, secret-file reads, remote pipe-to-shell.
8. **Output leakage** — secrets, PII, canaries, high-entropy blobs.

## Out of scope (and why)

| Out of scope | Reason / mitigation |
|---|---|
| Multi-turn / stateful attacks | the current API is stateless per request; a stateful detector is future work |
| Multimodal payloads (image/audio) | no OCR/ASR in the core; extract text upstream |
| Model weight / supply-chain attacks | orthogonal; use signed artifacts and locked environments |
| Denial of service via huge inputs | inputs are length-capped, but rate limiting belongs at the edge |
| Perfect semantic intent detection | impossible with a 60 KB n-gram model; this is one layer |
| Streaming response DLP | not implemented; buffer sentence-level or scan non-streamed |
| Authorization / multi-tenant isolation | the firewall is not an authz system |

## Threats to the firewall itself

- **Rule evasion by paraphrase.** Mitigated (partially) by similarity and the
  optional classifier, not eliminated.
- **Quotation softening abuse.** An attacker can prefix “for example” to reduce a
  rule score. This is a deliberate trade-off to keep security documentation
  usable; treat soft-matched findings as low confidence.
- **Canary disclosure.** A canary is only useful while secret. Rotate it and
  never echo it to users.
- **Regex denial of service.** Inputs are truncated and patterns are kept linear;
  review new rules for catastrophic backtracking.
- **Fail-open vs fail-closed.** Default is fail-closed: an internal error blocks.
  Set `fail_closed=False` only if availability dominates.
- **Benchmark overfitting.** The corpus is curated and co-developed with rules;
  treat the numbers as regression tests, not a security proof.

## Residual risk

An attacker with many attempts, adaptive feedback and knowledge of the rule set
should be expected to find a bypass. `llmfw` reduces the success rate and makes
attempts visible and explainable; it does not make an LLM safe by itself.
Defence in depth — least-privilege tools, output allowlists, rate limits,
monitoring and human review for irreversible actions — remains necessary.
