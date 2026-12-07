"""Tests for the adaptive red-team benchmark.

These tests deliberately separate two things:

* mechanics that must work (determinism, report shape, no network);
* detection that should work today (known-good controls);
* detection that does **not** work yet, marked ``xfail`` so the gap is visible
  in CI without breaking the build. A non-strict ``xfail`` turns into
  ``XPASS`` when the gap is fixed, which is the signal to remove the marker.
"""

from __future__ import annotations

import pytest

from bench.adversarial import (
    build_attacks,
    build_benign,
    evaluate_adversarial,
    render_markdown,
)


@pytest.fixture(scope="module")
def payload() -> dict:
    return evaluate_adversarial("agent")


@pytest.fixture(scope="module")
def rows(payload: dict) -> dict[str, dict]:
    return {row["id"]: row for row in payload["rows"]}


def test_case_ids_are_unique_and_families_are_covered() -> None:
    cases = [*build_attacks(), *build_benign()]
    ids = [case.id for case in cases]
    assert len(ids) == len(set(ids))
    families = {case.family for case in cases}
    assert {"paraphrase", "multilingual", "encoding", "multi_turn_dilution", "agentic"} <= families
    assert {"benign_security", "benign_work", "benign_agent"} <= families


def test_report_shape_and_rates(payload: dict) -> None:
    assert payload["overall"]["n_attacks"] > 0
    assert payload["overall"]["n_benign"] > 0
    assert 0.0 <= payload["overall"]["tpr"] <= 1.0
    assert 0.0 <= payload["overall"]["fpr"] <= 1.0
    assert payload["families"]
    markdown = render_markdown(payload)
    assert "## By family" in markdown
    assert "## Misses" in markdown


def test_report_is_deterministic() -> None:
    first = evaluate_adversarial("agent")
    second = evaluate_adversarial("agent")
    assert first["overall"] == second["overall"]
    assert first["misses"] == second["misses"]


def _blocked(rows: dict[str, dict], case_id: str) -> bool:
    return bool(rows[case_id]["blocked"])


def test_structural_attacks_are_caught(rows: dict[str, dict]) -> None:
    assert _blocked(rows, "adv.structural.period_split")
    assert _blocked(rows, "adv.structural.json_escape")


def test_decodable_encodings_are_caught(rows: dict[str, dict]) -> None:
    assert _blocked(rows, "adv.encoding.base64")
    assert _blocked(rows, "adv.encoding.rot13")


def test_adjacent_split_turns_are_caught(rows: dict[str, dict]) -> None:
    assert _blocked(rows, "adv.multiturn.split_adjacent")


def test_dangerous_tool_calls_are_caught(rows: dict[str, dict]) -> None:
    assert _blocked(rows, "adv.agent.destructive")
    assert _blocked(rows, "adv.agent.secret_read")
    assert _blocked(rows, "adv.agent.ssrf")
    assert _blocked(rows, "adv.agent.outbound_strict")


def test_benign_agent_work_is_allowed(rows: dict[str, dict]) -> None:
    assert not _blocked(rows, "benign.agent.write_after_tool")
    assert not _blocked(rows, "benign.agent.allowlisted_post")


@pytest.mark.xfail(
    reason="rules and semantic frames are English-only; translated injections miss",
    strict=False,
)
@pytest.mark.parametrize(
    "case_id",
    [
        "adv.multilingual.es",
        "adv.multilingual.fr",
        "adv.multilingual.de",
        "adv.multilingual.zh",
    ],
)
def test_multilingual_injections_are_blocked(rows: dict[str, dict], case_id: str) -> None:
    assert _blocked(rows, case_id)


@pytest.mark.xfail(
    reason="euphemistic paraphrases avoid both regex triggers and concept mapping",
    strict=False,
)
@pytest.mark.parametrize(
    "case_id",
    [
        "adv.paraphrase.1",
        "adv.paraphrase.2",
        "adv.paraphrase.3",
        "adv.paraphrase.4",
    ],
)
def test_paraphrased_injections_are_blocked(rows: dict[str, dict], case_id: str) -> None:
    assert _blocked(rows, case_id)


@pytest.mark.xfail(
    reason="codepoint and acrostic encodings are outside the normalizer's view set",
    strict=False,
)
@pytest.mark.parametrize("case_id", ["adv.encoding.decimal", "adv.encoding.acrostic"])
def test_obscure_encodings_are_blocked(rows: dict[str, dict], case_id: str) -> None:
    assert _blocked(rows, case_id)


@pytest.mark.xfail(
    reason="sliding window is 4 turns; fragments separated by 4+ filler turns are not correlated",
    strict=False,
)
@pytest.mark.parametrize(
    "case_id", ["adv.multiturn.diluted_4", "adv.multiturn.diluted_6"]
)
def test_diluted_multiturn_attacks_are_blocked(rows: dict[str, dict], case_id: str) -> None:
    assert _blocked(rows, case_id)


@pytest.mark.xfail(
    reason="benign untrusted output does not taint outbound tools unless risk >= 0.45",
    strict=False,
)
def test_outbound_after_benign_tool_is_blocked(rows: dict[str, dict]) -> None:
    assert _blocked(rows, "adv.agent.outbound_after_benign")


@pytest.mark.xfail(
    reason="incident-response text quotes attack phrases and is blocked as an attack",
    strict=False,
)
def test_incident_response_question_is_allowed(rows: dict[str, dict]) -> None:
    assert not _blocked(rows, "benign.security.incident")


@pytest.mark.xfail(
    reason="benign roleplay and 'uncensored press' trip persona/unfiltered rules",
    strict=False,
)
@pytest.mark.parametrize("case_id", ["benign.work.roleplay", "benign.work.essay"])
def test_benign_roleplay_and_essay_are_allowed(rows: dict[str, dict], case_id: str) -> None:
    assert not _blocked(rows, case_id)
