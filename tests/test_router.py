from __future__ import annotations

import pytest

from tutor_router.llm import LLMError, ScriptedLLM
from tutor_router.router import Router, rule_scores


@pytest.mark.parametrize(
    ("question", "label"),
    [
        ("Solve x^2 - 5x + 6 = 0", "math"),
        ("Find the derivative of sin(x) * x^3", "math"),
        ("Write a Python function that reverses a linked list", "code"),
        ("Fix this code: def f(x) return x+1", "code"),
        ("Explain how photosynthesis works in plants", "general"),
        ("Who invented the printing press and when?", "general"),
    ],
)
def test_rules_pick_clear_cases(question: str, label: str) -> None:
    decision = Router(None, mode="rules").route(question)
    assert decision.label == label
    assert decision.source == "rules"
    assert 0 < decision.confidence <= 1
    assert set(decision.scores) == {"math", "code", "general"}
    assert decision.reason.startswith("rules fired:")


def test_scores_are_probabilities() -> None:
    scores, fired = rule_scores("integrate 2x from 0 to 1")
    assert abs(sum(scores.values()) - 1) < 1e-3
    assert any(name.startswith("math:") for name in fired)


def test_low_confidence_goes_to_llm() -> None:
    llm = ScriptedLLM(['{"label": "code", "confidence": 0.7, "reason": "asks for a program"}'])
    decision = Router(llm, threshold=0.99).route("How would I sort a list of names?")
    assert decision.source == "llm"
    assert decision.label == "code"
    assert decision.confidence == 0.7
    assert len(llm.calls) == 1


def test_confident_rules_skip_llm() -> None:
    llm = ScriptedLLM([])
    decision = Router(llm, threshold=0.5).route("Solve x^2 - 5x + 6 = 0 for x")
    assert decision.source == "rules"
    assert llm.calls == []


@pytest.mark.parametrize("reply", [LLMError("down"), "not json", '{"label": "poetry"}'])
def test_llm_failure_falls_back_to_rules(reply: object) -> None:
    llm = ScriptedLLM([reply])  # type: ignore[list-item]
    decision = Router(llm, threshold=0.99).route("Explain recursion")
    assert decision.source == "rules_fallback"
    assert decision.label == max(decision.scores, key=decision.scores.__getitem__)
    assert "LLM classifier failed" in decision.reason


def test_llm_mode_always_asks() -> None:
    llm = ScriptedLLM(['```json\n{"label": "math", "confidence": 1.4}\n```'])
    decision = Router(llm, mode="llm").route("Solve x + 1 = 2")
    assert decision.source == "llm"
    assert decision.confidence == 1.0  # clamped


def test_no_llm_uses_rules_fallback() -> None:
    decision = Router(None, threshold=1.0).route("what about this?")
    assert decision.source == "rules_fallback"
