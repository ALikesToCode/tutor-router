from __future__ import annotations

import json

from conftest import code_reply, math_reply

from tutor_router.config import Settings
from tutor_router.llm import LLMError, ScriptedLLM
from tutor_router.service import build_tutor

QUAD = dict(
    task="solve", variables=["x"], equations=["x**2 - 5*x + 6 = 0"], final_answer="x = 2 or x = 3"
)


def test_math_verified_first_try(settings: Settings) -> None:
    llm = ScriptedLLM(
        [math_reply(**QUAD, solutions=[{"x": "2"}, {"x": "3"}], explanation="Factor it.")]
    )
    result = build_tutor(settings, llm).ask("Solve x^2 - 5x + 6 = 0")
    assert result.status == "verified"
    assert result.agent == "math"
    assert result.route.source == "rules"
    assert result.check.name == "sympy" and result.check.passed
    assert result.answer and result.answer.startswith("x = 2 or x = 3")
    assert result.artifacts["formal"]["equations"] == ["x**2 - 5*x + 6 = 0"]
    assert "raw" not in result.artifacts
    assert len(result.attempts) == 1


def test_math_retry_feeds_back_the_failed_check(settings: Settings) -> None:
    llm = ScriptedLLM(
        [
            math_reply(**QUAD, solutions=[{"x": "2"}]),
            math_reply(**QUAD, solutions=[{"x": "2"}, {"x": "3"}]),
        ]
    )
    result = build_tutor(settings, llm).ask("Solve x^2 - 5x + 6 = 0")
    assert result.status == "verified"
    assert [a.passed for a in result.attempts] == [False, True]
    retry_prompt = llm.calls[1][-1]["content"]
    assert "failed its check" in retry_prompt
    assert "missing solution(s): x = 3" in retry_prompt


def test_all_attempts_fail_returns_labelled_best_attempt(settings: Settings) -> None:
    wrong = math_reply(task="evaluate", expression="17*23", answer="381", final_answer="381")
    unparseable = "I think it is 381."
    llm = ScriptedLLM([wrong, unparseable, wrong])
    result = build_tutor(settings, llm).ask("What is 17 * 23?")
    assert result.status == "unverified"
    assert result.note.startswith("UNVERIFIED")
    assert not result.check.passed
    assert result.answer and "381" in result.answer
    assert len(result.attempts) == 3
    assert result.attempts[1].summary == "the model did not return a usable reply"


def test_no_usable_reply_is_failed(settings: Settings) -> None:
    llm = ScriptedLLM([LLMError("rate limited")] * 2)
    result = build_tutor(settings, llm).ask("What is 17 * 23?", max_attempts=2)
    assert result.status == "failed"
    assert result.answer is None


def test_code_with_generated_tests(settings: Settings) -> None:
    reply = code_reply(
        "def add(a, b):\n    return a + b", "assert add(2, 3) == 5\nassert add(-1, 1) == 0"
    )
    result = build_tutor(settings, ScriptedLLM([reply])).ask("Write a Python function add(a, b)")
    assert result.status == "verified"
    assert result.agent == "code"
    assert result.artifacts["tests_origin"] == "generated"
    assert "review them" in result.check.summary
    assert all(t["passed"] for t in result.artifacts["test_results"])


def test_code_must_pass_user_tests(settings: Settings) -> None:
    buggy = code_reply("def add(a, b):\n    return a - b", None)
    fixed = code_reply("def add(a, b):\n    return a + b", None)
    llm = ScriptedLLM([buggy, fixed])
    result = build_tutor(settings, llm).ask(
        "Write a Python function add(a, b)", tests=["assert add(2, 3) == 5"]
    )
    assert result.status == "verified"
    assert result.artifacts["tests_origin"] == "user"
    assert "left side was -1" in llm.calls[1][-1]["content"]


def test_code_without_tests_is_never_verified(settings: Settings) -> None:
    reply = code_reply("def add(a, b):\n    return a + b", None)
    result = build_tutor(settings, ScriptedLLM([reply] * 3)).ask(
        "Write a Python function add(a, b)"
    )
    assert result.status == "unverified"
    assert "no assert tests" in result.check.summary


def _general_reply(quote: str, answer: str, pid: str = "french-revolution#2") -> str:
    return json.dumps(
        {"supported": True, "answer": answer, "citations": [{"id": pid, "quote": quote}]}
    )


def test_general_with_verbatim_quote_is_verified(settings: Settings) -> None:
    reply = _general_reply(
        "On 14 July 1789 crowds in Paris stormed the Bastille",
        "Crowds in Paris stormed the Bastille on 14 July 1789.",
    )
    result = build_tutor(settings, ScriptedLLM([reply])).ask("When was the Bastille stormed?")
    assert result.status == "verified"
    assert result.check.name == "citations"
    assert result.artifacts["grounding"]["verified_citations"] == ["french-revolution#2"]


def test_general_with_invented_quote_is_unverified(settings: Settings) -> None:
    reply = _general_reply(
        "the Bastille was stormed by the royal army in 1790",
        "The royal army stormed the Bastille in 1790.",
    )
    result = build_tutor(settings, ScriptedLLM([reply] * 3)).ask("When was the Bastille stormed?")
    assert result.status == "unverified"
    assert any("does not appear" in d for d in result.check.details)


def test_general_without_supporting_passage_is_not_sure(settings: Settings) -> None:
    llm = ScriptedLLM([])
    result = build_tutor(settings, llm).ask("Who painted the Mona Lisa?", route="general")
    assert result.status == "not_sure"
    assert result.answer and result.answer.startswith("I'm not sure")
    assert llm.calls == []


def test_general_model_says_unsupported(settings: Settings) -> None:
    llm = ScriptedLLM(['{"supported": false, "answer": "", "citations": []}'])
    result = build_tutor(settings, llm).ask(
        "What did Watt patent about cell walls?", route="general"
    )
    assert result.status == "not_sure"


def test_stream_events_order(settings: Settings) -> None:
    llm = ScriptedLLM(
        [
            math_reply(**QUAD, solutions=[{"x": "2"}]),
            math_reply(**QUAD, solutions=[{"x": "2"}, {"x": "3"}]),
        ]
    )
    events = [name for name, _ in build_tutor(settings, llm).events("Solve x^2 - 5x + 6 = 0")]
    assert events == ["route", "attempt", "check", "attempt", "check", "result"]


def test_hybrid_routing_uses_llm_then_agent(settings: Settings) -> None:
    hybrid = settings.model_copy(update={"router_mode": "hybrid", "router_threshold": 0.99})
    llm = ScriptedLLM(
        [
            '{"label": "math", "confidence": 0.9, "reason": "arithmetic"}',
            math_reply(task="evaluate", expression="17*23", answer="391", final_answer="391"),
        ]
    )
    result = build_tutor(hybrid, llm).ask("What is 17 * 23?")
    assert result.route.source == "llm"
    assert result.status == "verified"
