from __future__ import annotations

from typing import Any

import pytest

from tutor_router.checks.math_check import check_math, match_math_reference

GOOD: list[dict[str, Any]] = [
    {
        "task": "solve",
        "variables": ["x"],
        "equations": ["x**2 - 5*x + 6 = 0"],
        "solutions": [{"x": "2"}, {"x": "3"}],
    },
    {
        "task": "solve",
        "variables": ["x", "y"],
        "equations": ["x + y = 10", "x - y = 2"],
        "solutions": [{"x": "6", "y": "4"}],
    },
    {"task": "solve", "variables": ["x"], "equations": ["x**2 + 1 = 0"], "solutions": []},
    {
        "task": "derivative",
        "variables": ["x"],
        "expression": "x*sin(x)",
        "answer": "sin(x) + x*cos(x)",
    },
    {
        "task": "derivative",
        "variables": ["x"],
        "expression": "x**4",
        "order": 2,
        "answer": "12*x**2",
    },
    {"task": "integral", "variables": ["x"], "expression": "2*x*exp(x**2)", "answer": "exp(x**2)"},
    {
        "task": "integral",
        "variables": ["x"],
        "expression": "x**2",
        "lower": "0",
        "upper": "3",
        "answer": "9",
    },
    {"task": "limit", "variables": ["x"], "expression": "sin(x)/x", "point": "0", "answer": "1"},
    {"task": "evaluate", "expression": "17*23", "answer": "391"},
    {"task": "simplify", "variables": ["x"], "expression": "(x**2 - 1)/(x - 1)", "answer": "x + 1"},
    {"task": "factor", "variables": ["x"], "expression": "x**2 - 9", "answer": "(x - 3)*(x + 3)"},
]
BAD: list[dict[str, Any]] = [
    {
        "task": "solve",
        "variables": ["x"],
        "equations": ["x**2 - 5*x + 6 = 0"],
        "solutions": [{"x": "2"}],
    },
    {"task": "solve", "variables": ["x"], "equations": ["2*x = 7"], "solutions": [{"x": "3"}]},
    {"task": "derivative", "variables": ["x"], "expression": "x*sin(x)", "answer": "x*cos(x)"},
    {"task": "integral", "variables": ["x"], "expression": "x**2", "answer": "x**3"},
    {
        "task": "limit",
        "variables": ["x"],
        "expression": "(1 + 1/x)**x",
        "point": "oo",
        "answer": "1",
    },
    {"task": "evaluate", "expression": "17*23", "answer": "381"},
    {"task": "factor", "variables": ["x"], "expression": "x**2 - 9", "answer": "x**2 - 9"},
]


@pytest.mark.parametrize(
    "task", GOOD, ids=lambda t: f"{t['task']}-{t.get('expression') or t.get('equations')}"
)
def test_correct_answers_pass(task: dict[str, Any]) -> None:
    result = check_math(task, timeout_s=60)
    assert result["passed"], result


@pytest.mark.parametrize(
    "task", BAD, ids=lambda t: f"{t['task']}-{t.get('expression') or t.get('equations')}"
)
def test_wrong_answers_fail(task: dict[str, Any]) -> None:
    result = check_math(task, timeout_s=60)
    assert not result["passed"], result
    assert result["details"]


def test_missing_solution_is_named() -> None:
    result = check_math(BAD[0], timeout_s=60)
    assert any("missing solution" in d and "x = 3" in d for d in result["details"])


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('true')", "().__class__", "x.__class__", "open('f')", "lambda: 1"],
)
def test_parser_rejects_code(expression: str) -> None:
    result = check_math({"task": "evaluate", "expression": expression, "answer": "1"}, timeout_s=60)
    assert not result["passed"]
    assert "error" in result


def test_timeout_is_reported() -> None:
    result = check_math({"task": "evaluate", "expression": "1", "answer": "1"}, timeout_s=0.01)
    assert not result["passed"]
    assert "timed out" in result["error"]


def test_reference_matching() -> None:
    assert match_math_reference(
        {"answer": "x**3/3 + 7"},
        {"kind": "antiderivative", "value": "x**3/3", "variables": ["x"]},
        timeout_s=60,
    )
    assert match_math_reference(
        {"solutions": [{"x": "3"}, {"x": "2"}]},
        {"kind": "solutions", "solutions": ["2", "3"], "variables": ["x"]},
        timeout_s=60,
    )
    assert not match_math_reference(
        {"answer": "390"}, {"kind": "expression", "value": "391"}, timeout_s=60
    )
