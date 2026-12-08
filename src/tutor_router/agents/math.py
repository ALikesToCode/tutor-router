"""Math agent: the model must state the problem and its answer in SymPy syntax."""

from __future__ import annotations

from typing import Any

from ..checks.math_check import check_math
from ..llm import LLM, LLMError, extract_json
from ..schemas import CheckReport, Draft, Route
from .base import retry_note

MATH_PROMPT = """You help a student with a math question. Reply with ONE JSON object and nothing \
else. Besides your answer, the object restates the problem in a form a computer algebra system \
(SymPy) can check, so write every expression in Python/SymPy syntax: ** for powers, * for \
multiplication, sqrt(), exp(), log(), sin(), pi, E, oo. Give exact values (fractions, sqrt) \
unless the question asks for decimals.

Pick one "task":
- "solve": fields "variables" (list), "equations" (list of "lhs = rhs" strings), "solutions" \
(list of objects mapping each variable to a value; [] if there is no real solution).
- "derivative": "variables", "expression", "order" (default 1), "answer".
- "integral": "variables", "expression" (the integrand), "answer"; for a definite integral \
also "lower" and "upper", and "answer" is the number. For an indefinite integral leave out \
the constant of integration.
- "limit": "variables", "expression", "point", "direction" ("+-", "+" or "-"), "answer".
- "evaluate": "expression" (the computation, e.g. for a word problem the arithmetic that gives \
the result) and "answer" (its value).
- "simplify", "factor" or "expand": "variables", "expression", "answer".

Always include "final_answer" (one short line for the student) and "explanation" (the working, \
at most 6 short sentences).

Examples:
{"task": "solve", "variables": ["x"], "equations": ["x**2 - 5*x + 6 = 0"], \
"solutions": [{"x": "2"}, {"x": "3"}], "final_answer": "x = 2 or x = 3", \
"explanation": "Factor as (x - 2)(x - 3) = 0."}
{"task": "derivative", "variables": ["x"], "expression": "x**2*sin(x)", "order": 1, \
"answer": "2*x*sin(x) + x**2*cos(x)", "final_answer": "2x sin x + x^2 cos x", \
"explanation": "Product rule."}
{"task": "evaluate", "expression": "60*2.5", "answer": "150", \
"final_answer": "The train travels 150 km.", "explanation": "Distance = speed x time."}"""

_FORMAL_KEYS = (
    "task",
    "variables",
    "equations",
    "expression",
    "order",
    "answer",
    "solutions",
    "lower",
    "upper",
    "point",
    "direction",
)


def formal_part(data: dict[str, Any]) -> dict[str, Any]:
    return {k: data[k] for k in _FORMAL_KEYS if k in data}


def describe(formal: dict[str, Any]) -> str:
    """One line saying what the checker was asked to verify."""
    task = formal.get("task")
    if task == "solve":
        return f"solve {'; '.join(map(str, formal.get('equations', [])))} for {', '.join(map(str, formal.get('variables', [])))}"
    if task in {"integral", "integrate"} and formal.get("lower") not in (None, ""):
        return f"integral of {formal.get('expression')} from {formal.get('lower')} to {formal.get('upper')}"
    return f"{task} of {formal.get('expression')}"


class MathAgent:
    name: Route = "math"

    def __init__(self, llm: LLM, *, timeout_s: float = 20.0, memory_mb: int = 1024) -> None:
        self.llm = llm
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb

    def draft(
        self,
        question: str,
        *,
        tests: list[str] | None = None,
        feedback: str | None = None,
        previous: Draft | None = None,
    ) -> Draft:
        previous_reply = previous.artifacts.get("raw") if previous else None
        reply = self.llm.complete(
            [
                {"role": "system", "content": MATH_PROMPT},
                {"role": "user", "content": question + retry_note(feedback, previous_reply)},
            ]
        )
        data = extract_json(reply.text)
        formal = formal_part(data)
        if "task" not in formal:
            raise LLMError("the reply has no 'task' field")
        final = str(data.get("final_answer") or data.get("answer") or "").strip()
        explanation = str(data.get("explanation") or "").strip()
        answer = final + (f"\n\n{explanation}" if explanation else "")
        return Draft(
            answer=answer or "(no answer text)",
            artifacts={"formal": formal, "checked_statement": describe(formal), "raw": reply.text},
            model=reply.model,
        )

    def check(self, draft: Draft, *, question: str, tests: list[str] | None = None) -> CheckReport:
        formal = draft.artifacts.get("formal") or {}
        result = check_math(formal, timeout_s=self.timeout_s, memory_mb=self.memory_mb)
        passed = bool(result.get("passed"))
        details = [str(d) for d in result.get("details", [])]
        if result.get("error"):
            summary = f"SymPy check could not run: {result['error']}"
            score = 0.0
        elif passed:
            summary = f"SymPy confirmed the answer ({result.get('method', 'check')})"
            score = 1.0
        else:
            summary = "SymPy found the answer wrong or incomplete"
            score = 0.3
        return CheckReport(
            name="sympy", passed=passed, score=score, summary=summary, details=details
        )
