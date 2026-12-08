"""Route a question to the math, code or general agent.

A cheap rule scorer runs first. When its top probability clears the threshold the
rules decide; otherwise an LLM classifier decides. Every decision records its source,
its confidence and the rule scores, so a wrong route can be traced.

Labelling rule (also used for the evaluation set):

* math: the answer is a mathematical result that can be computed or derived
  (solve, differentiate, integrate, simplify, count, evaluate a quantity).
* code: the answer is a program or a change to one (write, fix, complete, or
  predict the output of code).
* general: the answer is an explanation or a fact, including explanations of
  math or programming ideas.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .llm import LLM, LLMError, extract_json
from .schemas import ROUTES, Route, RouteDecision


@dataclass(frozen=True)
class Feature:
    route: Route
    pattern: re.Pattern[str]
    weight: float
    name: str


def _f(route: Route, weight: float, name: str, pattern: str) -> Feature:
    return Feature(route, re.compile(pattern, re.IGNORECASE), weight, name)


FEATURES: tuple[Feature, ...] = (
    # math: imperative math verbs, notation, quantities to compute
    _f(
        "math",
        2.5,
        "math-verb",
        r"\b(solve|integrate|differentiate|simplify|factori[sz]e|expand|evaluate)\b",
    ),
    _f(
        "math",
        2.0,
        "calculus-noun",
        r"\b(derivative|integral|antiderivative|limit of|d/dx|dy/dx)\b",
    ),
    _f("math", 2.0, "power-notation", r"[a-z0-9)]\s*(\^|\*\*)\s*[0-9a-z(]"),
    _f("math", 1.5, "coefficient", r"\b\d+[a-z]\b"),
    _f("math", 2.0, "equation", r"[a-z0-9)]\s*=\s*[-a-z0-9(]"),
    _f("math", 1.5, "math-function", r"\b(sin|cos|tan|log|ln|exp|sqrt)\s*\(?[a-z0-9]"),
    _f("math", 2.5, "arithmetic", r"\d\s*[-+*/x×÷]\s*\d"),  # noqa: RUF001
    _f(
        "math",
        1.5,
        "compute-verb",
        r"\b(calculate|compute|find the value|how many|how much|what is the (sum|product|value|area|volume|probability|average|mean|median))\b",
    ),
    _f(
        "math",
        1.0,
        "math-noun",
        r"\b(probability|percent(age)?|area|volume|perimeter|radius|diameter|hypotenuse|triangle|circle|prime factori[sz]ation|gcd|lcm|matrix|determinant|polynomial|quadratic|roots?|slope|sum of|interest|ratio)\b",
    ),
    _f("math", 0.5, "numbers", r"\d+(\.\d+)?\D+\d+(\.\d+)?"),
    # code: languages, code verbs, code-looking text
    _f(
        "code",
        2.5,
        "language",
        r"\b(python|javascript|typescript|java|c\+\+|rust|golang|sql|bash|regex)\b",
    ),
    _f(
        "code",
        3.0,
        "write-code",
        r"\b(write|implement|code|create|build|fix|debug|refactor|complete)\b[^.?!]{0,40}\b(function|program|script|class|method|code|snippet|query|loop|decorator|generator)\b",
    ),
    _f(
        "code",
        1.5,
        "code-noun",
        r"\b(function|recursion|recursive|list comprehension|dictionary|dict|array|string|stack|queue|linked list|hash ?map|exception|traceback|syntax|compile|bug|unit test|variable|loop|algorithm|api|regex)\b",
    ),
    _f(
        "code",
        2.5,
        "code-syntax",
        r"(`[^`]+`|\bdef\s+\w+|\w+\(\w*\)\s*(==|->|:)|\breturn\b|\bprint\(|\[\s*\]|\{\s*\}|;\s*$|\w+_\w+\()",
    ),
    _f(
        "code",
        2.0,
        "code-output",
        r"\b(what does (this|the following) (code|snippet|program)|output of (this|the) (code|program)|why does (my|this) (code|program))\b",
    ),
    # general: explanation and fact cues
    _f(
        "general",
        2.0,
        "explain",
        r"\b(explain|describe|why|what causes|how does|how do|how did|what happens|difference between|compare|summari[sz]e|define|definition of|what (is|are|was|were) (a|an|the)\b)",
    ),
    _f(
        "general",
        2.0,
        "history-fact",
        r"\b(who|when|where|history|invented|discovered|founded|century|war|revolution|empire|king|queen|president|country|capital)\b",
    ),
    _f(
        "general",
        1.5,
        "science-noun",
        r"\b(cell|photosynthesis|gene|dna|evolution|climate|atom|energy|force|gravity|planet|vaccine|immune|ecosystem|economy|market|inflation|tectonic|volcano|earthquake)\b",
    ),
)

BASE_SCORE = 0.5
SOFTMAX_TEMPERATURE = 1.5


def rule_scores(question: str) -> tuple[dict[str, float], list[str]]:
    """Rule probability per route, plus the names of the features that fired."""
    raw = dict.fromkeys(ROUTES, BASE_SCORE)
    fired: list[str] = []
    for feature in FEATURES:
        if feature.pattern.search(question):
            raw[feature.route] += feature.weight
            fired.append(f"{feature.route}:{feature.name}")
    peak = max(raw.values())
    exps = {r: math.exp((raw[r] - peak) / SOFTMAX_TEMPERATURE) for r in ROUTES}
    total = sum(exps.values())
    return {r: round(exps[r] / total, 4) for r in ROUTES}, fired


ROUTER_PROMPT = """You classify a student's question for a study helper with three specialists.

- math: the student wants a mathematical result computed or derived: solve an equation, \
differentiate, integrate, simplify, count, or work out a number in a word problem.
- code: the student wants a program written, fixed, completed, or the output of given code \
predicted.
- general: the student wants an explanation or a fact, including explanations of math or \
programming ideas that need no computation.

Reply with one JSON object only: {"label": "math" | "code" | "general", \
"confidence": number between 0 and 1, "reason": "a few words"}"""


class Router:
    def __init__(self, llm: LLM | None, *, threshold: float = 0.8, mode: str = "hybrid") -> None:
        if mode not in {"rules", "hybrid", "llm"}:
            raise ValueError("mode must be rules, hybrid or llm")
        self.llm = llm
        self.threshold = threshold
        self.mode = mode

    def route(self, question: str) -> RouteDecision:
        scores, fired = rule_scores(question)
        best: Route = max(ROUTES, key=lambda r: scores[r])
        rule_reason = "rules fired: " + (", ".join(fired) if fired else "none")
        if self.mode == "rules" or (self.mode == "hybrid" and scores[best] >= self.threshold):
            return RouteDecision(
                label=best,
                confidence=scores[best],
                source="rules",
                scores=scores,
                reason=rule_reason,
            )
        if self.llm is None:
            return RouteDecision(
                label=best,
                confidence=scores[best],
                source="rules_fallback",
                scores=scores,
                reason=rule_reason + "; no LLM configured",
            )
        try:
            reply = self.llm.complete(
                [
                    {"role": "system", "content": ROUTER_PROMPT},
                    {"role": "user", "content": question},
                ],
                max_tokens=200,
            )
            data = extract_json(reply.text)
            label = str(data.get("label", "")).strip().lower()
            if label not in ROUTES:
                raise LLMError(f"unknown label {label!r}")
            confidence = float(data.get("confidence", 0.5))
            confidence = min(1.0, max(0.0, confidence))
        except (LLMError, ValueError, TypeError) as exc:
            return RouteDecision(
                label=best,
                confidence=scores[best],
                source="rules_fallback",
                scores=scores,
                reason=f"{rule_reason}; LLM classifier failed: {str(exc)[:120]}",
            )
        return RouteDecision(
            label=label,
            confidence=confidence,
            source="llm",
            scores=scores,
            reason=f"LLM ({reply.model}): {str(data.get('reason', ''))[:200]}",
        )
