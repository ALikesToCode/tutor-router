"""The LangGraph workflow: route -> specialist -> check -> (retry | respond).

An answer leaves this graph as ``verified`` only if the last check passed. When every
attempt fails, the best attempt is returned as ``unverified`` together with the check
that failed.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents.base import Agent
from .llm import LLMError
from .router import Router
from .schemas import (
    AskResponse,
    Attempt,
    AttemptSummary,
    CheckReport,
    Draft,
    Route,
    RouteDecision,
)

log = logging.getLogger("tutor_router.graph")

_HIDDEN_ARTIFACTS = {"raw"}


class TutorState(TypedDict, total=False):
    question: str
    tests: list[str] | None
    forced_route: Route | None
    max_attempts: int
    route: RouteDecision
    draft: Draft | None
    draft_error: str | None
    attempts: list[Attempt]
    feedback: str | None
    response: AskResponse


@dataclass
class Tutor:
    router: Router
    agents: dict[Route, Agent]
    max_attempts: int = 3

    def __post_init__(self) -> None:
        self.graph = self._build()

    # nodes -----------------------------------------------------------------
    def _route(self, state: TutorState) -> dict[str, Any]:
        forced = state.get("forced_route")
        if forced:
            decision = RouteDecision(
                label=forced,
                confidence=1.0,
                source="user",
                scores={},
                reason="route set by the caller",
            )
        else:
            decision = self.router.route(state["question"])
        log.info(
            "routed",
            extra={
                "route": decision.label,
                "confidence": decision.confidence,
                "source": decision.source,
            },
        )
        return {"route": decision, "attempts": [], "feedback": None}

    def _agent_node(self, name: Route) -> Any:
        agent = self.agents[name]

        def node(state: TutorState) -> dict[str, Any]:
            attempts = state.get("attempts", [])
            previous = attempts[-1].draft if attempts else None
            try:
                draft = agent.draft(
                    state["question"],
                    tests=state.get("tests"),
                    feedback=state.get("feedback"),
                    previous=previous,
                )
            except LLMError as exc:
                log.warning("draft failed", extra={"agent": name, "error": str(exc)[:200]})
                return {"draft": None, "draft_error": str(exc)}
            return {"draft": draft, "draft_error": None}

        return node

    def _verify(self, state: TutorState) -> dict[str, Any]:
        attempts = list(state.get("attempts", []))
        number = len(attempts) + 1
        draft = state.get("draft")
        label = state["route"].label
        feedback: str | None
        if draft is None:
            error = state.get("draft_error") or "no draft"
            check = CheckReport(
                name="generation",
                passed=False,
                score=0.0,
                summary="the model did not return a usable reply",
                details=[error],
            )
            attempts.append(Attempt(number=number, draft=None, check=check, error=error))
            feedback = f"Your reply could not be used: {error}. Follow the reply format exactly."
        else:
            started = time.monotonic()
            check = self.agents[label].check(
                draft, question=state["question"], tests=state.get("tests")
            )
            log.info(
                "checked",
                extra={
                    "agent": label,
                    "attempt": number,
                    "check": check.name,
                    "passed": check.passed,
                    "check_ms": round((time.monotonic() - started) * 1000),
                },
            )
            attempts.append(Attempt(number=number, draft=draft, check=check))
            feedback = "\n".join([check.summary, *check.details]) if not check.passed else None
        return {"attempts": attempts, "feedback": feedback, "draft": None}

    def _respond(self, state: TutorState) -> dict[str, Any]:
        attempts = state.get("attempts", [])
        route = state["route"]
        last = attempts[-1]
        summaries = [
            AttemptSummary(
                number=a.number,
                passed=a.check.passed,
                summary=a.check.summary,
                details=a.check.details,
                model=a.draft.model if a.draft else None,
            )
            for a in attempts
        ]
        models = sorted({a.draft.model for a in attempts if a.draft and a.draft.model})
        if last.check.passed and last.draft is not None:
            chosen = last
            status: Literal["verified", "unverified", "not_sure", "failed"] = (
                "not_sure" if last.draft.abstain else "verified"
            )
            note = (
                "Not sure: no supporting passage was found, so no answer is given."
                if status == "not_sure"
                else f"Verified: {last.check.summary}."
            )
        else:
            with_draft = [a for a in attempts if a.draft is not None]
            if not with_draft:
                chosen, status = last, "failed"
                note = f"Failed: no attempt produced a usable answer ({len(attempts)} tried)."
            else:
                chosen = max(with_draft, key=lambda a: (a.check.score, a.number))
                status = "unverified"
                note = (
                    f"UNVERIFIED: every one of {len(attempts)} attempt(s) failed its check. "
                    f"Showing attempt {chosen.number}, which failed: {chosen.check.summary}."
                )
        answer = chosen.draft.answer if chosen.draft else None
        artifacts = (
            {k: v for k, v in chosen.draft.artifacts.items() if k not in _HIDDEN_ARTIFACTS}
            if chosen.draft
            else {}
        )
        response = AskResponse(
            status=status,
            answer=answer,
            note=note,
            route=route,
            agent=route.label,
            check=chosen.check,
            attempts=summaries,
            artifacts=artifacts,
            models=models,
        )
        log.info(
            "answered", extra={"status": status, "agent": route.label, "attempts": len(attempts)}
        )
        return {"response": response}

    # edges -----------------------------------------------------------------
    def _after_route(self, state: TutorState) -> str:
        return state["route"].label

    def _after_verify(self, state: TutorState) -> str:
        attempts = state["attempts"]
        limit = state.get("max_attempts") or self.max_attempts
        if attempts[-1].check.passed or len(attempts) >= limit:
            return "respond"
        return state["route"].label

    def _build(self) -> Any:
        builder = StateGraph(TutorState)
        builder.add_node("router", self._route)
        for name in self.agents:
            builder.add_node(name, self._agent_node(name))
            builder.add_edge(name, "verify")
        builder.add_node("verify", self._verify)
        builder.add_node("respond", self._respond)
        builder.add_edge(START, "router")
        builder.add_conditional_edges("router", self._after_route, {n: n for n in self.agents})
        builder.add_conditional_edges(
            "verify", self._after_verify, {"respond": "respond", **{n: n for n in self.agents}}
        )
        builder.add_edge("respond", END)
        return builder.compile()

    # public API ------------------------------------------------------------
    def _initial(
        self,
        question: str,
        tests: list[str] | None,
        route: Route | None,
        max_attempts: int | None,
    ) -> TutorState:
        return {
            "question": question,
            "tests": tests or None,
            "forced_route": route,
            "max_attempts": max_attempts or self.max_attempts,
        }

    def ask(
        self,
        question: str,
        *,
        tests: list[str] | None = None,
        route: Route | None = None,
        max_attempts: int | None = None,
    ) -> AskResponse:
        final = self.graph.invoke(self._initial(question, tests, route, max_attempts))
        response: AskResponse = final["response"]
        return response

    def events(
        self,
        question: str,
        *,
        tests: list[str] | None = None,
        route: Route | None = None,
        max_attempts: int | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Progress events for streaming: route, attempt, check, then result."""
        state = self._initial(question, tests, route, max_attempts)
        for update in self.graph.stream(state, stream_mode="updates"):
            for node, data in update.items():
                if not data:
                    continue
                if node == "router":
                    yield "route", data["route"].model_dump()
                elif node == "verify":
                    attempt: Attempt = data["attempts"][-1]
                    yield (
                        "check",
                        {
                            "attempt": attempt.number,
                            "passed": attempt.check.passed,
                            "name": attempt.check.name,
                            "summary": attempt.check.summary,
                            "details": attempt.check.details,
                        },
                    )
                elif node == "respond":
                    yield "result", data["response"].model_dump()
                else:
                    yield (
                        "attempt",
                        {
                            "agent": node,
                            "drafted": data.get("draft") is not None,
                            "error": data.get("draft_error"),
                        },
                    )
