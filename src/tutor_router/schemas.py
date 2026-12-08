"""Pydantic models shared by the graph, the API and the evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Route = Literal["math", "code", "general"]
ROUTES: tuple[Route, ...] = ("math", "code", "general")
RouteSource = Literal["rules", "llm", "rules_fallback", "user"]
Status = Literal["verified", "unverified", "not_sure", "failed"]


class RouteDecision(BaseModel):
    label: Route
    confidence: float = Field(ge=0, le=1)
    source: RouteSource = Field(
        description="rules: the rule pre-filter was confident enough; llm: the LLM classifier "
        "decided; rules_fallback: the LLM call failed so the rule guess was used; user: forced."
    )
    scores: dict[str, float] = Field(description="Rule pre-filter probability per route.")
    reason: str = ""


class CheckReport(BaseModel):
    name: str = Field(description="Which check ran: sympy, sandbox-tests, citations or retrieval.")
    passed: bool
    score: float = Field(ge=0, le=1, description="Partial credit, used to pick the best attempt.")
    summary: str
    details: list[str] = Field(default_factory=list)


class Draft(BaseModel):
    """One attempt's answer before checking."""

    answer: str
    artifacts: dict[str, Any] = Field(default_factory=dict)
    model: str | None = None
    abstain: bool = False


class Attempt(BaseModel):
    number: int
    draft: Draft | None
    check: CheckReport
    error: str | None = None


class AttemptSummary(BaseModel):
    number: int
    passed: bool
    summary: str
    details: list[str] = Field(default_factory=list)
    model: str | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    tests: list[str] | None = Field(
        default=None,
        max_length=30,
        description="Optional assert statements for code questions, e.g. 'assert add(2, 3) == 5'.",
    )
    route: Route | None = Field(default=None, description="Skip the router and force an agent.")
    max_attempts: int | None = Field(default=None, ge=1, le=6)


class AskResponse(BaseModel):
    status: Status = Field(
        description="verified: the check passed. unverified: every attempt failed its check; the "
        "best attempt is returned with the failed check. not_sure: no supporting passage was "
        "found. failed: no attempt produced an answer."
    )
    answer: str | None
    note: str
    route: RouteDecision
    agent: Route
    check: CheckReport
    attempts: list[AttemptSummary]
    artifacts: dict[str, Any] = Field(default_factory=dict)
    models: list[str] = Field(default_factory=list)


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    llm_configured: bool
    model: str | None
    passages: int
