"""The interface each specialist implements: draft an answer, then check it."""

from __future__ import annotations

from typing import Protocol

from ..schemas import CheckReport, Draft, Route


class Agent(Protocol):
    name: Route

    def draft(
        self,
        question: str,
        *,
        tests: list[str] | None,
        feedback: str | None,
        previous: Draft | None,
    ) -> Draft:
        """Produce one attempt. Raises ``LLMError`` when the model call fails."""
        ...

    def check(self, draft: Draft, *, question: str, tests: list[str] | None) -> CheckReport:
        """Run the agent's machine check on a draft. Never raises."""
        ...


def retry_note(feedback: str | None, previous_reply: str | None) -> str:
    if not feedback:
        return ""
    shown = (previous_reply or "").strip()
    if len(shown) > 3000:
        shown = shown[:3000] + "\n[truncated]"
    return (
        "\n\nYour previous reply failed its check.\n"
        f"Previous reply:\n{shown}\n\nWhat the check found:\n{feedback}\n\n"
        "Fix the problem and reply again in the same format."
    )
