"""Code agent: generated Python must pass assert tests in the sandbox."""

from __future__ import annotations

import ast
import re

from ..checks.sandbox import run_python_tests, split_tests
from ..llm import LLM, LLMError, extract_code_blocks
from ..schemas import CheckReport, Draft, Route
from .base import retry_note

CODE_PROMPT = """You help a student with a programming question. Answer in Python 3 using only \
the standard library (no third-party packages, no network, no files outside the working \
directory, no subprocesses). Your code is run against tests before the student sees it.

Reply in this format:
1. One or two sentences explaining the approach.
2. A ```python block with the solution: definitions only, no input() and no code that runs \
on import except constants.
3. The line "Tests:" followed by a ```python block of 3 to 6 plain assert statements that \
call the solution, covering normal cases and at least one edge case.

If the student asks what some code prints or why it fails, still write a small function that \
reproduces the behaviour, and tests that pin down the answer."""

USER_TESTS_NOTE = """

The student supplied these tests; your solution must pass them, and you should not write a \
Tests block of your own:
```python
{tests}
```"""


def _solution_and_tests(text: str) -> tuple[str, str | None, str]:
    blocks = extract_code_blocks(text)
    python_blocks = [
        b for b in blocks if b.info.split()[:1] in ([], ["python"], ["py"], ["python3"])
    ]
    if not python_blocks:
        raise LLMError("the reply has no ```python block")
    tests_block = next(
        (b for b in python_blocks[1:] if "test" in b.info or "test" in b.preceding_text.lower()),
        python_blocks[1] if len(python_blocks) > 1 else None,
    )
    solution_block = next(b for b in python_blocks if b is not tests_block)
    prose = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    prose = re.sub(r"(?im)^\s*tests?:\s*$", "", prose).strip()
    return solution_block.body, tests_block.body if tests_block else None, prose


class CodeAgent:
    name: Route = "code"

    def __init__(self, llm: LLM, *, timeout_s: float = 5.0, memory_mb: int = 256) -> None:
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
        user = question
        if tests:
            user += USER_TESTS_NOTE.format(tests="\n".join(tests))
        reply = self.llm.complete(
            [
                {"role": "system", "content": CODE_PROMPT},
                {"role": "user", "content": user + retry_note(feedback, previous_reply)},
            ]
        )
        code, model_tests, prose = _solution_and_tests(reply.text)
        if tests:
            test_source, origin = "\n".join(tests), "user"
        elif model_tests:
            test_source, origin = model_tests, "generated"
        else:
            test_source, origin = "", "missing"
        answer = (prose + "\n\n" if prose else "") + f"```python\n{code.rstrip()}\n```"
        return Draft(
            answer=answer,
            artifacts={
                "code": code,
                "tests": test_source,
                "tests_origin": origin,
                "raw": reply.text,
            },
            model=reply.model,
        )

    def check(self, draft: Draft, *, question: str, tests: list[str] | None = None) -> CheckReport:
        code = str(draft.artifacts.get("code", ""))
        test_source = str(draft.artifacts.get("tests", ""))
        origin = draft.artifacts.get("tests_origin", "missing")
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return CheckReport(
                name="sandbox-tests",
                passed=False,
                score=0.0,
                summary="the solution is not valid Python",
                details=[f"SyntaxError: {exc.msg} (line {exc.lineno})"],
            )
        try:
            asserts = split_tests(test_source)
        except ValueError as exc:
            return CheckReport(
                name="sandbox-tests", passed=False, score=0.0, summary=str(exc), details=[str(exc)]
            )
        if not asserts:
            return CheckReport(
                name="sandbox-tests",
                passed=False,
                score=0.0,
                summary="no assert tests to run, so the code cannot be checked",
                details=["give tests or ask again; the reply had no assert statements"],
            )
        run = run_python_tests(
            code, test_source, timeout_s=self.timeout_s, memory_mb=self.memory_mb
        )
        draft.artifacts["test_results"] = [
            {"test": t.source, "passed": t.passed, "error": t.error} for t in run.tests
        ]
        draft.artifacts["sandbox"] = {
            "isolation": run.isolation,
            "timed_out": run.timed_out,
            "duration_s": run.duration_s,
            "stdout": run.stdout[:1000],
        }
        details: list[str] = []
        if not run.loaded:
            details.append(f"the solution failed to load: {run.load_error}")
        details += [f"setup failed: {e}" for e in run.setup_errors]
        details += [f"FAILED {t.source} -> {t.error}" for t in run.tests if not t.passed]
        not_run = run.total_tests - len(run.tests)
        if run.timed_out:
            details.append(f"timed out after {self.timeout_s:g}s; {not_run} test(s) did not finish")
        summary = f"{run.passed_count}/{run.total_tests} {origin} tests passed in the sandbox"
        if origin == "generated":
            summary += " (tests written by the model; review them)"
        return CheckReport(
            name="sandbox-tests",
            passed=run.passed,
            score=run.passed_count / run.total_tests,
            summary=summary,
            details=details,
        )
