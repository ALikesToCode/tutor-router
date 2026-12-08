from __future__ import annotations

import json
from pathlib import Path

import pytest

from tutor_router.config import Settings

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # No env file and no LLM: every test injects a ScriptedLLM explicitly.
    # Rules-only routing keeps scripted replies for the agents; hybrid routing is
    # covered in test_router.py.
    return Settings(
        _env_file=None, router_mode="rules", log_json=True, max_attempts=3, math_timeout_s=60
    )


def math_reply(**fields: object) -> str:
    return json.dumps(fields)


def code_reply(solution: str, tests: str | None) -> str:
    text = f"Here is the approach.\n\n```python\n{solution}\n```\n"
    if tests is not None:
        text += f"\nTests:\n```python\n{tests}\n```\n"
    return text
