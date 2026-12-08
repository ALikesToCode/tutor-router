from __future__ import annotations

import json

from conftest import math_reply
from fastapi.testclient import TestClient

from tutor_router.api import create_app
from tutor_router.config import Settings
from tutor_router.llm import ScriptedLLM

GOOD = math_reply(task="evaluate", expression="17*23", answer="391", final_answer="391")


def test_health_without_llm(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is False
    assert body["passages"] > 0


def test_ask_needs_llm(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    response = client.post("/v1/ask", json={"question": "What is 17 * 23?"})
    assert response.status_code == 503


def test_route_works_without_llm(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    body = client.post(
        "/v1/route", json={"question": "Write a Python function to merge two lists"}
    ).json()
    assert body["label"] == "code"


def test_ask_returns_checked_answer(settings: Settings) -> None:
    client = TestClient(create_app(settings, ScriptedLLM([GOOD])))
    response = client.post("/v1/ask", json={"question": "What is 17 * 23?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "verified"
    assert body["check"]["passed"] is True
    assert response.headers["x-request-id"]


def test_ask_validates_input(settings: Settings) -> None:
    client = TestClient(create_app(settings, ScriptedLLM([])))
    assert client.post("/v1/ask", json={"question": ""}).status_code == 422
    assert client.post("/v1/ask", json={"question": "hi", "route": "poetry"}).status_code == 422


def test_stream_sends_server_sent_events(settings: Settings) -> None:
    client = TestClient(create_app(settings, ScriptedLLM([GOOD])))
    with client.stream("POST", "/v1/ask/stream", json={"question": "What is 17 * 23?"}) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        text = "".join(response.iter_text())
    chunks = [c for c in text.split("\n\n") if c.strip()]
    names = [c.splitlines()[0].removeprefix("event: ") for c in chunks]
    assert names == ["route", "attempt", "check", "result"]
    result = json.loads(chunks[-1].splitlines()[1].removeprefix("data: "))
    assert result["status"] == "verified"


def test_openapi_and_page(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/v1/ask", "/v1/ask/stream", "/v1/route"} <= set(paths)
    assert "tutor-router" in client.get("/").text
