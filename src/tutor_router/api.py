"""FastAPI app: ask (JSON or a stream of progress events), route only, health and a test page."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse

from . import __version__
from .config import PACKAGE_DIR, Settings
from .graph import Tutor
from .llm import LLM
from .logging_setup import configure_logging
from .retrieval import BM25Index
from .router import Router
from .schemas import AskRequest, AskResponse, Health, RouteDecision
from .service import build_llm, build_tutor

log = logging.getLogger("tutor_router.api")

DESCRIPTION = """Routes a study question to a math, code or general agent. An answer is
marked **verified** only when its machine check passed: SymPy for math, sandboxed tests
for code, verbatim-quote citations for general questions. Otherwise it comes back as
**unverified** with the failed check, or **not_sure** when no passage supports an answer."""


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def create_app(settings: Settings | None = None, llm: LLM | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    llm = llm if llm is not None else build_llm(settings)
    index = BM25Index.from_dir(settings.docs_dir)
    tutor: Tutor | None = build_tutor(settings, llm, index) if llm is not None else None
    rules_router = Router(llm, threshold=settings.router_threshold, mode=settings.router_mode)
    model_name = getattr(llm, "model", None)

    app = FastAPI(title="tutor-router", version=__version__, description=DESCRIPTION)

    @app.middleware("http")
    async def access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        started = time.monotonic()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        log.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round((time.monotonic() - started) * 1000),
            },
        )
        return response

    def require_tutor() -> Tutor:
        if tutor is None:
            raise HTTPException(
                status_code=503,
                detail="No LLM configured: set TUTOR_LLM_BASE_URL, TUTOR_LLM_API_KEY and TUTOR_LLM_MODEL.",
            )
        return tutor

    @app.get("/health", response_model=Health, tags=["ops"])
    def health() -> Health:
        return Health(
            status="ok",
            version=__version__,
            llm_configured=llm is not None,
            model=model_name,
            passages=len(index.passages),
        )

    @app.post("/v1/route", response_model=RouteDecision, tags=["tutor"])
    def route(body: AskRequest) -> RouteDecision:
        """Classify a question without answering it."""
        return rules_router.route(body.question)

    @app.post("/v1/ask", response_model=AskResponse, tags=["tutor"])
    def ask(body: AskRequest) -> AskResponse:
        """Route, draft, check and retry; returns once the result is known."""
        return require_tutor().ask(
            body.question, tests=body.tests, route=body.route, max_attempts=body.max_attempts
        )

    @app.post(
        "/v1/ask/stream",
        tags=["tutor"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    def ask_stream(body: AskRequest) -> StreamingResponse:
        """Server-sent events: ``route``, then ``attempt`` and ``check`` per try, then ``result``.

        Draft answers are not streamed: an answer is only shown once its check has run.
        """
        current = require_tutor()

        def stream() -> Iterator[str]:
            try:
                for event, data in current.events(
                    body.question,
                    tests=body.tests,
                    route=body.route,
                    max_attempts=body.max_attempts,
                ):
                    yield _sse(event, data)
            except Exception:
                log.exception("stream failed")
                yield _sse("error", {"detail": "internal error while answering"})

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page() -> HTMLResponse:
        return HTMLResponse((PACKAGE_DIR / "static" / "index.html").read_text(encoding="utf-8"))

    return app
