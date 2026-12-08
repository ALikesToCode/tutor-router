"""Command line: ``tutor-router serve`` runs the API; ``tutor-router ask`` answers once."""

from __future__ import annotations

import argparse
import json
import sys

from .config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tutor-router")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    ask = sub.add_parser("ask", help="answer one question and print the JSON result")
    ask.add_argument("question")
    ask.add_argument(
        "--test", action="append", dest="tests", help="an assert statement; repeatable"
    )
    ask.add_argument("--route", choices=["math", "code", "general"])
    route = sub.add_parser("route", help="classify one question (works without an LLM)")
    route.add_argument("question")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(settings), host=args.host, port=args.port, log_config=None)
        return 0

    from .logging_setup import configure_logging
    from .service import build_llm, build_tutor

    configure_logging(settings.log_level, json_logs=settings.log_json)
    llm = build_llm(settings)
    if args.command == "route":
        from .router import Router

        decision = Router(
            llm, threshold=settings.router_threshold, mode=settings.router_mode
        ).route(args.question)
        print(decision.model_dump_json(indent=2))
        return 0
    if llm is None:
        print("set TUTOR_LLM_BASE_URL, TUTOR_LLM_API_KEY and TUTOR_LLM_MODEL", file=sys.stderr)
        return 2
    result = build_tutor(settings, llm).ask(args.question, tests=args.tests, route=args.route)
    print(json.dumps(result.model_dump(), indent=2, default=str))
    return 0 if result.status in {"verified", "not_sure"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
