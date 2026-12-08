"""``tutor-eval``: re-run every number quoted in the README.

    tutor-eval routing --mode rules            # offline, deterministic
    tutor-eval checks                          # offline: do the checks accept right and reject wrong answers?
    tutor-eval routing --mode hybrid           # needs TUTOR_LLM_* settings
    tutor-eval routing --mode llm              # needs TUTOR_LLM_* settings
    tutor-eval agents                          # needs TUTOR_LLM_* settings

``--out FILE`` writes the full report as JSON; ``--compare FILE`` exits non-zero when
the freshly computed metrics differ from the ones stored in FILE.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

from ..config import Settings
from ..llm import LLM, OpenAICompatLLM
from ..logging_setup import configure_logging
from ..retrieval import BM25Index
from ..router import Router
from ..service import build_tutor
from .agents import agents_markdown, run_agents, self_test, self_test_markdown
from .common import RecordingLLM, compare_metrics, git_commit, load_jsonl, write_report
from .routing import evaluate_routing, routing_markdown

DEFAULT_ROUTING_SET = Path("eval/routing_set.jsonl")
DEFAULT_AGENT_SET = Path("eval/agent_set.jsonl")


def _llm(settings: Settings) -> RecordingLLM:
    if not settings.llm_configured:
        print(
            "this mode needs TUTOR_LLM_BASE_URL, TUTOR_LLM_API_KEY and TUTOR_LLM_MODEL",
            file=sys.stderr,
        )
        raise SystemExit(2)
    inner: LLM = OpenAICompatLLM.from_settings(settings)
    return RecordingLLM(inner)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tutor-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    routing = sub.add_parser("routing", help="router accuracy and confusion matrix")
    routing.add_argument("--mode", choices=["rules", "hybrid", "llm"], default="rules")
    routing.add_argument("--set", type=Path, default=DEFAULT_ROUTING_SET)
    checks = sub.add_parser("checks", help="offline self-test of the three checks")
    checks.add_argument("--set", type=Path, default=DEFAULT_AGENT_SET)
    agents = sub.add_parser("agents", help="full graph with a real model, route forced per task")
    agents.add_argument("--set", type=Path, default=DEFAULT_AGENT_SET)
    agents.add_argument("--only", choices=["math", "code", "general"], help="run one agent's tasks")
    for p in (routing, checks, agents):
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--out", type=Path, help="write the JSON report here")
        p.add_argument(
            "--compare", type=Path, help="fail if metrics differ from this stored report"
        )
    args = parser.parse_args(argv)

    settings = Settings()
    configure_logging("WARNING", json_logs=True)
    rows = load_jsonl(args.set)
    recorder: RecordingLLM | None = None
    report: dict[str, Any] = {
        "command": "tutor-eval " + " ".join(argv if argv is not None else sys.argv[1:]),
        "date_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": git_commit(),
        "dataset": str(args.set),
    }

    if args.command == "routing":
        recorder = _llm(settings) if args.mode != "rules" else None
        router = Router(recorder, threshold=settings.router_threshold, mode=args.mode)
        report["settings"] = {"mode": args.mode, "threshold": settings.router_threshold}
        metrics, results = evaluate_routing(rows, router, workers=args.workers)
        text = routing_markdown(metrics)
    elif args.command == "checks":
        index = BM25Index.from_dir(settings.docs_dir)
        metrics, results = self_test(rows, settings, index, workers=args.workers)
        text = self_test_markdown(metrics)
    else:
        recorder = _llm(settings)
        if args.only:
            rows = [r for r in rows if r["agent"] == args.only]
        tutor = build_tutor(settings, recorder)
        report["settings"] = {"max_attempts": settings.max_attempts}
        metrics, results = run_agents(rows, tutor, settings, workers=args.workers)
        text = agents_markdown(metrics)

    if recorder is not None:
        report["llm"] = {"configured_model": settings.llm_model, **recorder.summary()}
        text += f"\n\nLLM: configured model {settings.llm_model!r}; {recorder.summary()}"
    report["metrics"] = metrics
    report["results"] = results
    print(text)
    write_report(args.out, report)
    if args.compare:
        diffs = compare_metrics(args.compare, metrics)
        if diffs:
            print(
                "\nmetrics differ from " + str(args.compare) + ":\n  " + "\n  ".join(diffs),
                file=sys.stderr,
            )
            return 1
        print(f"\nmetrics match {args.compare}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
