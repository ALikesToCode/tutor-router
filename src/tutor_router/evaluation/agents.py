"""Check quality offline (known right and wrong answers) and agent pass rates with a real model."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..agents.general import GeneralAgent
from ..checks.math_check import check_math, match_math_reference
from ..checks.sandbox import run_python_tests
from ..config import Settings
from ..graph import Tutor
from ..llm import ScriptedLLM
from ..retrieval import BM25Index
from ..schemas import ROUTES, Draft
from .common import pct, run_parallel

# --- offline: does each check accept right answers and reject wrong ones? ---------


def _general_draft(row: dict[str, Any], case: dict[str, Any], agent: GeneralAgent) -> Draft:
    hits = agent.index.search(row["question"], agent.top_k)
    retrieved = [{"id": h.passage.id, "title": h.passage.title, "score": h.score} for h in hits]
    return Draft(
        answer=case["answer"], artifacts={"citations": case["citations"], "retrieved": retrieved}
    )


def self_test(
    rows: list[dict[str, Any]], settings: Settings, index: BM25Index, *, workers: int = 1
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    general = GeneralAgent(
        ScriptedLLM([]),
        index,
        top_k=settings.retrieval_top_k,
        min_score=settings.retrieval_min_score,
    )

    def passes(row: dict[str, Any], case: Any) -> bool:
        agent = row["agent"]
        if agent == "math":
            return bool(
                check_math(
                    case, timeout_s=settings.math_timeout_s, memory_mb=settings.math_memory_mb
                )["passed"]
            )
        if agent == "code":
            run = run_python_tests(
                case,
                row["hidden_tests"],
                timeout_s=settings.sandbox_timeout_s,
                memory_mb=settings.sandbox_memory_mb,
            )
            return run.passed
        draft = _general_draft(row, case, general)
        return general.check(draft, question=row["question"]).passed

    jobs: list[tuple[dict[str, Any], str, Any]] = []
    for row in rows:
        test = row.get("self_test")
        if not test:
            continue
        jobs.append((row, "correct", test["correct"]))
        jobs += [(row, "wrong", wrong) for wrong in test["wrong"]]

    def one(job: tuple[dict[str, Any], str, Any]) -> dict[str, Any]:
        row, kind, case = job
        passed = passes(row, case)
        ok = passed if kind == "correct" else not passed
        return {
            "id": row["id"],
            "agent": row["agent"],
            "case": kind,
            "check_passed": passed,
            "as_expected": ok,
        }

    results = run_parallel(jobs, one, workers)

    # Retrieval alone: does the expected note come back, and is an off-topic question caught?
    retrieval: dict[str, Any] = {
        "answerable_n": 0,
        "expected_doc_in_top_k": 0,
        "unanswerable_n": 0,
        "abstained_by_retrieval": 0,
    }
    for row in rows:
        if row["agent"] != "general":
            continue
        hits = index.search(row["question"], settings.retrieval_top_k)
        if row["reference"]["answerable"]:
            retrieval["answerable_n"] += 1
            docs = {h.passage.doc for h in hits}
            retrieval["expected_doc_in_top_k"] += bool(docs & set(row["reference"]["docs"]))
        else:
            retrieval["unanswerable_n"] += 1
            retrieval["abstained_by_retrieval"] += (
                not hits or hits[0].score < settings.retrieval_min_score
            )

    metrics: dict[str, Any] = {"retrieval": retrieval}
    for agent in ROUTES:
        mine = [r for r in results if r["agent"] == agent]
        correct = [r for r in mine if r["case"] == "correct"]
        wrong = [r for r in mine if r["case"] == "wrong"]
        metrics[agent] = {
            "correct_accepted": sum(r["as_expected"] for r in correct),
            "correct_n": len(correct),
            "wrong_rejected": sum(r["as_expected"] for r in wrong),
            "wrong_n": len(wrong),
        }
    return metrics, results


def self_test_markdown(metrics: dict[str, Any]) -> str:
    lines = [
        "| agent | check | right answers accepted | wrong answers rejected |",
        "|---|---|---:|---:|",
    ]
    names = {"math": "SymPy", "code": "sandbox + hidden tests", "general": "quotes + coverage"}
    for agent in ROUTES:
        m = metrics[agent]
        lines.append(
            f"| {agent} | {names[agent]} | {pct(m['correct_accepted'], m['correct_n'])} | "
            f"{pct(m['wrong_rejected'], m['wrong_n'])} |"
        )
    r = metrics["retrieval"]
    lines += [
        "",
        f"retrieval: expected note in top results for {pct(r['expected_doc_in_top_k'], r['answerable_n'])} answerable questions; "
        f"{pct(r['abstained_by_retrieval'], r['unanswerable_n'])} off-topic questions stopped by the score threshold alone",
    ]
    return "\n".join(lines)


# --- online: run the full graph with a real model ----------------------------------


def _reference_correct(
    row: dict[str, Any], status: str, artifacts: dict[str, Any], settings: Settings
) -> bool:
    agent = row["agent"]
    if agent == "general":
        if not row["reference"]["answerable"]:
            return status == "not_sure"
        cited = set(artifacts.get("grounding", {}).get("verified_citations", []))
        return any(c.split("#")[0] in row["reference"]["docs"] for c in cited)
    if agent == "math":
        formal = artifacts.get("formal")
        if not formal:
            return False
        return match_math_reference(formal, row["reference"], timeout_s=settings.math_timeout_s)
    code = artifacts.get("code")
    if not code:
        return False
    run = run_python_tests(
        code,
        row["hidden_tests"],
        timeout_s=settings.sandbox_timeout_s,
        memory_mb=settings.sandbox_memory_mb,
    )
    return run.passed


def run_agents(
    rows: list[dict[str, Any]], tutor: Tutor, settings: Settings, *, workers: int = 1
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def one(row: dict[str, Any]) -> dict[str, Any]:
        result = tutor.ask(row["question"], route=row["agent"])
        correct = result.answer is not None and _reference_correct(
            row, result.status, result.artifacts, settings
        )
        return {
            "id": row["id"],
            "agent": row["agent"],
            "status": result.status,
            "attempts": len(result.attempts),
            "first_try_passed": bool(result.attempts) and result.attempts[0].passed,
            "check": result.check.summary,
            "attempt_checks": [
                {"passed": a.passed, "summary": a.summary, "details": a.details[:5]}
                for a in result.attempts
            ],
            "matches_reference": correct,
            "models": result.models,
        }

    results = run_parallel(rows, one, workers)
    metrics: dict[str, Any] = {}
    for agent in ROUTES:
        mine = [r for r in results if r["agent"] == agent]
        status = Counter(r["status"] for r in mine)
        verified = [r for r in mine if r["status"] in {"verified", "not_sure"}]
        unverified = [r for r in mine if r["status"] == "unverified"]
        metrics[agent] = {
            "n": len(mine),
            "status": dict(status),
            "check_passed": len(verified),
            "first_try_passed": sum(r["first_try_passed"] for r in mine),
            "mean_attempts": round(sum(r["attempts"] for r in mine) / max(1, len(mine)), 2),
            "passed_and_matches_reference": sum(r["matches_reference"] for r in verified),
            "unverified_but_matches_reference": sum(r["matches_reference"] for r in unverified),
            "unverified_n": len(unverified),
        }
    return metrics, results


def agents_markdown(metrics: dict[str, Any]) -> str:
    lines = [
        "| agent | check passed | passed on first try | mean attempts | passed answers that match the reference | unverified answers that match the reference |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for agent in ROUTES:
        m = metrics[agent]
        lines.append(
            f"| {agent} | {pct(m['check_passed'], m['n'])} | {pct(m['first_try_passed'], m['n'])} | "
            f"{m['mean_attempts']} | {pct(m['passed_and_matches_reference'], m['check_passed'])} | "
            f"{pct(m['unverified_but_matches_reference'], m['unverified_n'])} |"
        )
    lines.append("")
    for agent in ROUTES:
        lines.append(f"{agent} statuses: {metrics[agent]['status']}")
    return "\n".join(lines)
