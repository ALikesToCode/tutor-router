"""Router accuracy and confusion matrix on the labelled routing set."""

from __future__ import annotations

from collections import Counter
from typing import Any

from ..router import Router
from ..schemas import ROUTES, RouteDecision
from .common import pct, run_parallel


def evaluate_routing(
    rows: list[dict[str, Any]], router: Router, *, workers: int = 1
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    def one(row: dict[str, Any]) -> dict[str, Any]:
        decision: RouteDecision = router.route(row["question"])
        return {
            "id": row["id"],
            "label": row["label"],
            "ambiguous": row.get("ambiguous", False),
            "predicted": decision.label,
            "correct": decision.label == row["label"],
            "source": decision.source,
            "confidence": decision.confidence,
            "reason": decision.reason,
        }

    results = run_parallel(rows, one, workers)
    confusion = {gold: dict.fromkeys(ROUTES, 0) for gold in ROUTES}
    for r in results:
        confusion[r["label"]][r["predicted"]] += 1
    clear = [r for r in results if not r["ambiguous"]]
    amb = [r for r in results if r["ambiguous"]]
    sources = Counter(r["source"] for r in results)
    per_source = {
        s: {
            "n": sum(1 for r in results if r["source"] == s),
            "correct": sum(1 for r in results if r["source"] == s and r["correct"]),
        }
        for s in sorted(sources)
    }
    metrics = {
        "n": len(results),
        "correct": sum(r["correct"] for r in results),
        "accuracy": round(sum(r["correct"] for r in results) / len(results), 4),
        "clear_correct": sum(r["correct"] for r in clear),
        "clear_n": len(clear),
        "ambiguous_correct": sum(r["correct"] for r in amb),
        "ambiguous_n": len(amb),
        "confusion": confusion,
        "per_source": per_source,
        "per_label_recall": {
            label: round(confusion[label][label] / max(1, sum(confusion[label].values())), 4)
            for label in ROUTES
        },
    }
    return metrics, results


def routing_markdown(metrics: dict[str, Any]) -> str:
    lines = [
        f"accuracy: {pct(metrics['correct'], metrics['n'])}",
        f"clear questions: {pct(metrics['clear_correct'], metrics['clear_n'])}",
        f"ambiguous questions: {pct(metrics['ambiguous_correct'], metrics['ambiguous_n'])}",
        "",
        "| gold \\ predicted | " + " | ".join(ROUTES) + " |",
        "|---|" + "---:|" * len(ROUTES),
    ]
    for gold in ROUTES:
        row = metrics["confusion"][gold]
        lines.append(f"| {gold} | " + " | ".join(str(row[p]) for p in ROUTES) + " |")
    lines.append("")
    for source, data in metrics["per_source"].items():
        lines.append(f"decided by {source}: {pct(data['correct'], data['n'])} correct")
    return "\n".join(lines)
