"""Shared helpers for the evaluation commands."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..llm import LLM, Completion, LLMError, Message


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def run_parallel[T, R](items: Iterable[T], fn: Callable[[T], R], workers: int) -> list[R]:
    items = list(items)
    if workers <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


@dataclass
class RecordingLLM:
    """Wraps an LLM and counts calls, errors and the model each response names.

    Evaluation runs only: a rate-limited call (HTTP 429, no output produced) is retried
    after a pause, up to ``rate_limit_retries`` times, so that free-tier quotas measure
    as waiting time rather than as wrong answers. Every retry is counted in the report.
    """

    inner: LLM
    rate_limit_retries: int = 3
    rate_limit_wait_s: float = 20.0
    calls: int = 0
    errors: int = 0
    rate_limit_retried: int = 0
    models: Counter[str] = field(default_factory=Counter)
    seconds: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> Completion:
        started = time.monotonic()
        for attempt in range(self.rate_limit_retries + 1):
            try:
                result = self.inner.complete(messages, max_tokens=max_tokens)
                break
            except LLMError as exc:
                if "429" in str(exc) and attempt < self.rate_limit_retries:
                    with self._lock:
                        self.rate_limit_retried += 1
                    time.sleep(self.rate_limit_wait_s * (attempt + 1))
                    continue
                with self._lock:
                    self.calls += 1
                    self.errors += 1
                    self.seconds += time.monotonic() - started
                raise
        with self._lock:
            self.calls += 1
            self.models[result.model] += 1
            self.seconds += time.monotonic() - started
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "rate_limit_retries": self.rate_limit_retried,
            "models": dict(self.models.most_common()),
            "seconds_incl_waits": round(self.seconds, 1),
        }


def pct(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})" if denominator else "0/0"


def write_report(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


def compare_metrics(path: Path, metrics: dict[str, Any]) -> list[str]:
    """Differences between freshly computed metrics and those stored in a report file."""
    stored = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    fresh = json.loads(json.dumps(metrics, default=str))
    return [
        f"{key}: stored {stored.get(key)!r}, now {fresh.get(key)!r}"
        for key in sorted(set(stored) | set(fresh))
        if stored.get(key) != fresh.get(key)
    ]
