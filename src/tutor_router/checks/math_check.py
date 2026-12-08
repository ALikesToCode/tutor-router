"""Parent side of the SymPy checker: run the worker in a child process with a timeout."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
from typing import Any


def run_math_worker(
    request: dict[str, Any], *, timeout_s: float = 20.0, memory_mb: int = 1024
) -> dict[str, Any]:
    payload = dict(request, memory_mb=memory_mb, cpu_seconds=math.ceil(timeout_s) + 1)
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONHASHSEED": "0"}
    proc = subprocess.Popen(
        [sys.executable, "-I", "-B", "-m", "tutor_router.checks.math_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(json.dumps(payload).encode(), timeout=timeout_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return {
            "passed": False,
            "error": f"the SymPy check timed out after {timeout_s:g}s",
            "details": [f"the SymPy check timed out after {timeout_s:g}s"],
        }
    try:
        result = json.loads(out.decode("utf-8", errors="replace") or "null")
    except ValueError:
        result = None
    if not isinstance(result, dict):
        tail = err.decode("utf-8", errors="replace").strip().splitlines()[-1:] or ["no output"]
        return {
            "passed": False,
            "error": f"checker crashed: {tail[0][:300]}",
            "details": ["checker crashed"],
        }
    return result


def check_math(
    task: dict[str, Any], *, timeout_s: float = 20.0, memory_mb: int = 1024
) -> dict[str, Any]:
    return run_math_worker({"op": "check", "task": task}, timeout_s=timeout_s, memory_mb=memory_mb)


def match_math_reference(
    task: dict[str, Any],
    reference: dict[str, Any],
    *,
    timeout_s: float = 20.0,
    memory_mb: int = 1024,
) -> bool:
    result = run_math_worker(
        {"op": "match_reference", "task": task, "reference": reference},
        timeout_s=timeout_s,
        memory_mb=memory_mb,
    )
    return bool(result.get("match"))
