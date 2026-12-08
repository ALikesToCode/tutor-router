"""Run generated Python code against assert-style tests in a locked-down subprocess."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

_JAIL_SOURCE = Path(__file__).with_name("_jail.py").read_text(encoding="utf-8")

# Appended to the jail source to form the runner script. Results go to an inherited
# descriptor, outside the writable work dir, with a per-run nonce prefix so prints
# from the solution cannot be mistaken for results.
_RUNNER_SOURCE = r"""

def _runner_main() -> None:
    import ast
    import json
    import os
    import signal
    import sys

    cfg = json.loads(sys.stdin.readline())
    nonce = cfg["nonce"]
    results_fd = cfg["results_fd"]

    def emit(obj):
        os.write(results_fd, (nonce + json.dumps(obj) + "\n").encode())

    def short(value, limit=200):
        text = repr(value)
        return text if len(text) <= limit else text[:limit] + "..."

    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    with open("solution.py", encoding="utf-8") as f:
        solution = f.read()
    with open("tests.py", encoding="utf-8") as f:
        tests = f.read()
    isolation = lockdown(
        memory_mb=cfg["memory_mb"], cpu_seconds=cfg["cpu_seconds"], write_root=os.getcwd()
    )
    emit({"event": "start", "isolation": isolation})

    namespace = {"__name__": "solution"}
    try:
        exec(compile(solution, "solution.py", "exec"), namespace)
    except BaseException as exc:  # noqa: BLE001 - report anything the solution raises
        emit({"event": "load", "ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]})
        return
    emit({"event": "load", "ok": True})

    index = 0
    for stmt in ast.parse(tests, "tests.py").body:
        source = ast.get_source_segment(tests, stmt) or ast.unparse(stmt)
        module = ast.Module(body=[stmt], type_ignores=[])
        if not isinstance(stmt, ast.Assert):
            try:
                exec(compile(module, "tests.py", "exec"), namespace)
            except BaseException as exc:  # noqa: BLE001
                emit({"event": "setup", "source": source, "error": f"{type(exc).__name__}: {exc}"[:500]})
            continue
        error = None
        try:
            exec(compile(module, "tests.py", "exec"), namespace)
        except AssertionError:
            error = "assertion failed"
            test = stmt.test
            if isinstance(test, ast.Compare) and len(test.ops) == 1:
                try:
                    left = eval(compile(ast.Expression(test.left), "tests.py", "eval"), namespace)
                    right = eval(
                        compile(ast.Expression(test.comparators[0]), "tests.py", "eval"), namespace
                    )
                    error = f"assertion failed: left side was {short(left)}, right side {short(right)}"
                except BaseException:  # noqa: BLE001
                    pass
        except BaseException as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"[:500]
        emit({"event": "test", "index": index, "source": source, "passed": error is None, "error": error})
        index += 1


_runner_main()
"""


@dataclass(frozen=True)
class TestOutcome:
    source: str
    passed: bool
    error: str | None = None


@dataclass
class SandboxRun:
    loaded: bool
    load_error: str | None
    tests: list[TestOutcome]
    total_tests: int
    timed_out: bool
    isolation: str
    stdout: str
    stderr: str
    returncode: int | None
    duration_s: float
    setup_errors: list[str] = field(default_factory=list)

    @property
    def passed_count(self) -> int:
        return sum(1 for t in self.tests if t.passed)

    @property
    def passed(self) -> bool:
        return (
            self.loaded
            and not self.timed_out
            and self.total_tests > 0
            and self.passed_count == self.total_tests
            and not self.setup_errors
        )


def split_tests(tests: str | list[str]) -> list[str]:
    """Return the assert statements in a test source. Raises ``ValueError`` if it doesn't parse."""
    source = tests if isinstance(tests, str) else "\n".join(tests)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"tests do not parse: {exc.msg} (line {exc.lineno})") from exc
    return [
        ast.get_source_segment(source, stmt) or ast.unparse(stmt)
        for stmt in tree.body
        if isinstance(stmt, ast.Assert)
    ]


def _read(path: Path, limit: int = 4000) -> str:
    try:
        with path.open("rb") as f:
            data = f.read(limit + 1)
    except OSError:
        return ""
    text = data[:limit].decode("utf-8", errors="replace")
    return text + ("\n[output truncated]" if len(data) > limit else "")


def run_python_tests(
    solution: str,
    tests: str | list[str],
    *,
    timeout_s: float = 5.0,
    memory_mb: int = 256,
) -> SandboxRun:
    """Execute ``solution`` then each assert in ``tests`` inside the sandbox."""
    tests_source = tests if isinstance(tests, str) else "\n".join(tests)
    asserts = split_tests(tests_source)
    nonce = secrets.token_hex(16)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tutor-sandbox-") as tmp:
        root = Path(tmp)
        work = root / "work"
        work.mkdir()
        (work / "solution.py").write_text(solution, encoding="utf-8")
        (work / "tests.py").write_text(tests_source, encoding="utf-8")
        runner = root / "runner.py"
        runner.write_text(_JAIL_SOURCE + _RUNNER_SOURCE, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONHASHSEED": "0",
            "HOME": str(work),
            "TMPDIR": str(work),
        }
        cfg: dict[str, object] = {
            "nonce": nonce,
            "memory_mb": memory_mb,
            "cpu_seconds": math.ceil(timeout_s) + 1,
        }
        timed_out = False
        with (
            (root / "stdout.txt").open("wb") as out,
            (root / "stderr.txt").open("wb") as err,
            (root / "results.jsonl").open("wb") as results,
        ):
            cfg["results_fd"] = results.fileno()
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", str(runner)],
                cwd=work,
                env=env,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=err,
                pass_fds=(results.fileno(),),
                start_new_session=True,
            )
            try:
                proc.communicate(input=(json.dumps(cfg) + "\n").encode(), timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        duration = time.monotonic() - started
        events = []
        for line in (
            (root / "results.jsonl").read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            if line.startswith(nonce):
                try:
                    events.append(json.loads(line[len(nonce) :]))
                except ValueError:
                    continue
        stdout = _read(root / "stdout.txt")
        stderr = _read(root / "stderr.txt")

    isolation = "unknown"
    loaded = False
    load_error: str | None = None
    outcomes: list[TestOutcome] = []
    setup_errors: list[str] = []
    for event in events:
        kind = event.get("event")
        if kind == "start":
            isolation = str(event.get("isolation", "unknown"))
        elif kind == "load":
            loaded = bool(event.get("ok"))
            load_error = event.get("error")
        elif kind == "setup":
            setup_errors.append(f"{event.get('source')}: {event.get('error')}")
        elif kind == "test":
            outcomes.append(
                TestOutcome(str(event.get("source")), bool(event.get("passed")), event.get("error"))
            )
    if not loaded and load_error is None:
        if timed_out:
            load_error = f"timed out after {timeout_s:g}s"
        else:
            tail = stderr.strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            load_error = f"sandbox exited before the solution loaded: {tail[0]}"
    return SandboxRun(
        loaded=loaded,
        load_error=load_error,
        tests=outcomes,
        total_tests=len(asserts),
        timed_out=timed_out,
        isolation=isolation,
        stdout=stdout,
        stderr=stderr,
        returncode=proc.returncode,
        duration_s=round(duration, 3),
        setup_errors=setup_errors,
    )
