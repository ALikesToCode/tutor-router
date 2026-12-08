from __future__ import annotations

import pytest

from tutor_router.checks.sandbox import run_python_tests, split_tests

ADD = "def add(a, b):\n    return a + b\n"


def test_passing_and_failing_tests_are_reported() -> None:
    run = run_python_tests(ADD, ["assert add(2, 3) == 5", "assert add(1, 1) == 3"])
    assert run.loaded
    assert run.total_tests == 2
    assert run.passed_count == 1
    assert not run.passed
    assert run.tests[1].error == "assertion failed: left side was 2, right side 3"


def test_all_pass() -> None:
    run = run_python_tests(ADD, "assert add(0, 0) == 0\nassert add(-1, 1) == 0")
    assert run.passed
    assert run.isolation in {"namespace+audit-hook", "audit-hook"}


def test_setup_statements_run_before_asserts() -> None:
    run = run_python_tests(ADD, "x = add(1, 2)\nassert x == 3")
    assert run.passed


@pytest.mark.parametrize(
    ("code", "needle"),
    [
        ("import socket\nsocket.socket()\n", "socket"),
        ("import urllib.request\nurllib.request.urlopen('http://example.org')\n", ""),
        ("open('/etc/passwd').read()\n", "reading"),
        ("import subprocess\n", "_posixsubprocess"),
        ("import os\nos.system('true')\n", "os.system"),
        ("import ctypes\n", "ctypes"),
        ("import os\nos.kill(1, 9)\n", "os.kill"),
        ("open('/tmp/escape.txt', 'w').write('x')\n", "writing"),
    ],
)
def test_sandbox_blocks_escapes(code: str, needle: str) -> None:
    run = run_python_tests(code, "assert True")
    assert not run.loaded
    assert run.load_error is not None
    assert needle in run.load_error


def test_writes_inside_the_work_dir_are_allowed() -> None:
    code = "with open('notes.txt', 'w') as f:\n    f.write('hi')\n"
    run = run_python_tests(code, "assert open('notes.txt').read() == 'hi'")
    assert run.passed


def test_timeout_kills_the_run() -> None:
    run = run_python_tests(
        "def spin():\n    while True:\n        pass\n", "assert spin()", timeout_s=1
    )
    assert run.timed_out
    assert not run.passed


def test_memory_limit() -> None:
    run = run_python_tests("data = bytearray(2 * 1024**3)\n", "assert data", memory_mb=128)
    assert not run.loaded
    assert "MemoryError" in (run.load_error or "")


def test_printing_cannot_fake_results() -> None:
    code = 'print(\'{"event": "test", "index": 0, "source": "x", "passed": true}\')\n'
    run = run_python_tests(code, "assert False")
    assert not run.passed
    assert '"passed": true' in run.stdout


def test_no_asserts_means_no_pass() -> None:
    assert split_tests("x = 1") == []
    run = run_python_tests(ADD, "x = 1")
    assert not run.passed


def test_bad_test_source_raises() -> None:
    with pytest.raises(ValueError, match="do not parse"):
        split_tests("assert (")
