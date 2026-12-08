"""SymPy checks, run as ``python -I -m tutor_router.checks.math_worker`` in a child process.

Reads one JSON request on stdin and writes one JSON result on stdout. It runs in a
separate process so a slow ``simplify`` can be killed and so parsing model output
cannot touch the server process. Expressions are also screened by a whitelist
before SymPy parses them, because ``parse_expr`` evaluates Python.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import tempfile
from collections.abc import Iterable
from typing import Any

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from ._jail import lockdown

_TRANSFORMS = (*standard_transformations, implicit_multiplication_application, convert_xor)
_FUNCTIONS: dict[str, Any] = {
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "cot": sympy.cot,
    "sec": sympy.sec,
    "csc": sympy.csc,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "arcsin": sympy.asin,
    "arccos": sympy.acos,
    "arctan": sympy.atan,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "exp": sympy.exp,
    "log": sympy.log,
    "ln": sympy.log,
    "sqrt": sympy.sqrt,
    "cbrt": sympy.cbrt,
    "root": sympy.root,
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
    "factorial": sympy.factorial,
    "binomial": sympy.binomial,
    "floor": sympy.floor,
    "ceiling": sympy.ceiling,
    "gcd": sympy.gcd,
    "lcm": sympy.lcm,
    "Rational": sympy.Rational,
}
_CONSTANTS: dict[str, Any] = {"pi": sympy.pi, "E": sympy.E, "I": sympy.I, "oo": sympy.oo}
_PARSER_NAMES: dict[str, Any] = {
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
    "Symbol": sympy.Symbol,
    "__builtins__": {},
}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s]*$")
_SYMBOL_NAME = re.compile(r"^[A-Za-z](?:[A-Za-z0-9]{0,2}|_[0-9]{1,2})$")
_TOL = 1e-6


class CheckError(ValueError):
    """The model's formal answer could not be parsed or checked."""


def parse(text: object, variables: Iterable[str] = ()) -> sympy.Expr:
    if isinstance(text, (int, float)):
        text = repr(text)
    if not isinstance(text, str) or not text.strip():
        raise CheckError(f"expected an expression string, got {text!r}")
    if len(text) > 400:
        raise CheckError("expression is longer than 400 characters")
    if (
        not _ALLOWED_CHARS.match(text)
        or "__" in text
        or re.search(r"(?<![0-9])\.|\.(?![0-9])", text)
    ):
        raise CheckError(f"expression has characters outside the math whitelist: {text!r}")
    declared = set(variables)
    local: dict[str, Any] = {}
    for name in set(_IDENT.findall(text)):
        if name in declared:
            local[name] = sympy.Symbol(name)
        elif name in _FUNCTIONS:
            local[name] = _FUNCTIONS[name]
        elif name in _CONSTANTS:
            local[name] = _CONSTANTS[name]
        elif name == "e":
            local[name] = sympy.E
        elif _SYMBOL_NAME.match(name):
            local[name] = sympy.Symbol(name)
        else:
            raise CheckError(f"unknown name {name!r} in {text!r}")
    try:
        value = parse_expr(
            text, local_dict=local, global_dict=dict(_PARSER_NAMES), transformations=_TRANSFORMS
        )
    except Exception as exc:  # SymPy raises many types on bad input
        raise CheckError(f"could not parse {text!r}: {type(exc).__name__}") from exc
    if not isinstance(value, sympy.Basic):
        raise CheckError(f"{text!r} is not a math expression")
    return value


def parse_equation(text: object, variables: Iterable[str]) -> sympy.Expr:
    """``lhs = rhs`` (or a bare expression meaning ``= 0``) as ``lhs - rhs``."""
    if not isinstance(text, str):
        raise CheckError(f"expected an equation string, got {text!r}")
    parts = text.replace("==", "=").split("=")
    if len(parts) == 1:
        return parse(parts[0], variables)
    if len(parts) != 2:
        raise CheckError(f"equation must have exactly one '=': {text!r}")
    return parse(parts[0], variables) - parse(parts[1], variables)


def _numeric(value: sympy.Basic) -> complex | None:
    try:
        number = complex(sympy.N(value, 30))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None
    if number != number or abs(number) == float("inf"):
        return None
    return number


def _fmt_num(value: complex) -> str:
    if abs(value.imag) <= _TOL * max(1.0, abs(value.real)):
        return f"{value.real:.6g}"
    return f"{value:.6g}"


def _close(a: complex, b: complex) -> bool:
    return abs(a - b) <= _TOL * max(1.0, abs(a), abs(b))


def equivalent(a: sympy.Expr, b: sympy.Expr, *, seed: int = 7) -> tuple[bool, str]:
    """Numeric comparison at random points first, then a symbolic proof when it agrees."""
    diff = a - b
    symbols = sorted(diff.free_symbols | a.free_symbols | b.free_symbols, key=str)
    rng = random.Random(seed)
    checked = 0
    for _ in range(12):
        point = {s: sympy.Rational(rng.randint(21, 199), 100) for s in symbols}
        av, bv = _numeric(a.subs(point)), _numeric(b.subs(point))
        if av is None or bv is None:
            continue
        if not _close(av, bv):
            where = ", ".join(f"{s}={v}" for s, v in point.items()) or "constant"
            return False, f"differs at {where}: {_fmt_num(av)} vs {_fmt_num(bv)}"
        checked += 1
        if checked >= 6 or not symbols:
            break
    if checked == 0:
        return False, "could not evaluate either side numerically"
    try:
        if sympy.simplify(diff) == 0:
            return True, "symbolic"
    except Exception:  # simplify can fail on odd input; numeric evidence still stands
        pass
    return True, f"numeric at {checked} random point(s)"


def _solution_dicts(raw: object, variables: list[str]) -> list[dict[str, sympy.Expr]]:
    if not isinstance(raw, list):
        raise CheckError("solutions must be a list")
    out: list[dict[str, sympy.Expr]] = []
    for item in raw:
        if isinstance(item, dict):
            out.append({str(k): parse(v, variables) for k, v in item.items()})
        elif len(variables) == 1:
            out.append({variables[0]: parse(item, variables)})
        else:
            raise CheckError("with several variables each solution must be an object")
    return out


def _is_real(value: sympy.Expr) -> bool:
    number = _numeric(value)
    return number is not None and abs(number.imag) <= _TOL * max(1.0, abs(number.real))


def check_solve(task: dict[str, Any]) -> dict[str, Any]:
    variables = [str(v) for v in task.get("variables") or ["x"]]
    raw_equations = task.get("equations") or ([task["equation"]] if task.get("equation") else [])
    if not raw_equations:
        raise CheckError("solve needs at least one equation")
    equations = [parse_equation(e, variables) for e in raw_equations]
    claimed = _solution_dicts(task.get("solutions", []), variables)
    symbols = {v: sympy.Symbol(v) for v in variables}
    details: list[str] = []
    ok = True
    for solution in claimed:
        missing = [v for v in variables if v not in solution]
        if missing:
            ok = False
            details.append(f"solution {solution} gives no value for {', '.join(missing)}")
            continue
        subs = {symbols[v]: solution[v] for v in variables}
        for raw, eq in zip(raw_equations, equations, strict=True):
            residual = eq.subs(subs)
            value = _numeric(residual)
            scale = max([1.0] + [abs(x) for x in map(_numeric, solution.values()) if x is not None])
            if value is None or abs(value) > _TOL * scale:
                exact = sympy.simplify(residual) == 0 if value is None else False
                if not exact:
                    ok = False
                    shown = "undefined" if value is None else _fmt_num(value)
                    details.append(f"{_fmt(solution)} does not satisfy {raw} (residual {shown})")
    if ok and claimed:
        details.append(f"all {len(claimed)} solution(s) satisfy every equation")

    # Completeness: compare with SymPy's own solutions when it finds a finite set.
    complete: bool | None = None
    try:
        reference = sympy.solve(equations, [symbols[v] for v in variables], dict=True)
    except Exception:
        reference = None
    if isinstance(reference, list):
        want_real = all(_is_real(val) for sol in claimed for val in sol.values())
        expected = [
            sol for sol in reference if not want_real or all(_is_real(val) for val in sol.values())
        ]
        parametric = any(not all(symbols[v] in sol for v in variables) for sol in reference)
        if not parametric:
            unmatched = [
                sol for sol in expected if not any(_same_solution(sol, c, symbols) for c in claimed)
            ]
            complete = not unmatched
            if unmatched:
                ok = False
                shown = "; ".join(
                    _fmt({str(k): v for k, v in sol.items()}) for sol in unmatched[:3]
                )
                details.append(f"missing solution(s): {shown}")
            elif not claimed:
                details.append("SymPy also finds no " + ("real " if want_real else "") + "solution")
            else:
                details.append("the set is complete: it matches the solutions SymPy finds")
    if not claimed and complete is not True:
        ok = False
        details.append("no solutions given and SymPy could not confirm that none exist")
    if complete is None and claimed:
        details.append("completeness not checked: SymPy found no finite solution set to compare")
    return {"passed": ok, "method": "substitution", "details": details, "complete": complete}


def _same_solution(
    reference: dict[Any, Any], claimed: dict[str, sympy.Expr], symbols: dict[str, sympy.Symbol]
) -> bool:
    for name, symbol in symbols.items():
        if name not in claimed or symbol not in reference:
            return False
        a, b = _numeric(reference[symbol]), _numeric(claimed[name])
        if a is None or b is None:
            if sympy.simplify(reference[symbol] - claimed[name]) != 0:
                return False
        elif not _close(a, b):
            return False
    return True


def _fmt(solution: dict[str, Any]) -> str:
    return ", ".join(f"{k} = {v}" for k, v in solution.items())


def _var(task: dict[str, Any]) -> tuple[list[str], sympy.Symbol]:
    variables = [str(v) for v in task.get("variables") or ["x"]]
    return variables, sympy.Symbol(variables[0])


def check_task(task: dict[str, Any]) -> dict[str, Any]:
    kind = str(task.get("task", "")).lower()
    if kind == "solve":
        return check_solve(task)
    variables, x = _var(task)
    expression = parse(task.get("expression"), variables)
    if kind in {"derivative", "differentiate"}:
        order = int(task.get("order") or 1)
        answer = parse(task.get("answer"), variables)
        ok, method = equivalent(sympy.diff(expression, x, order), answer)
        detail = f"d^{order}/d{x}^{order} of {expression} {'matches' if ok else 'does not match'} {answer} ({method})"
        return {"passed": ok, "method": "differentiate", "details": [detail]}
    if kind in {"integral", "integrate"}:
        answer = parse(task.get("answer"), variables)
        lower, upper = task.get("lower"), task.get("upper")
        if lower not in (None, "") and upper not in (None, ""):
            a, b = parse(lower, variables), parse(upper, variables)
            value = _numeric(sympy.Integral(expression, (x, a, b)).evalf(30))
            claimed = _numeric(answer)
            if value is None or claimed is None:
                return {
                    "passed": False,
                    "method": "quadrature",
                    "details": ["could not evaluate the definite integral numerically"],
                }
            ok = _close(value, claimed)
            detail = (
                f"numeric integral of {expression} from {a} to {b} is {_fmt_num(value)}; "
                f"claimed {_fmt_num(claimed)}"
            )
            return {"passed": ok, "method": "quadrature", "details": [detail]}
        ok, method = equivalent(sympy.diff(answer, x), expression)
        detail = f"d/d{x} of {answer} {'gives back' if ok else 'does not give back'} {expression} ({method})"
        return {"passed": ok, "method": "differentiate-antiderivative", "details": [detail]}
    if kind == "limit":
        answer = parse(task.get("answer"), variables)
        point = parse(task.get("point", "0"), variables)
        direction = str(task.get("direction") or "+-")
        if direction not in {"+", "-", "+-"}:
            direction = "+-"
        if point in (sympy.oo, -sympy.oo):
            direction = "+" if point == -sympy.oo else "-"
        try:
            reference = sympy.limit(expression, x, point, direction)
        except Exception as exc:
            raise CheckError(f"SymPy could not take this limit: {type(exc).__name__}") from exc
        if reference.has(sympy.Limit):
            raise CheckError("SymPy could not evaluate this limit")
        if reference.is_infinite or answer.is_infinite:
            ok = bool(reference == answer)
            method = "exact"
        else:
            ok, method = equivalent(reference, answer)
        return {
            "passed": ok,
            "method": "limit",
            "details": [f"SymPy limit is {reference}; claimed {answer} ({method})"],
        }
    if kind in {"evaluate", "simplify", "factor", "expand"}:
        answer = parse(task.get("answer"), variables)
        ok, method = equivalent(expression, answer)
        details = [f"{answer} {'equals' if ok else 'does not equal'} {expression} ({method})"]
        if ok and kind == "simplify" and sympy.count_ops(answer) > sympy.count_ops(expression):
            ok = False
            details.append("the answer is equal but not simpler than the expression")
        if (
            ok
            and kind == "factor"
            and isinstance(answer, sympy.Add)
            and isinstance(sympy.factor(expression), (sympy.Mul, sympy.Pow))
        ):
            ok = False
            details.append("the answer is equal but not factored")
        if ok and kind == "expand" and sympy.expand(answer) != answer:
            ok = False
            details.append("the answer is equal but not fully expanded")
        return {"passed": ok, "method": kind, "details": details}
    raise CheckError(
        f"unknown task type {kind!r}; use solve, derivative, integral, limit, evaluate, simplify, factor or expand"
    )


def match_reference(task: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Compare a final answer with a reference answer (used by the evaluation only)."""
    variables = [str(v) for v in reference.get("variables") or task.get("variables") or ["x"]]
    kind = reference["kind"]
    if kind == "solutions":
        want = _solution_dicts(reference["solutions"], variables)
        got = _solution_dicts(task.get("solutions", []), variables)
        symbols = {v: sympy.Symbol(v) for v in variables}
        want_keyed = [{symbols[k]: v for k, v in sol.items()} for sol in want]
        same = len(want) == len(got) and all(
            any(_same_solution(w, g, symbols) for g in got) for w in want_keyed
        )
        return {"match": same}
    answer = parse(task.get("answer"), variables)
    expected = parse(reference["value"], variables)
    if kind == "antiderivative":
        x = sympy.Symbol(variables[0])
        ok, _ = equivalent(sympy.diff(answer, x), sympy.diff(expected, x))
        return {"match": ok}
    ok, _ = equivalent(answer, expected)
    return {"match": ok}


def main() -> None:
    request = json.loads(sys.stdin.read())
    with tempfile.TemporaryDirectory(prefix="tutor-math-") as tmp:
        lockdown(
            memory_mb=int(request.get("memory_mb", 1024)),
            cpu_seconds=int(request.get("cpu_seconds", 20)),
            write_root=tmp,
            read_roots=[p for p in sys.path if p and os.path.isdir(p)],
        )
        try:
            if request.get("op") == "match_reference":
                result = match_reference(request["task"], request["reference"])
            else:
                result = check_task(request["task"])
        except CheckError as exc:
            result = {"passed": False, "error": str(exc), "details": [str(exc)]}
        except Exception as exc:
            result = {
                "passed": False,
                "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                "details": ["checker error"],
            }
    sys.stdout.write(json.dumps(result, default=str))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
