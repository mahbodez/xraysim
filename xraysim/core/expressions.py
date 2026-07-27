"""Safe arithmetic for numeric fields (spec v2 section 4.3).

Typing ``1800/2``, ``sqrt(2)*100``, ``x*1.5`` or ``5cm`` into a numeric field must work.
That is implemented with a restricted **AST walker**: the text is parsed with
:func:`ast.parse` and the tree is evaluated node by node, allowing only literals, unary
and binary arithmetic, a whitelist of names, and calls to a whitelist of maths functions.

``eval()`` is never called. A settings field is a perfectly ordinary place for a user to
paste something they did not write, and ``eval`` on that input executes it -- the
``__import__("os")`` case in the acceptance criteria is not hypothetical, it is the first
thing anyone tries.

Anything outside the whitelist raises :class:`ExpressionError`, which the widget shows as
an inline error state rather than a modal dialog.

This module never imports Qt.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Mapping
from typing import Any

from xraysim.core.units import convert_unit, split_unit_suffix, unit_family

__all__ = [
    "ALLOWED_FUNCTIONS",
    "ALLOWED_NAMES",
    "ExpressionError",
    "evaluate",
    "evaluate_in_unit",
]


class ExpressionError(ValueError):
    """The text is not a valid, permitted arithmetic expression."""


ALLOWED_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sqrt": math.sqrt,
    "abs": abs,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "min": min,
    "max": max,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "degrees": math.degrees,
    "radians": math.radians,
}
"""The whitelist from section 4.3, plus a few obvious siblings."""

ALLOWED_NAMES: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}
"""Constants. ``x`` is added per call and holds the field's current value."""

_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_LENGTH = 256
"""Expressions longer than this are refused; a field is not a scripting console."""

_MAX_POWER = 1024.0
"""``9**9**9`` is a denial of service, not a calculation."""


def evaluate(text: str, *, x: float = 0.0, names: Mapping[str, float] | None = None) -> float:
    """Evaluate an arithmetic expression.

    Parameters
    ----------
    text
        The expression, e.g. ``"sqrt(2)*100"``.
    x
        Value of the ``x`` name -- the field's current value, so ``x*1.5`` works.
    names
        Extra whitelisted constants.

    Raises
    ------
    ExpressionError
        On a syntax error, a disallowed construct, or a non-finite result.
    """
    source = text.strip()
    if not source:
        raise ExpressionError("empty expression")
    if len(source) > _MAX_LENGTH:
        raise ExpressionError("expression too long")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"could not parse {source!r}") from exc

    scope: dict[str, float] = dict(ALLOWED_NAMES)
    scope["x"] = float(x)
    if names:
        scope.update({k: float(v) for k, v in names.items()})

    value = _eval(tree.body, scope)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExpressionError(f"{source!r} did not evaluate to a number")
    result = float(value)
    if not math.isfinite(result):
        raise ExpressionError(f"{source!r} is not finite")
    return result


def evaluate_in_unit(
    text: str, *, unit: str = "", x: float = 0.0, names: Mapping[str, float] | None = None
) -> float:
    """Evaluate an expression that may carry a unit suffix, returning ``unit``.

    ``evaluate_in_unit("5cm", unit="mm")`` is 50. A suffix is only stripped when the
    expression does not parse with it attached, so ``2*e`` keeps meaning Euler's number
    and does not become "2 erg".

    Raises
    ------
    ExpressionError
        If the suffix is not a unit convertible to ``unit``, or the rest does not parse.
    """
    try:
        return evaluate(text, x=x, names=names)
    except ExpressionError:
        pass

    body, suffix = split_unit_suffix(text)
    if not suffix:
        raise ExpressionError(f"could not parse {text.strip()!r}")
    if unit_family(suffix) is None:
        raise ExpressionError(f"unknown unit {suffix!r}")
    if not unit:
        raise ExpressionError(f"this field has no unit, so {suffix!r} means nothing here")
    try:
        magnitude = evaluate(body, x=x, names=names)
    except ExpressionError as exc:
        raise ExpressionError(f"could not parse {body!r}") from exc
    try:
        return convert_unit(magnitude, suffix, unit)
    except ValueError as exc:
        raise ExpressionError(str(exc)) from exc


# --------------------------------------------------------------------------- walker
def _eval(node: ast.AST, scope: Mapping[str, float]) -> Any:
    """Evaluate one whitelisted node."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExpressionError(f"{node.value!r} is not a number")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in scope:
            return scope[node.id]
        raise ExpressionError(f"unknown name {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        unary = _UNARY.get(type(node.op))
        if unary is None:
            raise ExpressionError(f"operator {type(node.op).__name__} is not allowed")
        return unary(_eval(node.operand, scope))

    if isinstance(node, ast.BinOp):
        binary = _BINARY.get(type(node.op))
        if binary is None:
            raise ExpressionError(f"operator {type(node.op).__name__} is not allowed")
        left = _eval(node.left, scope)
        right = _eval(node.right, scope)
        if isinstance(node.op, ast.Pow) and abs(float(right)) > _MAX_POWER:
            raise ExpressionError("exponent too large")
        try:
            return binary(left, right)
        except ZeroDivisionError as exc:
            raise ExpressionError("division by zero") from exc
        except (OverflowError, ValueError) as exc:
            raise ExpressionError(str(exc)) from exc

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("only direct calls to whitelisted functions are allowed")
        function = ALLOWED_FUNCTIONS.get(node.func.id)
        if function is None:
            raise ExpressionError(f"{node.func.id!r} is not an allowed function")
        if node.keywords:
            raise ExpressionError("keyword arguments are not allowed")
        arguments = [_eval(a, scope) for a in node.args]
        try:
            return function(*arguments)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ExpressionError(f"{node.func.id}: {exc}") from exc

    raise ExpressionError(f"{type(node).__name__} is not allowed in an expression")
