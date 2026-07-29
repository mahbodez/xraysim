"""Uniform assignment helpers for the viewport programs.

Split out of ``gl_viewport.py``; the behaviour is unchanged.
"""

from __future__ import annotations

from typing import Any

__all__ = ["_rgb", "_set", "_write"]


def _set(program: Any, **uniforms: Any) -> None:
    """Assign uniforms, ignoring any the compiler stripped.

    GLSL removes uniforms that no active code path reads, and moderngl then raises
    ``KeyError`` for them. Assigning one directly therefore couples every draw call to the
    *current* body of the shader: adding an ``if`` that stops reading a uniform breaks the
    Python side, at run time, in a way no test of the shader itself would catch.

    This is not hypothetical -- an unused ``u_texel`` in the outline shader raised on every
    frame, and because ``paintGL`` falls back rather than crashing, the only symptom was
    that selection outlines, hover highlighting and MSAA all quietly stopped working.
    """
    members = program._members
    for name, value in uniforms.items():
        member = members.get(f"u_{name}")
        if member is not None:
            member.value = value


def _write(program: Any, name: str, data: Any) -> None:
    """``write`` a matrix uniform, ignoring one the compiler stripped."""
    member = program._members.get(f"u_{name}")
    if member is not None:
        member.write(data)


def _rgb(color: str) -> tuple[float, float, float]:
    """``#rrggbb`` to a linear-ish 0..1 triple for a shader uniform."""
    text = color.lstrip("#")
    return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
