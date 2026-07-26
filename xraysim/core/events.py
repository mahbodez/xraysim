"""Typed scene change signals.

The render cache subscribes to these (specification section 10.4); the GUI also
listens, but the core never imports Qt. A minimal home-grown signal type is used rather
than Qt's so that ``import xraysim`` stays Qt-free (validation test V14).

Change granularity is deliberately *per field*, not per object: section 7.3 requires
that editing a material's elemental composition invalidate only the spectral pass while
editing its density also invalidates the geometry pass. Coarse signals would silently
destroy the two-pass performance model.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class ChangeKind(enum.Enum):
    """What changed. Maps onto the cache invalidation graph of section 7.3."""

    # ---- geometry-pass invalidating ----
    OBJECT_ADDED = enum.auto()
    OBJECT_REMOVED = enum.auto()
    OBJECT_TRANSFORM = enum.auto()
    OBJECT_GEOMETRY = enum.auto()
    MATERIAL_ASSIGNMENT = enum.auto()
    OBJECT_PRIORITY = enum.auto()
    OBJECT_VISIBILITY = enum.auto()
    DETECTOR_GEOMETRY = enum.auto()
    SOURCE_POSITION = enum.auto()
    MATERIAL_DENSITY = enum.auto()

    # ---- spectral-pass invalidating ----
    MATERIAL_COMPOSITION = enum.auto()
    SOURCE_SPECTRUM = enum.auto()
    DETECTOR_RESPONSE = enum.auto()

    # ---- post-processing only ----
    NOISE_SEED = enum.auto()
    POSTPROCESS = enum.auto()

    # ---- non-render ----
    SELECTION = enum.auto()
    SCENE_LOADED = enum.auto()
    NAME = enum.auto()


@dataclass(frozen=True)
class SceneChanged:
    """A single scene mutation notification.

    Attributes
    ----------
    kind
        The category of change, which drives cache invalidation.
    node_id
        The affected node, if the change is object-scoped.
    fields
        Names of the specific fields that changed, for field-granularity dirtying.
    payload
        Optional extra context for listeners (never interpreted by the cache).
    """

    kind: ChangeKind
    node_id: str | None = None
    fields: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)


Listener = Callable[[SceneChanged], None]


class Signal:
    """A tiny synchronous multicast callback list.

    Deliberately not Qt: the core must remain importable without PySide6 (V14). Listener
    exceptions are logged and swallowed so that one broken observer -- typically a GUI
    panel being torn down -- cannot abort a scene mutation midway.
    """

    __slots__ = ("_blocked", "_listeners")

    def __init__(self) -> None:
        self._listeners: list[Listener] = []
        self._blocked: bool = False

    def connect(self, listener: Listener) -> Listener:
        """Register ``listener``; returns it so this can be used as a decorator."""
        if listener not in self._listeners:
            self._listeners.append(listener)
        return listener

    def disconnect(self, listener: Listener) -> None:
        """Unregister ``listener`` (no error if it was never connected)."""
        if listener in self._listeners:
            self._listeners.remove(listener)

    def emit(self, event: SceneChanged) -> None:
        """Deliver ``event`` to every listener, in registration order."""
        if self._blocked:
            return
        from xraysim.core.logging_config import get_logger

        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:  # pragma: no cover - defensive
                get_logger(__name__).exception(
                    "scene change listener %r failed for %s", listener, event.kind
                )

    def block(self, blocked: bool = True) -> None:
        """Temporarily suppress emission (used while loading a scene from disk)."""
        self._blocked = blocked

    def __len__(self) -> int:
        return len(self._listeners)
