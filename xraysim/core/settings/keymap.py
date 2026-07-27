"""The remappable keymap (spec v2 section 5.7).

Every shortcut in the application is declared here, not hard-coded in a widget. The
shipped default set is the 3ds Max-style map of the original spec section 10.3; other
preset maps (Blender, Maya) can ship later as additional keymap files without touching
any widget code.

Conflicts are *refused*, with a message naming the action that already owns the
sequence. Silently letting two actions share a chord is how a rebind becomes an
intermittent bug report about a key that "sometimes" does the wrong thing.

This module never imports Qt: key sequences are plain strings, normalised here, and the
GUI converts them to ``QKeySequence`` at the point of use.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xraysim.core.logging_config import get_logger

__all__ = [
    "ACTIONS",
    "KeyAction",
    "Keymap",
    "KeymapConflictError",
    "keymap_path",
    "normalise_sequence",
]

logger = get_logger(__name__)


class KeymapConflictError(ValueError):
    """A binding was refused because another action already owns the sequence."""


@dataclass(frozen=True)
class KeyAction:
    """One bindable command."""

    id: str
    label: str
    category: str
    default: tuple[str, ...] = ()
    description: str = ""


def _a(
    action_id: str, label: str, category: str, *keys: str, description: str = ""
) -> KeyAction:
    return KeyAction(action_id, label, category, tuple(keys), description)


ACTIONS: dict[str, KeyAction] = {
    action.id: action
    for action in (
        # ---- file ----
        _a("file.new", "New scene", "File", "Ctrl+N"),
        _a("file.open", "Open scene", "File", "Ctrl+O"),
        _a("file.save_as", "Save scene as", "File", "Ctrl+S"),
        _a("file.import_mesh", "Import mesh", "File", "Ctrl+I"),
        _a("file.import_volume", "Import volume", "File", "Ctrl+Shift+I"),
        _a("file.export_image", "Export image", "File", "Ctrl+E"),
        _a("file.preferences", "Preferences", "File", "Ctrl+,"),
        _a("file.quit", "Exit", "File", "Ctrl+Q"),
        # ---- edit ----
        _a("edit.undo", "Undo", "Edit", "Ctrl+Z"),
        _a("edit.redo", "Redo", "Edit", "Ctrl+Y"),
        _a("edit.clone", "Clone selected", "Edit", "Ctrl+D"),
        _a("edit.rename", "Rename selected", "Edit", "F2"),
        _a("edit.delete", "Delete selected", "Edit", "Del"),
        _a("edit.deselect", "Select none", "Edit", "Esc"),
        _a("edit.select_all", "Select all", "Edit", "Ctrl+A"),
        _a("edit.invert_selection", "Invert selection", "Edit", "Ctrl+Shift+A"),
        _a("edit.lock_selection", "Lock selection", "Edit", "Space"),
        # ---- transform ----
        _a("transform.select", "Select mode", "Transform", "Q"),
        _a("transform.move", "Move mode", "Transform", "W"),
        _a("transform.rotate", "Rotate mode", "Transform", "E"),
        _a("transform.scale", "Scale mode", "Transform", "R"),
        _a("transform.toggle_space", "Toggle world / local space", "Transform", "X"),
        _a("transform.snap", "Toggle grid snap", "Transform", "S"),
        _a("transform.angle_snap", "Toggle angle snap", "Transform", "A"),
        # ---- pivot (spec v2 section 7) ----
        _a("pivot.affect_pivot", "Affect pivot only", "Pivot", "Ctrl+Alt+P"),
        _a("pivot.affect_object", "Affect object only", "Pivot", "Ctrl+Alt+O"),
        _a("pivot.affect_hierarchy", "Affect hierarchy only", "Pivot", "Ctrl+Alt+H"),
        _a("pivot.center_to_object", "Centre pivot to object", "Pivot"),
        _a("pivot.to_isocenter", "Pivot to beam isocenter", "Pivot", "Ctrl+Alt+I"),
        # ---- align (spec v2 section 8) ----
        _a("align.dialog", "Align objects", "Align", "Alt+A"),
        _a("align.quick", "Quick align", "Align", "Shift+A"),
        _a("align.to_view", "Align to view", "Align"),
        _a("align.snap_to_ground", "Snap to ground", "Align"),
        _a("align.radiographic_setup", "Radiographic setup", "Align", "Alt+R"),
        # ---- view ----
        _a("view.top", "Top view", "View", "T"),
        _a("view.left", "Left view", "View", "L"),
        _a("view.front", "Front view", "View", "F"),
        _a("view.perspective", "Perspective view", "View", "P"),
        _a("view.orthographic", "Orthographic projection", "View", "U"),
        _a("view.zoom_extents", "Zoom extents (selection)", "View", "Z"),
        _a("view.zoom_extents_all", "Zoom extents all", "View", "Ctrl+Shift+Z", "Home"),
        _a("view.toggle_grid", "Toggle grid", "View", "G"),
        _a("view.wireframe", "Wireframe", "View", "F3"),
        _a("view.edged_faces", "Edged faces", "View", "F4"),
        _a("view.hide_selected", "Hide selected", "View", "H"),
        _a("view.unhide_all", "Unhide all", "View", "Alt+H"),
        _a("view.stats_overlay", "Toggle statistics overlay", "View", "Ctrl+Shift+S"),
        # ---- volume preview (spec v2 section 3) ----
        _a("volume.mode_bbox", "Volume preview: bounding box", "Volume"),
        _a("volume.mode_slices", "Volume preview: slices", "Volume", "Ctrl+1"),
        _a("volume.mode_mip", "Volume preview: MIP", "Volume", "Ctrl+2"),
        _a("volume.mode_dvr", "Volume preview: DVR", "Volume", "Ctrl+3"),
        _a("volume.mode_iso", "Volume preview: isosurface", "Volume", "Ctrl+4"),
        # ---- render ----
        _a("render.now", "Render now", "Render", "F9"),
        _a("render.activeshade", "Toggle ActiveShade", "Render", "F10"),
    )
}


# --------------------------------------------------------------------------- normalising
_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift", "Meta")
_MODIFIER_ALIASES = {
    "control": "Ctrl",
    "ctrl": "Ctrl",
    "alt": "Alt",
    "option": "Alt",
    "opt": "Alt",
    "shift": "Shift",
    "meta": "Meta",
    "cmd": "Meta",
    "command": "Meta",
    "super": "Meta",
    "win": "Meta",
}
_KEY_ALIASES = {
    "delete": "Del",
    "del": "Del",
    "escape": "Esc",
    "esc": "Esc",
    "return": "Enter",
    "enter": "Enter",
    "space": "Space",
    "spacebar": "Space",
    "pgup": "PgUp",
    "pageup": "PgUp",
    "pgdown": "PgDown",
    "pagedown": "PgDown",
}


def normalise_sequence(sequence: str) -> str:
    """Canonical form of a key sequence: ``ctrl+shift+z`` -> ``Ctrl+Shift+Z``.

    Normalising here rather than relying on ``QKeySequence`` means conflict detection
    works headlessly and gives the same answer as the GUI.
    """
    parts = [p.strip() for p in sequence.replace(" ", "").split("+") if p.strip()]
    if not parts:
        return ""
    modifiers: list[str] = []
    key = ""
    for part in parts:
        lowered = part.lower()
        if lowered in _MODIFIER_ALIASES:
            canonical = _MODIFIER_ALIASES[lowered]
            if canonical not in modifiers:
                modifiers.append(canonical)
        else:
            key = _KEY_ALIASES.get(lowered, part)
            if len(key) == 1:
                key = key.upper()
            elif key.lower().startswith("f") and key[1:].isdigit():
                key = "F" + key[1:]
    if not key:
        return ""
    ordered = [m for m in _MODIFIER_ORDER if m in modifiers]
    return "+".join([*ordered, key])


# --------------------------------------------------------------------------- keymap
def keymap_path() -> Path:
    """Where the user's keymap overrides live."""
    from xraysim.core.settings.storage import config_dir

    return config_dir() / "keymap.json"


@dataclass
class Keymap:
    """Action id -> key sequences, with defaults and conflict refusal."""

    actions: Mapping[str, KeyAction] = field(default_factory=lambda: dict(ACTIONS))
    overrides: dict[str, tuple[str, ...]] = field(default_factory=dict)
    name: str = "max"

    # ------------------------------------------------------------------ queries
    def __iter__(self) -> Iterator[KeyAction]:
        return iter(self.actions.values())

    def bindings(self, action_id: str) -> tuple[str, ...]:
        """Effective sequences for one action."""
        if action_id in self.overrides:
            return self.overrides[action_id]
        return self.actions[action_id].default

    def primary(self, action_id: str) -> str:
        """First sequence, or ``""`` when the action is unbound."""
        keys = self.bindings(action_id)
        return keys[0] if keys else ""

    def is_modified(self, action_id: str) -> bool:
        """True when the user has rebound this action."""
        return action_id in self.overrides

    def owner_of(self, sequence: str) -> str | None:
        """The action currently bound to ``sequence``, if any."""
        wanted = normalise_sequence(sequence)
        if not wanted:
            return None
        for action_id in self.actions:
            if any(normalise_sequence(k) == wanted for k in self.bindings(action_id)):
                return action_id
        return None

    def categories(self) -> list[str]:
        """Distinct categories, in declaration order."""
        seen: dict[str, None] = {}
        for action in self.actions.values():
            seen.setdefault(action.category, None)
        return list(seen)

    # ------------------------------------------------------------------ mutation
    def rebind(self, action_id: str, sequences: Iterable[str]) -> None:
        """Set an action's sequences, refusing conflicts.

        Raises
        ------
        KeymapConflictError
            If any sequence is already owned by a different action. The message names
            that action, because "shortcut already in use" without saying by what is
            not actionable.
        """
        if action_id not in self.actions:
            raise KeyError(f"unknown action {action_id!r}")
        normalised = tuple(
            s for s in (normalise_sequence(k) for k in sequences) if s
        )
        for sequence in normalised:
            owner = self.owner_of(sequence)
            if owner is not None and owner != action_id:
                raise KeymapConflictError(
                    f"{sequence} is already bound to "
                    f"{self.actions[owner].label!r} ({self.actions[owner].category})"
                )
        if normalised == self.actions[action_id].default:
            self.overrides.pop(action_id, None)
        else:
            self.overrides[action_id] = normalised

    def reset(self, action_id: str | None = None) -> None:
        """Restore one action, or the whole map, to the shipped defaults."""
        if action_id is None:
            self.overrides.clear()
        else:
            self.overrides.pop(action_id, None)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        """JSON payload -- only the overrides, so the file reads as a list of changes."""
        return {
            "schema_version": 1,
            "name": self.name,
            "bindings": {k: list(v) for k, v in sorted(self.overrides.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Keymap:
        """Inverse of :meth:`to_dict`; unknown action ids are dropped with a warning."""
        keymap = cls(name=str(data.get("name", "max")))
        for action_id, keys in dict(data.get("bindings", {})).items():
            if action_id not in keymap.actions:
                logger.warning("keymap: dropping unknown action %r", action_id)
                continue
            keymap.overrides[action_id] = tuple(
                s for s in (normalise_sequence(k) for k in keys) if s
            )
        return keymap

    def save(self, path: Path | None = None) -> Path:
        """Write the overrides."""
        target = path or keymap_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> Keymap:
        """Read the overrides, falling back to the shipped defaults."""
        target = path or keymap_path()
        if not target.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.error("could not read keymap from %s: %s -- using defaults", target, exc)
            return cls()
