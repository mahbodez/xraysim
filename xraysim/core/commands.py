"""The command layer (specification section 10.4) -- the GUI backbone.

Build this before any widget. Every scene mutation is a :class:`Command` with
``do()`` / ``undo()`` / ``serialize()``, which makes one mechanism serve three purposes:

* **undo/redo**, via :class:`CommandStack`;
* **the scripting API surface** -- section 1.1 resolves the "no scripting console" versus
  "the API is all three layers" conflict by building the command layer now, so adding a
  dockable REPL later is roughly 200 lines rather than a rewrite;
* **replayable sessions** -- because commands serialise, a session is a script. That gives
  reproducible bug reports and regression tests for free.

The rule that makes this work: **no widget mutates the scene directly. Ever.** Interactive
drags coalesce into a single command on mouse release via
:meth:`CommandStack.begin_group`.

This module never imports Qt.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from xraysim.core.logging_config import get_logger
from xraysim.core.transform import Transform

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Iterator

    from xraysim.core.nodes import Node
    from xraysim.core.scene import Scene

__all__ = [
    "AddNodeCommand",
    "Command",
    "CommandStack",
    "EditMaterialCommand",
    "GroupCommand",
    "RemoveNodeCommand",
    "ResetTransformCommand",
    "SetAttributeCommand",
    "SetMaterialCommand",
    "SetPivotCommand",
    "SetPivotOffsetCommand",
    "SetPriorityCommand",
    "SetVisibilityCommand",
    "TransformCommand",
]

logger = get_logger(__name__)


@runtime_checkable
class Command(Protocol):
    """A reversible scene mutation."""

    def do(self, scene: Scene) -> None:
        """Apply the change."""
        ...

    def undo(self, scene: Scene) -> None:
        """Revert the change, exactly."""
        ...

    def serialize(self) -> dict[str, Any]:
        """JSON-friendly record, for session replay and the future scripting console."""
        ...

    @property
    def label(self) -> str:
        """Short description for the undo menu."""
        ...


@dataclass
class TransformCommand:
    """Move, rotate or scale a node."""

    node_id: str
    new_transform: Transform
    old_transform: Transform | None = None

    def do(self, scene: Scene) -> None:
        """Apply the new transform, remembering the old one."""
        if self.old_transform is None:
            self.old_transform = scene[self.node_id].transform.copy()
        scene.set_transform(self.node_id, self.new_transform.copy())

    def undo(self, scene: Scene) -> None:
        """Restore the previous transform."""
        assert self.old_transform is not None
        scene.set_transform(self.node_id, self.old_transform.copy())

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {
            "type": "transform",
            "node_id": self.node_id,
            "transform": self.new_transform.to_dict(),
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Transform"


@dataclass
class SetPivotCommand:
    """Move a node's pivot frame without moving its geometry (spec v2 section 7).

    Takes a target pivot frame in world space and stores the ``P_offset`` that realises
    it. ``node.transform`` is deliberately untouched: the whole invariant of section 7.1 is
    that a pivot edit leaves the geometry exactly where it was, and in this storage that
    is enforced structurally rather than by arithmetic that has to come out even.
    """

    node_id: str
    pivot_world: Transform
    _old_offset: Transform | None = field(default=None, repr=False)
    label_text: str = "Move Pivot"

    def do(self, scene: Scene) -> None:
        """Store the offset that places the pivot at the requested world frame."""
        from xraysim.core.events import ChangeKind, SceneChanged
        from xraysim.core.pivot import set_pivot_world

        node = scene[self.node_id]
        if self._old_offset is None:
            self._old_offset = node.pivot_offset.copy()
        node.pivot_offset = set_pivot_world(node, self.pivot_world)
        # A pivot move changes no geometry, so it must not dirty the render passes --
        # only the viewport, which draws the tripod.
        scene.changed.emit(
            SceneChanged(ChangeKind.SELECTION, self.node_id, fields=("pivot_offset",))
        )

    def undo(self, scene: Scene) -> None:
        """Restore the previous offset."""
        from xraysim.core.events import ChangeKind, SceneChanged

        assert self._old_offset is not None
        scene[self.node_id].pivot_offset = self._old_offset.copy()
        scene.changed.emit(
            SceneChanged(ChangeKind.SELECTION, self.node_id, fields=("pivot_offset",))
        )

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {
            "type": "set_pivot",
            "node_id": self.node_id,
            "pivot_world": self.pivot_world.to_dict(),
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return self.label_text


@dataclass
class SetPivotOffsetCommand:
    """"Affect Object Only": move the geometry, leaving the pivot frame in place."""

    node_id: str
    new_transform: Transform
    new_offset: Transform
    _old_transform: Transform | None = field(default=None, repr=False)
    _old_offset: Transform | None = field(default=None, repr=False)

    def do(self, scene: Scene) -> None:
        """Apply both halves together; they are meaningless apart."""
        node = scene[self.node_id]
        if self._old_transform is None:
            self._old_transform = node.transform.copy()
            self._old_offset = node.pivot_offset.copy()
        node.pivot_offset = self.new_offset.copy()
        scene.set_transform(self.node_id, self.new_transform.copy())

    def undo(self, scene: Scene) -> None:
        """Restore both."""
        assert self._old_transform is not None and self._old_offset is not None
        scene[self.node_id].pivot_offset = self._old_offset.copy()
        scene.set_transform(self.node_id, self._old_transform.copy())

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {
            "type": "set_pivot_offset",
            "node_id": self.node_id,
            "transform": self.new_transform.to_dict(),
            "pivot_offset": self.new_offset.to_dict(),
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Move Object (pivot fixed)"


@dataclass
class ResetTransformCommand:
    """Reset XForm: bake rotation and scale into the geometry (section 7.8).

    Unlike every other command here this one rewrites vertex data, so it stores the old
    arrays. That is cheap rather than reckless: the arrays are never mutated in place
    anywhere in the codebase, so undo holds a reference, not a copy, and resetting a
    60k-triangle mesh costs one extra pointer.
    """

    node_id: str
    new_transform: Transform
    new_offset: Transform
    vertices: Any
    faces: Any
    _old: tuple[Any, ...] | None = field(default=None, repr=False)

    def do(self, scene: Scene) -> None:
        """Swap in the baked geometry and the reset frame together."""
        node = scene[self.node_id]
        if self._old is None:
            self._old = (
                node.transform.copy(), node.pivot_offset.copy(), node.vertices, node.faces
            )
        self._apply(scene, self.new_transform, self.new_offset, self.vertices, self.faces)

    def undo(self, scene: Scene) -> None:
        """Restore the original geometry and frame."""
        assert self._old is not None
        self._apply(scene, *self._old)

    def _apply(
        self,
        scene: Scene,
        transform: Transform,
        offset: Transform,
        vertices: Any,
        faces: Any,
    ) -> None:
        """Geometry and frame move together; applying one without the other is a lie."""
        from xraysim.core.events import ChangeKind, SceneChanged

        node = scene[self.node_id]
        node.vertices = vertices
        node.faces = faces
        # The health report described the old vertex arrays. Keeping it would report
        # watertightness for geometry that no longer exists.
        node.health = None
        node.pivot_offset = offset.copy()
        scene.set_transform(self.node_id, transform.copy())
        scene.changed.emit(
            SceneChanged(
                ChangeKind.OBJECT_GEOMETRY, self.node_id, fields=("vertices", "faces")
            )
        )

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {
            "type": "reset_xform",
            "node_id": self.node_id,
            "transform": self.new_transform.to_dict(),
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Reset XForm"


@dataclass
class AddNodeCommand:
    """Add a node to the scene."""

    node: Node

    def do(self, scene: Scene) -> None:
        """Insert the node."""
        scene.add_node(self.node)

    def undo(self, scene: Scene) -> None:
        """Remove it again. The node object is retained so redo is exact."""
        scene.remove_node(self.node.node_id)

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {"type": "add_node", "node": self.node.to_dict()}

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return f"Add {self.node.name}"


@dataclass
class RemoveNodeCommand:
    """Remove a node from the scene."""

    node_id: str
    _node: Node | None = field(default=None, repr=False)
    _index: int = field(default=-1, repr=False)

    def do(self, scene: Scene) -> None:
        """Remove the node, keeping it for undo."""
        self._index = scene.nodes.index(scene[self.node_id])
        self._node = scene.remove_node(self.node_id)

    def undo(self, scene: Scene) -> None:
        """Re-insert the node at its original position in the list."""
        assert self._node is not None
        scene.add_node(self._node)
        # Restore ordering so the Scene Explorer does not reshuffle on undo.
        order = scene._order
        order.remove(self._node.node_id)
        order.insert(min(self._index, len(order)), self._node.node_id)

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {"type": "remove_node", "node_id": self.node_id}

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return f"Delete {self._node.name if self._node else self.node_id}"


@dataclass
class SetPriorityCommand:
    """Change a node's overlap priority (section 6.3)."""

    node_id: str
    priority: int
    _old: int = field(default=0, repr=False)

    def do(self, scene: Scene) -> None:
        """Set the new priority."""
        self._old = scene[self.node_id].priority
        scene.set_priority(self.node_id, self.priority)

    def undo(self, scene: Scene) -> None:
        """Restore the old priority."""
        scene.set_priority(self.node_id, self._old)

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {"type": "set_priority", "node_id": self.node_id, "priority": self.priority}

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Set Priority"


@dataclass
class SetMaterialCommand:
    """Assign a material to a mesh node."""

    node_id: str
    material: str
    _old_index: int = field(default=0, repr=False)

    def do(self, scene: Scene) -> None:
        """Assign the material."""
        self._old_index = getattr(scene[self.node_id], "material_index", 0)
        scene.set_material(self.node_id, self.material)

    def undo(self, scene: Scene) -> None:
        """Restore the previous assignment."""
        scene.set_material(self.node_id, scene.materials[self._old_index])

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {"type": "set_material", "node_id": self.node_id, "material": self.material}

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Assign Material"


@dataclass
class EditMaterialCommand:
    """Edit a material's composition and/or density.

    These are deliberately separate parameters so the command emits the *field-granular*
    change events section 7.3 needs: composition alone must not trigger a geometry
    re-render.
    """

    index: int
    composition: dict[str, float] | None = None
    density: float | None = None
    _old_composition: dict[str, float] | None = field(default=None, repr=False)
    _old_density: float | None = field(default=None, repr=False)

    def do(self, scene: Scene) -> None:
        """Apply the edit."""
        current = scene.materials[self.index]
        self._old_composition = dict(current.composition)
        self._old_density = current.density
        scene.update_material(
            self.index, composition=self.composition, density=self.density
        )

    def undo(self, scene: Scene) -> None:
        """Restore the previous composition and density."""
        scene.update_material(
            self.index,
            composition=self._old_composition if self.composition is not None else None,
            density=self._old_density if self.density is not None else None,
        )

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {
            "type": "edit_material",
            "index": self.index,
            "composition": self.composition,
            "density": self.density,
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Edit Material"


@dataclass
class SetVisibilityCommand:
    """Show or hide a node."""

    node_id: str
    visible: bool
    _old: bool = field(default=True, repr=False)

    def do(self, scene: Scene) -> None:
        """Apply the visibility change."""
        from xraysim.core.events import ChangeKind, SceneChanged

        node = scene[self.node_id]
        self._old = node.visible
        node.visible = self.visible
        scene.changed.emit(
            SceneChanged(ChangeKind.OBJECT_VISIBILITY, self.node_id, fields=("visible",))
        )

    def undo(self, scene: Scene) -> None:
        """Restore the previous visibility."""
        SetVisibilityCommand(self.node_id, self._old).do(scene)

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {"type": "set_visibility", "node_id": self.node_id, "visible": self.visible}

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return "Hide" if not self.visible else "Show"


@dataclass
class SetAttributeCommand:
    """Generic single-attribute edit on a source, detector or node.

    ``change_kind`` decides what the render cache invalidates, so callers must pick the
    right one -- that choice is the whole point of section 7.3.
    """

    target: str
    """``"source"``, ``"detector"``, or a node id."""

    attribute: str
    value: Any
    change_kind: Any = None
    _old: Any = field(default=None, repr=False)

    def _resolve(self, scene: Scene) -> Any:
        """Find the object the attribute lives on."""
        if self.target == "source":
            source_node = scene.source_node
            return source_node.source if source_node else None
        if self.target == "detector":
            detector_node = scene.detector_node
            return detector_node.detector if detector_node else None
        return scene[self.target]

    def do(self, scene: Scene) -> None:
        """Apply the attribute change and emit the configured event."""
        from xraysim.core.events import ChangeKind, SceneChanged

        obj = self._resolve(scene)
        if obj is None:
            raise ValueError(f"cannot resolve command target {self.target!r}")
        self._old = getattr(obj, self.attribute)
        setattr(obj, self.attribute, self.value)
        if hasattr(obj, "invalidate"):
            obj.invalidate()
        kind = self.change_kind or ChangeKind.SOURCE_SPECTRUM
        scene.changed.emit(SceneChanged(kind, fields=(self.attribute,)))

    def undo(self, scene: Scene) -> None:
        """Restore the previous value."""
        SetAttributeCommand(
            self.target, self.attribute, self._old, self.change_kind
        ).do(scene)

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        value = self.value
        if isinstance(value, np.ndarray):
            value = value.tolist()
        return {
            "type": "set_attribute",
            "target": self.target,
            "attribute": self.attribute,
            "value": value,
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return f"Set {self.attribute}"


@dataclass
class GroupCommand:
    """Several commands treated as one undo step (drag coalescing)."""

    commands: list[Command]
    group_label: str = "Group"

    def do(self, scene: Scene) -> None:
        """Apply all sub-commands in order."""
        for cmd in self.commands:
            cmd.do(scene)

    def undo(self, scene: Scene) -> None:
        """Revert sub-commands in reverse order."""
        for cmd in reversed(self.commands):
            cmd.undo(scene)

    def serialize(self) -> dict[str, Any]:
        """Session-replay record."""
        return {
            "type": "group",
            "label": self.group_label,
            "commands": [c.serialize() for c in self.commands],
        }

    @property
    def label(self) -> str:
        """Undo-menu label."""
        return self.group_label


class CommandStack:
    """Undo/redo stack and session recorder."""

    def __init__(self, scene: Scene, max_depth: int = 200) -> None:
        self.scene = scene
        self.max_depth = max_depth
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._group: list[Command] | None = None
        self._group_label = ""
        self.history: list[dict[str, Any]] = []
        """Serialised record of every executed command -- a replayable session."""

    # ------------------------------------------------------------------ execution
    def execute(self, command: Command) -> None:
        """Run a command and push it onto the undo stack."""
        command.do(self.scene)
        self.history.append(command.serialize())
        if self._group is not None:
            self._group.append(command)
            return
        self._undo.append(command)
        self._redo.clear()
        if len(self._undo) > self.max_depth:
            self._undo.pop(0)
        logger.debug("executed %s", command.label)

    def undo(self) -> bool:
        """Undo the most recent command. Returns False if there is nothing to undo."""
        if not self._undo:
            return False
        command = self._undo.pop()
        command.undo(self.scene)
        self._redo.append(command)
        logger.debug("undid %s", command.label)
        return True

    def redo(self) -> bool:
        """Redo the most recently undone command."""
        if not self._redo:
            return False
        command = self._redo.pop()
        command.do(self.scene)
        self._undo.append(command)
        return True

    # ------------------------------------------------------------------ grouping
    @property
    def group_open(self) -> bool:
        """True while a group is being collected.

        Interactive widgets consult this before opening one: a spinner drag that starts
        while a gizmo drag is still live must join the open group rather than raise, or a
        stray mouse event turns into a crash instead of an extra undo entry.
        """
        return self._group is not None

    def begin_group(self, label: str) -> None:
        """Start coalescing commands into one undo entry (used during a drag)."""
        if self._group is not None:
            raise RuntimeError("command group already open")
        self._group = []
        self._group_label = label

    @contextlib.contextmanager
    def group(self, label: str) -> Iterator[None]:
        """Coalesce everything executed inside into one undo entry.

        Nests safely: if a group is already open -- a gizmo drag, say -- the body joins it
        instead of raising. That is what every multi-object operation needs, and getting
        it wrong turns a stray mouse event into a crash rather than an extra undo entry.
        """
        if self._group is not None:
            yield
            return
        self.begin_group(label)
        try:
            yield
        finally:
            self.end_group()

    def end_group(self) -> None:
        """Close the group and push it as a single undo entry."""
        if self._group is None:
            raise RuntimeError("no command group open")
        commands = self._group
        self._group = None
        if not commands:
            return
        group = GroupCommand(commands, self._group_label)
        self._undo.append(group)
        self._redo.clear()
        if len(self._undo) > self.max_depth:
            self._undo.pop(0)

    # ------------------------------------------------------------------ queries
    @property
    def can_undo(self) -> bool:
        """True when there is something to undo."""
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        """True when there is something to redo."""
        return bool(self._redo)

    @property
    def undo_label(self) -> str:
        """Label of the next undo action."""
        return self._undo[-1].label if self._undo else ""

    @property
    def redo_label(self) -> str:
        """Label of the next redo action."""
        return self._redo[-1].label if self._redo else ""

    def clear(self) -> None:
        """Drop all history (after loading a new scene)."""
        self._undo.clear()
        self._redo.clear()
        self.history.clear()
