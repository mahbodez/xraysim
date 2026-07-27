"""Setting *declarations* -- the single source of truth (spec v2 section 5.2).

Every setting in the application is declared exactly once, here-adjacent in
:mod:`xraysim.core.settings.schema`, carrying its type, default, range, unit, label,
tooltip, category, whether it is logarithmic (section 4.3), whether it needs a restart,
and which dirty flag it invalidates (original spec section 7.3).

Everything else is *generated* from that declaration: the Preferences dialog, the
JSON round-trip, the environment-variable and CLI override surface, and the search
index. A hand-written settings dialog drifts out of sync with the config it edits;
a generated one cannot.

Declarations are ordinary :mod:`dataclasses` plus a metadata layer rather than pydantic
models. The spec permits either, and this keeps ``xraysim.core`` free of a runtime
dependency that the headless install does not otherwise need -- which matters because
validation test V14 requires the core to import with nothing but numpy present.

This module never imports Qt.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, TypeVar

__all__ = [
    "FieldSpec",
    "Kind",
    "SettingsError",
    "Tier",
    "build_from_resolved",
    "coerce_value",
    "field_specs",
    "group",
    "group_segment",
    "is_group_field",
    "iter_groups",
    "setting",
    "to_jsonable",
]

_SPEC_KEY = "xraysim.setting"
_GROUP_KEY = "xraysim.group"

T = TypeVar("T")


class SettingsError(ValueError):
    """A setting value could not be parsed, coerced or validated."""


class Tier(enum.Enum):
    """Where a setting lives (section 5.1). A setting belongs to exactly one tier.

    ``PREFERENCE`` settings may additionally be *overridden* by a scene when the
    declaration sets ``scene_overridable``; that is the :class:`~.store.Overridable`
    case the spec calls out, and it is resolved in one place by the store rather than
    by ad-hoc ``if scene_value is not None`` checks.
    """

    PREFERENCE = "preference"
    """User config file; persists across sessions."""

    SCENE = "scene"
    """Stored in the ``.json`` scene file and nowhere else."""

    SESSION = "session"
    """Local state file: window geometry, last-used directories, MRU."""


class Kind(enum.Enum):
    """Value shape, which decides coercion and the generated editor widget."""

    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    ENUM = "enum"
    COLOR = "color"
    """``#rrggbb`` or ``#rrggbbaa``."""

    VEC = "vec"
    """Fixed-length tuple of floats (a range, a direction, a crop box)."""

    PATH = "path"
    LIST = "list"
    MAPPING = "mapping"


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    """Everything known about one setting.

    ``invalidates`` names the dirty flag the change maps onto and is consumed by
    :func:`xraysim.core.settings.store.change_kind_for`. It is a string rather than a
    :class:`~xraysim.core.events.ChangeKind` so that a declaration stays a plain literal
    and the settings module does not have to import the event enum at class-definition
    time. Recognised values are the ``ChangeKind`` member names plus ``"viewport"``
    (redraw only, no effect on the X-ray renderer) and ``None`` (nothing to invalidate).
    """

    path: str
    """Dotted path, e.g. ``viewport.aa.mode``."""

    name: str
    """Leaf attribute name."""

    kind: Kind
    default: Any
    label: str
    category: str
    """Slash-separated tree location for the Preferences dialog, e.g. ``Viewport/Quality``."""

    tooltip: str = ""
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] | None = None
    choice_labels: tuple[str, ...] | None = None
    step: float | None = None
    decimals: int = 3
    logarithmic: bool = False
    """Scrub deltas scale with the magnitude of the value (section 4.3)."""

    requires_restart: bool = False
    invalidates: str | None = None
    tier: Tier = Tier.PREFERENCE
    scene_overridable: bool = False
    widget: str | None = None
    """Name of a custom editor for the generated dialog (transfer function, keymap, ...)."""

    length: int | None = None
    """Element count for :attr:`Kind.VEC`."""

    advanced: bool = False

    @property
    def group_path(self) -> str:
        """Dotted path of the containing group (``""`` at the root)."""
        return self.path.rpartition(".")[0]

    @property
    def search_text(self) -> str:
        """Lower-cased haystack for the Preferences search box (section 5.6)."""
        return " ".join((self.path, self.label, self.tooltip, self.category)).lower()


# --------------------------------------------------------------------------- declaration
def setting(
    default: Any,
    *,
    label: str,
    category: str,
    tooltip: str = "",
    kind: Kind | None = None,
    unit: str = "",
    minimum: float | None = None,
    maximum: float | None = None,
    choices: Sequence[str] | None = None,
    choice_labels: Sequence[str] | None = None,
    step: float | None = None,
    decimals: int = 3,
    logarithmic: bool = False,
    requires_restart: bool = False,
    invalidates: str | None = None,
    tier: Tier = Tier.PREFERENCE,
    scene_overridable: bool = False,
    widget: str | None = None,
    advanced: bool = False,
) -> Any:
    """Declare one setting as a dataclass field.

    Returns a :func:`dataclasses.field` carrying the metadata that
    :func:`field_specs` later turns into a :class:`FieldSpec`.
    """
    resolved_kind = kind if kind is not None else _infer_kind(default, choices)
    length = len(default) if resolved_kind is Kind.VEC else None
    payload = {
        "kind": resolved_kind,
        "label": label,
        "category": category,
        "tooltip": tooltip,
        "unit": unit,
        "minimum": minimum,
        "maximum": maximum,
        "choices": tuple(choices) if choices is not None else None,
        "choice_labels": tuple(choice_labels) if choice_labels is not None else None,
        "step": step,
        "decimals": decimals,
        "logarithmic": logarithmic,
        "requires_restart": requires_restart,
        "invalidates": invalidates,
        "tier": tier,
        "scene_overridable": scene_overridable,
        "widget": widget,
        "length": length,
        "advanced": advanced,
    }
    metadata = {_SPEC_KEY: payload}
    if isinstance(default, (list, dict, set)):
        frozen = _freeze(default)
        return dataclasses.field(
            default_factory=lambda: _thaw(frozen), metadata=metadata
        )
    return dataclasses.field(default=default, metadata=metadata)


def group(
    factory: type[Any], *, label: str = "", tooltip: str = "", path: str | None = None
) -> Any:
    """Declare a nested group of settings.

    ``path`` overrides the dotted-path segment when the attribute name cannot be the
    documented one -- ``import.*`` is the case that forces this, since ``import`` is a
    Python keyword and cannot be a field name.
    """
    return dataclasses.field(
        default_factory=factory,
        metadata={
            _GROUP_KEY: {"label": label, "tooltip": tooltip, "type": factory, "path": path}
        },
    )


def group_segment(f: dataclasses.Field[Any]) -> str:
    """The dotted-path segment a group field contributes."""
    alias = f.metadata[_GROUP_KEY].get("path")
    return str(alias) if alias else f.name


def is_group_field(f: dataclasses.Field[Any]) -> bool:
    """True when a dataclass field is a nested settings group."""
    return _GROUP_KEY in f.metadata


def _infer_kind(default: Any, choices: Sequence[str] | None) -> Kind:
    """Best-guess value shape from the declared default."""
    if choices is not None:
        return Kind.ENUM
    if isinstance(default, bool):
        return Kind.BOOL
    if isinstance(default, int):
        return Kind.INT
    if isinstance(default, float):
        return Kind.FLOAT
    if isinstance(default, str):
        return Kind.COLOR if _is_hex_color(default) else Kind.STRING
    if isinstance(default, tuple):
        return Kind.VEC
    if isinstance(default, list):
        return Kind.LIST
    if isinstance(default, dict):
        return Kind.MAPPING
    raise SettingsError(f"cannot infer a setting kind from default {default!r}")


def _is_hex_color(value: str) -> bool:
    """``#rrggbb`` / ``#rrggbbaa`` test."""
    return (
        value.startswith("#")
        and len(value) in (7, 9)
        and all(c in "0123456789abcdefABCDEF" for c in value[1:])
    )


def _freeze(value: Any) -> Any:
    """Hashable snapshot of a mutable default, so the factory always yields a fresh copy."""
    if isinstance(value, dict):
        return tuple((k, _freeze(v)) for k, v in value.items())
    if isinstance(value, (list, set)):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    """Inverse of :func:`_freeze` for the shapes it produces."""
    if isinstance(value, tuple) and value and all(
        isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str) for v in value
    ):
        return {k: _thaw(v) for k, v in value}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


# --------------------------------------------------------------------------- walking
def field_specs(schema: type[Any], prefix: str = "") -> dict[str, FieldSpec]:
    """Flatten a schema dataclass tree into ``{dotted path: FieldSpec}``.

    Declaration order is preserved, which is what gives the generated Preferences dialog
    a sensible field order without a second ordering mechanism.
    """
    specs: dict[str, FieldSpec] = {}
    for f in dataclasses.fields(schema):
        if is_group_field(f):
            nested = f.metadata[_GROUP_KEY]["type"]
            specs.update(field_specs(nested, prefix=f"{prefix}{group_segment(f)}."))
            continue
        path = f"{prefix}{f.name}"
        payload = f.metadata.get(_SPEC_KEY)
        if payload is None:
            continue
        specs[path] = FieldSpec(
            path=path,
            name=f.name,
            default=_default_of(f),
            **payload,
        )
    return specs


def _default_of(f: dataclasses.Field[Any]) -> Any:
    """The declared default, materialising ``default_factory`` values."""
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
        return f.default_factory()  # type: ignore[misc]
    raise SettingsError(f"setting {f.name!r} has no default")


def iter_groups(schema: type[Any], prefix: str = "") -> Iterator[tuple[str, type[Any]]]:
    """Yield ``(dotted path, dataclass)`` for every nested group, depth-first."""
    for f in dataclasses.fields(schema):
        if not is_group_field(f):
            continue
        nested = f.metadata[_GROUP_KEY]["type"]
        path = f"{prefix}{group_segment(f)}"
        yield path, nested
        yield from iter_groups(nested, prefix=f"{path}.")


def build_from_resolved(
    schema: type[T], resolved: Mapping[str, Any], prefix: str = ""
) -> T:
    """Instantiate a schema dataclass from a flat ``{dotted path: value}`` mapping.

    This is how a live consumer gets a plain, immutable-feeling snapshot to read at
    speed -- for example the per-viewport ``ViewportConfig`` of spec v2 section 1.6 --
    without going through the store for every attribute access in a render loop.
    """
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(schema):  # type: ignore[arg-type]
        if is_group_field(f):
            nested = f.metadata[_GROUP_KEY]["type"]
            kwargs[f.name] = build_from_resolved(
                nested, resolved, prefix=f"{prefix}{group_segment(f)}."
            )
            continue
        path = f"{prefix}{f.name}"
        if path in resolved:
            kwargs[f.name] = resolved[path]
    return schema(**kwargs)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- coercion
_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f"}


def coerce_value(spec: FieldSpec, raw: Any) -> Any:
    """Convert ``raw`` (JSON, env string, CLI text, widget value) to the declared shape.

    Out-of-range numbers are *clamped* rather than rejected: a preferences file written
    by a newer build, or a driver that supports fewer MSAA samples than the file asks
    for, should degrade to something usable instead of refusing to load. Values that
    cannot be interpreted at all raise :class:`SettingsError`.
    """
    if spec.kind is Kind.BOOL:
        return _coerce_bool(spec, raw)
    if spec.kind is Kind.INT:
        return int(_clamp(spec, float(_number(spec, raw))))
    if spec.kind is Kind.FLOAT:
        return _clamp(spec, float(_number(spec, raw)))
    if spec.kind is Kind.ENUM:
        return _coerce_enum(spec, raw)
    if spec.kind is Kind.COLOR:
        return _coerce_color(spec, raw)
    if spec.kind is Kind.VEC:
        return _coerce_vec(spec, raw)
    if spec.kind in (Kind.STRING, Kind.PATH):
        return str(raw)
    if spec.kind is Kind.LIST:
        if isinstance(raw, (list, tuple)):
            return list(raw)
        raise SettingsError(f"{spec.path}: expected a list, got {raw!r}")
    if spec.kind is Kind.MAPPING:
        if isinstance(raw, Mapping):
            return dict(raw)
        raise SettingsError(f"{spec.path}: expected a mapping, got {raw!r}")
    raise SettingsError(f"{spec.path}: unsupported kind {spec.kind}")


def _coerce_bool(spec: FieldSpec, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    text = str(raw).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise SettingsError(f"{spec.path}: {raw!r} is not a boolean")


def _number(spec: FieldSpec, raw: Any) -> float:
    if isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, (int, float)):
        return float(raw)
    try:
        return float(str(raw).strip())
    except ValueError as exc:
        raise SettingsError(f"{spec.path}: {raw!r} is not a number") from exc


def _clamp(spec: FieldSpec, value: float) -> float:
    if not math.isfinite(value):
        raise SettingsError(f"{spec.path}: {value!r} is not finite")
    if spec.minimum is not None:
        value = max(value, spec.minimum)
    if spec.maximum is not None:
        value = min(value, spec.maximum)
    return value


def _coerce_enum(spec: FieldSpec, raw: Any) -> str:
    text = str(raw)
    choices = spec.choices or ()
    if text in choices:
        return text
    lowered = {c.lower(): c for c in choices}
    if text.lower() in lowered:
        return lowered[text.lower()]
    raise SettingsError(
        f"{spec.path}: {raw!r} is not one of {', '.join(choices)}"
    )


def _coerce_color(spec: FieldSpec, raw: Any) -> str:
    if isinstance(raw, (list, tuple)):
        # Accept both 0..1 floats and 0..255 integers; a channel of exactly 1 is
        # ambiguous, and reading it as full-scale white matches every other tool.
        channels = [
            max(0, min(255, round(float(c) * 255 if float(c) <= 1.0 else float(c))))
            for c in raw
        ]
        return "#" + "".join(f"{c:02x}" for c in channels)
    text = str(raw).strip()
    if not text.startswith("#"):
        text = "#" + text
    if not _is_hex_color(text):
        raise SettingsError(f"{spec.path}: {raw!r} is not a #rrggbb colour")
    return text.lower()


def _coerce_vec(spec: FieldSpec, raw: Any) -> tuple[float, ...]:
    if isinstance(raw, str):
        parts: Sequence[Any] = [p for p in raw.replace(",", " ").split() if p]
    elif isinstance(raw, (list, tuple)):
        parts = raw
    else:
        raise SettingsError(f"{spec.path}: {raw!r} is not a vector")
    if spec.length is not None and len(parts) != spec.length:
        raise SettingsError(
            f"{spec.path}: expected {spec.length} components, got {len(parts)}"
        )
    return tuple(_clamp(spec, float(p)) for p in parts)


def to_jsonable(value: Any) -> Any:
    """JSON-safe form of a coerced setting value."""
    if isinstance(value, tuple):
        return list(value)
    return value
