"""The settings store: layered precedence, typed change propagation (spec v2 section 5).

Precedence, exactly as documented in ``docs/settings.md`` (section 5.4)::

    schema defaults  <  user preferences file  <  scene file overrides
                     <  XRAYSIM_* environment variables  <  CLI flags  <  runtime API calls

Each source is a *layer*. A layer holds only the paths it actually sets, so "reset to
default" is a deletion rather than a write of the default value, and a preferences file
never has to enumerate settings the user did not touch.

Change propagation is a typed signal bus with dotted-path subscription::

    settings.subscribe("viewport.aa.*", viewport.on_aa_changed)

There is no polling and no ``QTimer`` re-reading config. Every field's declared
``invalidates`` maps onto the *existing* render-cache dirty flags of original spec
section 7.3 -- :func:`change_kind_for` is that mapping, and it is the only one; no second
invalidation mechanism is introduced.

This module never imports Qt.
"""

from __future__ import annotations

import enum
import fnmatch
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from xraysim.core.logging_config import get_logger
from xraysim.core.settings.spec import (
    FieldSpec,
    Kind,
    SettingsError,
    Tier,
    build_from_resolved,
    coerce_value,
    field_specs,
)

__all__ = [
    "ENV_PREFIX",
    "Layer",
    "Overridable",
    "SettingChanged",
    "SettingsStore",
    "change_kind_for",
    "env_overrides",
    "path_to_env_var",
]

logger = get_logger(__name__)

T = TypeVar("T")

ENV_PREFIX = "XRAYSIM_"
"""Environment overrides use ``__`` for the dotted separator: ``XRAYSIM_VIEWPORT__AA__MODE``."""

_MISSING: Any = object()
"""Sentinel distinguishing "no fallback given" from an explicit ``None`` fallback."""


class Layer(enum.IntEnum):
    """Override sources, ordered by precedence (section 5.4). Higher wins."""

    DEFAULT = 0
    USER = 1
    SCENE = 2
    ENV = 3
    CLI = 4
    RUNTIME = 5


@dataclass(frozen=True)
class SettingChanged:
    """One resolved-value change, delivered to dotted-path subscribers."""

    path: str
    value: Any
    previous: Any
    spec: FieldSpec
    layer: Layer
    """Which layer was written. The *effective* value may come from a higher one."""


Listener = Callable[[SettingChanged], None]


@dataclass(frozen=True)
class Overridable(Generic[T]):
    """A preference default plus an optional scene override (section 5.1).

    Settings that plausibly belong to two tiers -- viewport background colour is the
    canonical example -- are modelled explicitly instead of by scattering
    ``if scene_value is not None`` checks through the codebase. The store resolves
    :attr:`value`; callers that need to *show* whether a scene overrides the user's
    preference read :attr:`is_overridden`.
    """

    base: T
    override: T | None = None

    @property
    def value(self) -> T:
        """The effective value."""
        return self.base if self.override is None else self.override

    @property
    def is_overridden(self) -> bool:
        """True when the scene supplies its own value."""
        return self.override is not None


# --------------------------------------------------------------------------- invalidation
def change_kind_for(spec: FieldSpec) -> Any:
    """The :class:`~xraysim.core.events.ChangeKind` a setting invalidates, or ``None``.

    ``invalidates="viewport"`` means "redraw the OpenGL viewport"; it has no X-ray
    render consequence at all and deliberately returns ``None`` here so that changing,
    say, the grid colour cannot dirty Pass A.
    """
    name = spec.invalidates
    if not name or name == "viewport":
        return None
    from xraysim.core.events import ChangeKind

    try:
        return ChangeKind[name]
    except KeyError:  # pragma: no cover - defensive; caught by the schema test
        logger.warning("setting %s declares unknown invalidates=%r", spec.path, name)
        return None


# --------------------------------------------------------------------------- env / CLI
def path_to_env_var(path: str) -> str:
    """``viewport.aa.mode`` -> ``XRAYSIM_VIEWPORT__AA__MODE``."""
    return ENV_PREFIX + path.replace(".", "__").upper()


def env_overrides(
    specs: Mapping[str, FieldSpec], environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Collect ``XRAYSIM_*`` overrides that name a known setting."""
    env = os.environ if environ is None else environ
    lookup = {path_to_env_var(p): p for p in specs}
    return {lookup[k]: v for k, v in env.items() if k in lookup}


# --------------------------------------------------------------------------- store
class SettingsStore:
    """Layered settings with typed change propagation."""

    def __init__(self, schema: type[Any] | None = None) -> None:
        if schema is None:
            from xraysim.core.settings.schema import Preferences

            schema = Preferences
        self.schema: type[Any] = schema
        self._specs: dict[str, FieldSpec] = field_specs(schema)
        self._layers: dict[Layer, dict[str, Any]] = {layer: {} for layer in Layer}
        self._layers[Layer.DEFAULT] = {p: s.default for p, s in self._specs.items()}
        self._listeners: list[tuple[str, Listener]] = []
        self._muted: int = 0
        self._pending: dict[str, SettingChanged] = {}

    # ------------------------------------------------------------------ schema access
    @property
    def specs(self) -> Mapping[str, FieldSpec]:
        """Every declared setting, in declaration order."""
        return self._specs

    def spec(self, path: str) -> FieldSpec:
        """The declaration for ``path``."""
        try:
            return self._specs[path]
        except KeyError:
            raise SettingsError(f"unknown setting {path!r}") from None

    def __contains__(self, path: object) -> bool:
        return path in self._specs

    def paths(self, pattern: str = "*") -> list[str]:
        """Declared paths matching a glob."""
        return [p for p in self._specs if fnmatch.fnmatchcase(p, pattern)]

    def search(self, query: str) -> list[FieldSpec]:
        """Settings whose path, label, tooltip or category contains ``query``.

        Searching tooltips is what makes "aliasing" find the AA settings (section 5.9)
        even though no label contains that word.
        """
        needle = query.strip().lower()
        if not needle:
            return list(self._specs.values())
        return [s for s in self._specs.values() if needle in s.search_text]

    def categories(self) -> list[str]:
        """Distinct category paths, in declaration order."""
        seen: dict[str, None] = {}
        for spec in self._specs.values():
            seen.setdefault(spec.category, None)
        return list(seen)

    # ------------------------------------------------------------------ resolution
    def get(self, path: str, default: Any = _MISSING) -> Any:
        """The effective value of ``path`` after applying precedence."""
        if path not in self._specs:
            if default is not _MISSING:
                return default
            raise SettingsError(f"unknown setting {path!r}")
        for layer in reversed(Layer):
            values = self._layers[layer]
            if path in values:
                return values[path]
        return self._specs[path].default

    def source_layer(self, path: str) -> Layer:
        """Which layer supplies the effective value of ``path``."""
        self.spec(path)
        for layer in reversed(Layer):
            if path in self._layers[layer]:
                return layer
        return Layer.DEFAULT

    def overridable(self, path: str) -> Overridable[Any]:
        """The preference value plus any *scene* override, as an explicit pair.

        Layers above ``SCENE`` (env, CLI, runtime) still win when present; they are
        folded into the override so that :attr:`Overridable.value` is always the
        effective value.
        """
        spec = self.spec(path)
        base = spec.default
        for layer in (Layer.DEFAULT, Layer.USER):
            if path in self._layers[layer]:
                base = self._layers[layer][path]
        override: Any = None
        for layer in (Layer.SCENE, Layer.ENV, Layer.CLI, Layer.RUNTIME):
            if path in self._layers[layer]:
                override = self._layers[layer][path]
        return Overridable(base=base, override=override)

    def resolved(self, pattern: str = "*") -> dict[str, Any]:
        """Flat ``{path: effective value}`` for every declared setting matching ``pattern``."""
        return {p: self.get(p) for p in self._specs if fnmatch.fnmatchcase(p, pattern)}

    def snapshot(self, schema: type[T], prefix: str = "") -> T:
        """Materialise a schema dataclass from the current effective values.

        ``store.snapshot(ViewportSettings, "viewport")`` gives the per-viewport config
        object of section 1.6: a plain dataclass that a render loop can read without
        touching the store.
        """
        prefix = f"{prefix}." if prefix and not prefix.endswith(".") else prefix
        return build_from_resolved(schema, self.resolved(), prefix=prefix)

    # ------------------------------------------------------------------ mutation
    def set(self, path: str, value: Any, *, layer: Layer = Layer.RUNTIME) -> bool:
        """Write ``value`` into ``layer``. Returns True if the *effective* value changed."""
        spec = self.spec(path)
        coerced = coerce_value(spec, value)
        before = self.get(path)
        self._layers[layer][path] = coerced
        after = self.get(path)
        if _equal(before, after):
            return False
        self._emit(SettingChanged(path, after, before, spec, layer))
        return True

    def update(
        self, values: Mapping[str, Any], *, layer: Layer = Layer.RUNTIME, strict: bool = False
    ) -> list[str]:
        """Write many paths at once; returns the paths whose effective value changed.

        Unknown paths are skipped with a warning unless ``strict``. Preserving rather
        than rejecting them is what lets a config written by a newer build round-trip
        (section 5.3) -- the *file* keeps them; the store just does not resolve them.
        """
        changed: list[str] = []
        with self.batch():
            for path, value in values.items():
                if path not in self._specs:
                    if strict:
                        raise SettingsError(f"unknown setting {path!r}")
                    logger.debug("ignoring unknown setting %r", path)
                    continue
                try:
                    if self.set(path, value, layer=layer):
                        changed.append(path)
                except SettingsError as exc:
                    if strict:
                        raise
                    logger.warning("ignoring bad value for %s: %s", path, exc)
        return changed

    def unset(self, path: str, layer: Layer) -> bool:
        """Remove ``path`` from one layer (a "reset to default" at that tier)."""
        spec = self.spec(path)
        if path not in self._layers[layer] or layer is Layer.DEFAULT:
            return False
        before = self.get(path)
        del self._layers[layer][path]
        after = self.get(path)
        if _equal(before, after):
            return False
        self._emit(SettingChanged(path, after, before, spec, layer))
        return True

    def reset(self, pattern: str = "*", *, layer: Layer = Layer.USER) -> list[str]:
        """Reset every matching path in ``layer`` back to what lower layers provide."""
        changed: list[str] = []
        with self.batch():
            for path in list(self._layers[layer]):
                if fnmatch.fnmatchcase(path, pattern) and self.unset(path, layer):
                    changed.append(path)
        return changed

    def clear_layer(self, layer: Layer) -> list[str]:
        """Drop a whole layer (used when a scene is closed)."""
        return self.reset("*", layer=layer)

    def layer_values(self, layer: Layer) -> dict[str, Any]:
        """The raw contents of one layer -- what gets written to that tier's file."""
        return dict(self._layers[layer])

    def is_modified(self, path: str, layer: Layer = Layer.USER) -> bool:
        """True when ``layer`` supplies its own value for ``path``."""
        return path in self._layers[layer]

    # ------------------------------------------------------------------ tiers
    def tier_values(self, tier: Tier, layer: Layer) -> dict[str, Any]:
        """Values in ``layer`` that belong to ``tier``.

        The tier decides *which file* a value is written to; the layer decides
        precedence. Keeping them separate is what allows a scene to override a
        preference-tier setting without the setting changing tier.
        """
        return {
            p: v
            for p, v in self._layers[layer].items()
            if p in self._specs
            and (
                self._specs[p].tier is tier
                or (tier is Tier.SCENE and self._specs[p].scene_overridable)
            )
        }

    def apply_env(self, environ: Mapping[str, str] | None = None) -> list[str]:
        """Apply ``XRAYSIM_*`` environment overrides."""
        overrides = env_overrides(self._specs, environ)
        if overrides:
            logger.info("applying %d environment setting override(s)", len(overrides))
        return self.update(overrides, layer=Layer.ENV)

    def apply_cli(self, assignments: Iterable[str]) -> list[str]:
        """Apply ``--set path=value`` style CLI overrides."""
        values: dict[str, Any] = {}
        for item in assignments:
            path, sep, raw = item.partition("=")
            if not sep:
                raise SettingsError(f"expected path=value, got {item!r}")
            values[path.strip()] = raw
        return self.update(values, layer=Layer.CLI, strict=True)

    # ------------------------------------------------------------------ signals
    def subscribe(self, pattern: str, listener: Listener) -> Callable[[], None]:
        """Call ``listener`` for changes to paths matching a dotted glob.

        Returns an unsubscribe callable, so a panel being torn down can detach without
        the store holding a reference to a dead widget.
        """
        entry = (pattern, listener)
        self._listeners.append(entry)

        def _unsubscribe() -> None:
            if entry in self._listeners:
                self._listeners.remove(entry)

        return _unsubscribe

    def unsubscribe(self, listener: Listener) -> None:
        """Remove every subscription for ``listener``."""
        self._listeners = [e for e in self._listeners if e[1] is not listener]

    def batch(self) -> _Batch:
        """Context manager coalescing many writes into one notification per path."""
        return _Batch(self)

    def _emit(self, event: SettingChanged) -> None:
        """Deliver, or queue while a batch is open."""
        if self._muted:
            previous = self._pending.get(event.path)
            # Keep the *original* previous value so a batch reports one net change.
            merged = event if previous is None else SettingChanged(
                event.path, event.value, previous.previous, event.spec, event.layer
            )
            self._pending[event.path] = merged
            return
        for pattern, listener in list(self._listeners):
            if not fnmatch.fnmatchcase(event.path, pattern):
                continue
            try:
                listener(event)
            except Exception:  # pragma: no cover - defensive, mirrors core.events.Signal
                logger.exception("settings listener %r failed for %s", listener, event.path)

    def _flush(self) -> None:
        """Deliver everything queued by a batch."""
        pending = list(self._pending.values())
        self._pending.clear()
        for event in pending:
            if not _equal(event.value, event.previous):
                self._emit(event)


class _Batch:
    """Suppress notifications until the outermost batch exits."""

    def __init__(self, store: SettingsStore) -> None:
        self._store = store

    def __enter__(self) -> SettingsStore:
        self._store._muted += 1
        return self._store

    def __exit__(self, *exc: object) -> None:
        self._store._muted -= 1
        if self._store._muted == 0:
            self._store._flush()


def _equal(a: Any, b: Any) -> bool:
    """Value equality that treats lists and tuples of numbers alike."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


def iter_specs_by_category(specs: Mapping[str, FieldSpec]) -> Iterator[tuple[str, list[FieldSpec]]]:
    """Group declarations by category, preserving declaration order within each."""
    grouped: dict[str, list[FieldSpec]] = {}
    for spec in specs.values():
        grouped.setdefault(spec.category, []).append(spec)
    yield from grouped.items()


def kind_is_numeric(kind: Kind) -> bool:
    """True for kinds a scrub widget can drag."""
    return kind in (Kind.INT, Kind.FLOAT, Kind.VEC)
