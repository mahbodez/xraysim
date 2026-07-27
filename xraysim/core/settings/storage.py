"""Settings persistence: human-readable JSON, versioned, migrated (spec v2 section 5.3).

One file per tier, in a platform-appropriate config directory, written as **nested,
indented JSON** so that a configuration can be read, diffed, version-controlled and
shared. ``QSettings`` is deliberately not used for the preference or scene tiers: on
Windows it writes to the registry, which is opaque, un-diffable and un-shareable, and
researchers need to inspect and share their configurations. (It remains the right tool
for window geometry blobs, which live in the GUI layer.)

Two properties this module guarantees:

* **Unknown keys survive a round-trip.** A file written by a newer build keeps its
  unrecognised entries when an older build loads and re-saves it, so switching between
  versions does not silently discard settings.
* **Migrations are ordered and backed up.** Every file carries ``schema_version``; on
  load the registered migrations are applied in sequence and the original is copied to
  ``<name>.bak.<version>`` before the migrated form is written back.

This module never imports Qt.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xraysim.core.logging_config import get_logger
from xraysim.core.settings.spec import FieldSpec, SettingsError, coerce_value, to_jsonable
from xraysim.core.settings.store import Layer, SettingsStore

__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "MIGRATIONS",
    "Migration",
    "SettingsDocument",
    "config_dir",
    "flatten",
    "load_document",
    "load_preferences",
    "load_session",
    "preferences_path",
    "save_document",
    "save_preferences",
    "save_session",
    "scene_settings_from_dict",
    "scene_settings_to_dict",
    "session_path",
    "unflatten",
]

logger = get_logger(__name__)

CONFIG_SCHEMA_VERSION = 1
"""Bump whenever a released schema change needs a migration below."""

APP_NAME = "xraysim"


# --------------------------------------------------------------------------- locations
def config_dir() -> Path:
    """Platform-appropriate configuration directory.

    Uses ``platformdirs`` when it is installed and falls back to the same conventions
    otherwise, because the core must stay importable with nothing but numpy present
    (validation test V14) and ``platformdirs`` is not a hard dependency.
    ``XRAYSIM_CONFIG_DIR`` overrides both, which is what makes the tests hermetic.
    """
    override = os.environ.get("XRAYSIM_CONFIG_DIR")
    if override:
        return Path(override)
    try:
        import platformdirs

        return Path(platformdirs.user_config_dir(APP_NAME, appauthor=False))
    except ImportError:
        pass
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_NAME


def preferences_path() -> Path:
    """Where the application-preferences tier is stored."""
    return config_dir() / "preferences.json"


def session_path() -> Path:
    """Where the session tier (last directories, MRU) is stored."""
    return config_dir() / "session.json"


# --------------------------------------------------------------------------- flattening
def flatten(data: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested JSON object -> ``{dotted path: value}``.

    Mappings are descended into; lists and scalars are leaves. A settings value that is
    itself a mapping (the transfer function, say) is therefore declared with
    :attr:`~xraysim.core.settings.spec.Kind.MAPPING` and stored as a *list* of entries
    rather than an object, so that it cannot be mistaken for a nested group.
    """
    out: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, prefix=f"{path}."))
        else:
            out[path] = value
    return out


def unflatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """``{dotted path: value}`` -> nested JSON object."""
    root: dict[str, Any] = {}
    for path, value in values.items():
        parts = path.split(".")
        node: MutableMapping[str, Any] = root
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):  # pragma: no cover - defensive
                raise SettingsError(f"path collision writing {path!r}")
            node = child
        node[parts[-1]] = to_jsonable(value)
    return root


# --------------------------------------------------------------------------- migration
@dataclass(frozen=True)
class Migration:
    """One ordered schema migration over the *nested* document form."""

    from_version: int
    to_version: int
    describe: str
    apply: Callable[[dict[str, Any]], dict[str, Any]]


MIGRATIONS: list[Migration] = []
"""Ordered migrations, oldest first.

Empty at schema version 1. When a released setting is renamed or restructured, append a
``Migration`` here rather than adding a compatibility shim at the point of use -- the
whole reason the files carry a version is so that exactly one place knows about the old
shape.
"""


def migrate(data: dict[str, Any]) -> tuple[dict[str, Any], int, bool]:
    """Bring a loaded document up to :data:`CONFIG_SCHEMA_VERSION`.

    Returns ``(document, original version, migrated?)``.
    """
    version = int(data.get("schema_version", CONFIG_SCHEMA_VERSION))
    original = version
    migrated = False
    for step in MIGRATIONS:
        if step.from_version == version:
            logger.info("migrating settings %d -> %d (%s)",
                        step.from_version, step.to_version, step.describe)
            data = step.apply(data)
            version = step.to_version
            migrated = True
    if version > CONFIG_SCHEMA_VERSION:
        logger.warning(
            "settings file schema_version %d is newer than this build understands (%d); "
            "unrecognised entries are preserved but not applied",
            version, CONFIG_SCHEMA_VERSION,
        )
    data["schema_version"] = version
    return data, original, migrated


# --------------------------------------------------------------------------- documents
@dataclass
class SettingsDocument:
    """A loaded settings file: recognised values plus everything else, verbatim."""

    path: Path
    version: int = CONFIG_SCHEMA_VERSION
    values: dict[str, Any] = field(default_factory=dict)
    """Flat ``{dotted path: coerced value}`` for paths the schema knows."""

    unknown: dict[str, Any] = field(default_factory=dict)
    """Flat ``{dotted path: raw value}`` for paths it does not -- preserved on save."""

    migrated: bool = False
    original_version: int = CONFIG_SCHEMA_VERSION

    def to_json(self) -> dict[str, Any]:
        """Nested document ready to write."""
        merged: dict[str, Any] = dict(self.unknown)
        merged.update({p: to_jsonable(v) for p, v in self.values.items()})
        document = unflatten(merged)
        document["schema_version"] = CONFIG_SCHEMA_VERSION
        return document


def load_document(
    path: Path, specs: Mapping[str, FieldSpec], *, backup_on_migrate: bool = True
) -> SettingsDocument:
    """Read one settings file, migrating and validating it."""
    document = SettingsDocument(path=path)
    if not path.exists():
        return document
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("could not read settings from %s: %s -- using defaults", path, exc)
        return document
    if not isinstance(raw, dict):
        logger.error("%s does not contain a JSON object -- using defaults", path)
        return document

    raw, original, migrated = migrate(raw)
    document.version = int(raw.get("schema_version", CONFIG_SCHEMA_VERSION))
    document.original_version = original
    document.migrated = migrated
    if migrated and backup_on_migrate:
        _backup(path, original)

    flat = flatten(raw)
    flat.pop("schema_version", None)
    for dotted, value in flat.items():
        spec = specs.get(dotted)
        if spec is None:
            document.unknown[dotted] = value
            continue
        try:
            document.values[dotted] = coerce_value(spec, value)
        except SettingsError as exc:
            logger.warning("%s: ignoring %s (%s)", path.name, dotted, exc)
    logger.debug(
        "loaded %d setting(s) and preserved %d unknown key(s) from %s",
        len(document.values), len(document.unknown), path,
    )
    return document


def _backup(path: Path, version: int) -> None:
    """Copy the pre-migration file aside as ``<name>.bak.<version>``."""
    target = path.with_suffix(path.suffix + f".bak.{version}")
    try:
        shutil.copy2(path, target)
        logger.info("backed up %s to %s before migrating", path.name, target.name)
    except OSError as exc:  # pragma: no cover - defensive
        logger.warning("could not back up %s: %s", path, exc)


def save_document(document: SettingsDocument) -> Path:
    """Write a document atomically, creating the directory if needed."""
    document.path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document.to_json(), indent=2, sort_keys=True) + "\n"
    temporary = document.path.with_suffix(document.path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, document.path)
    logger.debug("wrote %d setting(s) to %s", len(document.values), document.path)
    return document.path


# --------------------------------------------------------------------------- tiers
def load_preferences(store: SettingsStore, path: Path | None = None) -> SettingsDocument:
    """Load the preference tier into :data:`Layer.USER`."""
    document = load_document(path or preferences_path(), store.specs)
    store.update(document.values, layer=Layer.USER)
    if document.migrated:
        save_document(document)
    return document


def save_preferences(store: SettingsStore, path: Path | None = None) -> Path:
    """Write the preference tier from :data:`Layer.USER`.

    Only paths the user actually changed are written, so the file stays a readable diff
    of "what I did differently" rather than a dump of every default.
    """
    target = path or preferences_path()
    document = load_document(target, store.specs, backup_on_migrate=False)
    document.values = {
        p: v
        for p, v in store.layer_values(Layer.USER).items()
        if p in store.specs and store.specs[p].tier.value != "session"
    }
    return save_document(document)


def load_session(store: SettingsStore, path: Path | None = None) -> SettingsDocument:
    """Load the session tier into :data:`Layer.USER` (session paths are never in a scene)."""
    document = load_document(path or session_path(), store.specs)
    session_only = {
        p: v for p, v in document.values.items()
        if p in store.specs and store.specs[p].tier.value == "session"
    }
    store.update(session_only, layer=Layer.USER)
    return document


def save_session(store: SettingsStore, path: Path | None = None) -> Path:
    """Write the session tier."""
    target = path or session_path()
    document = load_document(target, store.specs, backup_on_migrate=False)
    document.values = {
        p: v
        for p, v in store.layer_values(Layer.USER).items()
        if p in store.specs and store.specs[p].tier.value == "session"
    }
    return save_document(document)


# --------------------------------------------------------------------------- scene tier
def scene_settings_to_dict(store: SettingsStore) -> dict[str, Any]:
    """The scene-tier payload for a ``.json`` scene file.

    Contains scene-tier settings plus any preference-tier setting the scene overrides
    (the :class:`~xraysim.core.settings.store.Overridable` case of section 5.1).
    """
    values = {
        p: v for p, v in store.layer_values(Layer.SCENE).items() if p in store.specs
    }
    if not values:
        return {}
    document = unflatten(values)
    document["schema_version"] = CONFIG_SCHEMA_VERSION
    return document


def scene_settings_from_dict(store: SettingsStore, data: Mapping[str, Any] | None) -> list[str]:
    """Load a scene's settings payload into :data:`Layer.SCENE`.

    The layer is cleared first: settings from the previously open scene must not leak
    into the new one.
    """
    store.clear_layer(Layer.SCENE)
    if not data:
        return []
    payload = dict(data)
    payload, _original, _migrated = migrate(payload)
    flat = flatten(payload)
    flat.pop("schema_version", None)
    return store.update(flat, layer=Layer.SCENE)
