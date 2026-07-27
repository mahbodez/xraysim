"""Centralised settings (spec v2 section 5).

Three tiers, kept strictly separate (section 5.1):

==========================  ===========================  =================================
Tier                        Lives in                     Examples
==========================  ===========================  =================================
Application preferences     user config file             theme, AA, nav sensitivity, keymap
Scene settings              the ``.json`` scene file     display state, crop boxes, TF
Session state               local state file             last directories, recent files
==========================  ===========================  =================================

A setting belongs to exactly one tier. Where a value plausibly belongs to two -- viewport
background colour is the canonical example -- the preference is the *default* and the
scene stores an *override*, resolved through the explicit
:class:`~xraysim.core.settings.store.Overridable` type rather than ad-hoc ``is not None``
checks scattered around the codebase.

Precedence (section 5.4, documented in ``docs/settings.md``)::

    schema defaults  <  user preferences file  <  scene file overrides
                     <  XRAYSIM_* environment variables  <  CLI flags  <  runtime API calls

Nothing here imports Qt. The batch API loads this same schema, so a headless render is
reproducible from the resolved settings written into its sidecar JSON (section 5.8).

Typical use::

    from xraysim.core.settings import settings

    settings().subscribe("viewport.aa.*", viewport.on_aa_changed)
    settings().get("viewport.aa.msaa_samples")
"""

from __future__ import annotations

from typing import Any

from xraysim.core.settings.keymap import ACTIONS, KeyAction, Keymap, KeymapConflictError
from xraysim.core.settings.schema import Preferences, ViewportSettings
from xraysim.core.settings.spec import (
    FieldSpec,
    Kind,
    SettingsError,
    Tier,
    field_specs,
    group,
    setting,
)
from xraysim.core.settings.storage import (
    CONFIG_SCHEMA_VERSION,
    config_dir,
    load_preferences,
    load_session,
    preferences_path,
    save_preferences,
    save_session,
    scene_settings_from_dict,
    scene_settings_to_dict,
    session_path,
)
from xraysim.core.settings.store import (
    Layer,
    Overridable,
    SettingChanged,
    SettingsStore,
    change_kind_for,
    path_to_env_var,
)

__all__ = [
    "ACTIONS",
    "CONFIG_SCHEMA_VERSION",
    "FieldSpec",
    "KeyAction",
    "Keymap",
    "KeymapConflictError",
    "Kind",
    "Layer",
    "Overridable",
    "Preferences",
    "SettingChanged",
    "SettingsError",
    "SettingsStore",
    "Tier",
    "ViewportSettings",
    "change_kind_for",
    "config_dir",
    "field_specs",
    "group",
    "keymap",
    "load_preferences",
    "load_session",
    "path_to_env_var",
    "preferences_path",
    "reset_settings",
    "save_preferences",
    "save_session",
    "scene_settings_from_dict",
    "scene_settings_to_dict",
    "session_path",
    "setting",
    "settings",
]

_store: SettingsStore | None = None
_keymap: Keymap | None = None


def settings() -> SettingsStore:
    """The process-wide settings store, created on first use.

    A module-level singleton rather than a parameter threaded through every constructor:
    the store is read from render loops, widget constructors and the batch API alike, and
    its layering already models the only variation that matters.
    """
    global _store
    if _store is None:
        _store = SettingsStore()
        _store.apply_env()
    return _store


def keymap() -> Keymap:
    """The process-wide keymap, loaded from the user's overrides on first use."""
    global _keymap
    if _keymap is None:
        _keymap = Keymap.load()
    return _keymap


def reset_settings(store: SettingsStore | None = None, km: Keymap | None = None) -> None:
    """Replace the process-wide store and keymap. For tests and for ``--no-config`` runs."""
    global _store, _keymap
    _store = store
    _keymap = km


def resolved_for_sidecar() -> dict[str, Any]:
    """Every effective setting, flat, for a render's sidecar JSON (section 5.8).

    Writing the fully resolved settings alongside each render is what makes a dataset
    reproducible from its metadata alone, without also shipping the config files that
    produced it.
    """
    return settings().resolved()
