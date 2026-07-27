"""GUI themes: named colour palettes applied instantly via ``QApplication.setStyleSheet``.

The chrome is entirely stylesheet-driven (specification section 10). Changing theme never
requires a restart: the active ``QApplication`` stylesheet is swapped in place, and
widgets that use ``role`` dynamic properties (muted / warning / ok / error) pick up the
new colours on the next style polish.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from xraysim.gui.theme.stylesheet import build_stylesheet

__all__ = [
    "DEFAULT_THEME",
    "THEMES",
    "Theme",
    "apply_theme",
    "current_colors",
    "current_theme_id",
    "load_saved_theme",
    "save_theme",
    "set_label_role",
    "stylesheet_for",
    "theme_ids",
    "theme_labels",
]

DEFAULT_THEME = "graphite"

SETTING_PATH = "app.theme"
"""The theme is an application preference (spec v2 section 5.1), stored in the
human-readable preferences file rather than in ``QSettings`` -- which on Windows means
the registry, and a configuration a researcher cannot inspect or share."""

_current_id: str = DEFAULT_THEME


@dataclass(frozen=True)
class Theme:
    """A named UI colour palette."""

    id: str
    label: str
    colors: Mapping[str, str]


def _palette(
    *,
    bg: str,
    bg_alt: str,
    panel: str,
    panel_dark: str,
    border: str,
    text: str,
    text_dim: str,
    accent: str,
    accent_dim: str,
    hover: str,
    scroll: str,
    warning: str = "#d9a441",
    error: str = "#d95c4a",
    ok: str = "#63b56a",
    image_well: str | None = None,
    axis_x: str = "#d95c5c",
    axis_y: str = "#7bd95c",
    axis_z: str = "#5c8cd9",
) -> dict[str, str]:
    return {
        "bg": bg,
        "bg_alt": bg_alt,
        "panel": panel,
        "panel_dark": panel_dark,
        "border": border,
        "text": text,
        "text_dim": text_dim,
        "accent": accent,
        "accent_dim": accent_dim,
        "hover": hover,
        "scroll": scroll,
        "warning": warning,
        "error": error,
        "ok": ok,
        "image_well": image_well or panel_dark,
        "axis_x": axis_x,
        "axis_y": axis_y,
        "axis_z": axis_z,
    }


THEMES: dict[str, Theme] = {
    "graphite": Theme(
        id="graphite",
        label="Graphite",
        colors=_palette(
            bg="#2b2b2b",
            bg_alt="#333333",
            panel="#3c3c3c",
            panel_dark="#2a2a2a",
            border="#1e1e1e",
            text="#d8d8d8",
            text_dim="#9a9a9a",
            accent="#4a90d9",
            accent_dim="#35618f",
            hover="#464646",
            scroll="#555555",
        ),
    ),
    "midnight": Theme(
        id="midnight",
        label="Midnight",
        colors=_palette(
            bg="#0f1419",
            bg_alt="#151b22",
            panel="#1a2330",
            panel_dark="#0c1016",
            border="#243044",
            text="#d6e2f0",
            text_dim="#7f93a8",
            accent="#3dbbdb",
            accent_dim="#1f6f82",
            hover="#243044",
            scroll="#3a4d63",
            image_well="#080b10",
        ),
    ),
    "slate": Theme(
        id="slate",
        label="Slate",
        colors=_palette(
            bg="#1e242b",
            bg_alt="#252c35",
            panel="#2a333d",
            panel_dark="#171c22",
            border="#0f1318",
            text="#e2e8ee",
            text_dim="#8b98a8",
            accent="#4db6a0",
            accent_dim="#2d6f61",
            hover="#36414d",
            scroll="#4a5868",
        ),
    ),
    "carbon": Theme(
        id="carbon",
        label="Carbon",
        colors=_palette(
            bg="#161616",
            bg_alt="#1d1d1d",
            panel="#262626",
            panel_dark="#111111",
            border="#050505",
            text="#f0f0f0",
            text_dim="#8c8c8c",
            accent="#42be65",
            accent_dim="#198038",
            hover="#333333",
            scroll="#525252",
            warning="#f1c21b",
            error="#fa4d56",
            ok="#42be65",
        ),
    ),
    "high_contrast": Theme(
        id="high_contrast",
        label="High Contrast",
        colors=_palette(
            bg="#000000",
            bg_alt="#121212",
            panel="#1a1a1a",
            panel_dark="#000000",
            border="#ffffff",
            text="#ffffff",
            text_dim="#c8c8c8",
            accent="#ffe600",
            accent_dim="#998a00",
            hover="#2a2a2a",
            scroll="#ffffff",
            warning="#ffcc00",
            error="#ff5555",
            ok="#55ff55",
            image_well="#000000",
        ),
    ),
    "paper": Theme(
        id="paper",
        label="Paper",
        colors=_palette(
            bg="#f4f6f8",
            bg_alt="#e8ecf0",
            panel="#ffffff",
            panel_dark="#eef1f4",
            border="#c5ced6",
            text="#1c242c",
            text_dim="#5b6b7a",
            accent="#0b6bcb",
            accent_dim="#084d94",
            hover="#dfe6ed",
            scroll="#9aa8b5",
            warning="#9a6700",
            error="#b42318",
            ok="#067647",
            image_well="#d9dee5",
            axis_x="#c62828",
            axis_y="#2e7d32",
            axis_z="#1565c0",
        ),
    ),
    "nordic": Theme(
        id="nordic",
        label="Nordic",
        colors=_palette(
            bg="#2e3440",
            bg_alt="#3b4252",
            panel="#434c5e",
            panel_dark="#292e39",
            border="#232831",
            text="#eceff4",
            text_dim="#a0a8b8",
            accent="#88c0d0",
            accent_dim="#5e81ac",
            hover="#4c566a",
            scroll="#616e85",
            warning="#ebcb8b",
            error="#bf616a",
            ok="#a3be8c",
            image_well="#242933",
        ),
    ),
}


def stylesheet_for(colors: Mapping[str, str]) -> str:
    """Build a full application stylesheet from a colour map."""
    return build_stylesheet(colors)


def theme_ids() -> list[str]:
    """Stable theme identifiers in display order."""
    return list(THEMES)


def theme_labels() -> list[tuple[str, str]]:
    """``(id, label)`` pairs for menus and combos."""
    return [(theme.id, theme.label) for theme in THEMES.values()]


def current_theme_id() -> str:
    """Id of the theme last applied in this process."""
    return _current_id


def current_colors() -> Mapping[str, str]:
    """Colour map for the active theme."""
    return THEMES[_current_id if _current_id in THEMES else DEFAULT_THEME].colors


def load_saved_theme() -> str:
    """Read the user's preferred theme id from the settings store."""
    from xraysim.core.settings import settings

    value = str(settings().get(SETTING_PATH))
    return value if value in THEMES else DEFAULT_THEME


def save_theme(theme_id: str) -> None:
    """Persist the chosen theme for the next launch."""
    if theme_id not in THEMES:
        return
    from xraysim.core.settings import Layer, save_preferences, settings

    store = settings()
    store.set(SETTING_PATH, theme_id, layer=Layer.USER)
    save_preferences(store)


def apply_theme(theme_id: str | None = None, *, persist: bool = True) -> str:
    """Apply a theme to the running ``QApplication`` immediately.

    Returns
    -------
    str
        The theme id that was actually applied.
    """
    global _current_id
    chosen = theme_id or load_saved_theme()
    if chosen not in THEMES:
        chosen = DEFAULT_THEME
    _current_id = chosen
    sheet = stylesheet_for(THEMES[chosen].colors)
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:  # pragma: no cover
        return chosen
    app = QApplication.instance()
    if app is not None:
        app.setStyleSheet(sheet)
        # Force a polish so role-based QLabel colours refresh without a restart.
        for widget in app.allWidgets():
            style = widget.style()
            if style is not None:
                style.unpolish(widget)
                style.polish(widget)
            widget.update()
    if persist:
        save_theme(chosen)
    return chosen


def set_label_role(widget: object, role: str, *, mono: bool = False) -> None:
    """Tag a label so the active stylesheet colours it (and optionally mono font)."""
    from PySide6 import QtWidgets

    if not isinstance(widget, QtWidgets.QWidget):
        return
    widget.setProperty("role", role)
    widget.setProperty("mono", "true" if mono else "false")
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()
