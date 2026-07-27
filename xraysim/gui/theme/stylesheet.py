"""Shared Qt stylesheet template driven by a colour palette."""

from __future__ import annotations

from collections.abc import Mapping


def build_stylesheet(colors: Mapping[str, str]) -> str:
    """Expand the DCC chrome stylesheet from a flat colour map."""
    c = colors
    return f"""
QWidget {{
    background-color: {c["bg"]};
    color: {c["text"]};
    font-size: 12px;
}}
QMainWindow::separator {{
    background: {c["border"]};
    width: 3px;
    height: 3px;
}}
QDockWidget {{
    titlebar-close-icon: none;
    font-weight: bold;
}}
QDockWidget::title {{
    background: {c["panel_dark"]};
    padding: 5px 8px;
    border-bottom: 1px solid {c["border"]};
}}
QGroupBox {{
    border: 1px solid {c["border"]};
    border-radius: 3px;
    margin-top: 14px;
    padding-top: 6px;
    background: {c["panel"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: {c["text_dim"]};
}}
QPushButton {{
    background: {c["panel"]};
    border: 1px solid {c["border"]};
    border-radius: 3px;
    padding: 4px 10px;
}}
QPushButton:hover {{ background: {c["hover"]}; }}
QPushButton:pressed, QPushButton:checked {{
    background: {c["accent_dim"]};
    border-color: {c["accent"]};
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 3px;
}}
QToolButton:hover {{ background: {c["hover"]}; border-color: {c["border"]}; }}
QToolButton:checked {{
    background: {c["accent_dim"]};
    border-color: {c["accent"]};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {c["panel_dark"]};
    border: 1px solid {c["border"]};
    border-radius: 2px;
    padding: 2px 4px;
    selection-background-color: {c["accent"]};
    color: {c["text"]};
}}
QComboBox::drop-down {{ border: none; width: 16px; }}
/* The spin-box steppers are deliberately left to the platform style: Qt's stylesheet
   engine has no way to draw an arrow glyph without an image asset, and a half-styled
   spin box loses its arrows altogether. */
QHeaderView::section {{
    background: {c["panel_dark"]};
    border: none;
    border-right: 1px solid {c["border"]};
    border-bottom: 1px solid {c["border"]};
    padding: 3px 6px;
}}
QTreeWidget, QTreeView, QTableWidget, QTableView, QListWidget {{
    background: {c["panel_dark"]};
    border: 1px solid {c["border"]};
    alternate-background-color: {c["bg_alt"]};
    color: {c["text"]};
}}
QTreeView::item:selected, QTableView::item:selected, QListWidget::item:selected {{
    background: {c["accent_dim"]};
}}
QTabBar::tab {{
    background: {c["panel_dark"]};
    padding: 5px 12px;
    border: 1px solid {c["border"]};
    border-bottom: none;
}}
QTabBar::tab:selected {{ background: {c["panel"]}; }}
QStatusBar {{
    background: {c["panel_dark"]};
    border-top: 1px solid {c["border"]};
}}
QStatusBar QLabel {{ padding: 0 8px; }}
QSlider::groove:horizontal {{
    height: 4px; background: {c["panel_dark"]}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {c["accent"]}; width: 12px; margin: -5px 0; border-radius: 6px;
}}
QScrollBar:vertical {{ background: {c["bg"]}; width: 12px; }}
QScrollBar::handle:vertical {{
    background: {c["scroll"]}; border-radius: 5px; min-height: 24px; margin: 2px;
}}
QScrollBar:horizontal {{ background: {c["bg"]}; height: 12px; }}
QScrollBar::handle:horizontal {{
    background: {c["scroll"]}; border-radius: 5px; min-width: 24px; margin: 2px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QMenuBar {{ background: {c["panel_dark"]}; }}
QMenuBar::item:selected {{ background: {c["accent_dim"]}; }}
QMenu {{ background: {c["panel"]}; border: 1px solid {c["border"]}; }}
QMenu::item:selected {{ background: {c["accent_dim"]}; }}
QToolBar {{
    background: {c["panel_dark"]};
    border-bottom: 1px solid {c["border"]};
    spacing: 2px;
}}
QCheckBox {{ spacing: 6px; }}
QLabel[role="muted"] {{
    color: {c["text_dim"]}; background: transparent; font-size: 11px;
}}
QLabel[role="warning"] {{
    color: {c["warning"]}; background: transparent; font-size: 11px;
}}
QLabel[role="ok"] {{
    color: {c["ok"]}; background: transparent; font-size: 11px;
}}
QLabel[role="error"] {{
    color: {c["error"]}; background: transparent; font-size: 11px;
}}
QLabel[mono="true"] {{ font-family: monospace; font-size: 11px; background: transparent; }}
QLabel[pad="hint"] {{ padding: 0 4px 4px 4px; }}
QLabel#xrayImage {{ background: {c["image_well"]}; }}
"""
