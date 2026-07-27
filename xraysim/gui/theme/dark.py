"""Dark DCC-style theme (specification section 10)."""

from __future__ import annotations

COLORS = {
    "bg": "#2b2b2b",
    "bg_alt": "#333333",
    "panel": "#3c3c3c",
    "panel_dark": "#2a2a2a",
    "border": "#1e1e1e",
    "text": "#d8d8d8",
    "text_dim": "#9a9a9a",
    "accent": "#4a90d9",
    "accent_dim": "#35618f",
    "warning": "#d9a441",
    "error": "#d95c4a",
    "ok": "#63b56a",
    "axis_x": "#d95c5c",
    "axis_y": "#7bd95c",
    "axis_z": "#5c8cd9",
}

STYLESHEET = f"""
QWidget {{
    background-color: {COLORS["bg"]};
    color: {COLORS["text"]};
    font-size: 12px;
}}
QMainWindow::separator {{
    background: {COLORS["border"]};
    width: 3px;
    height: 3px;
}}
QDockWidget {{
    titlebar-close-icon: none;
    font-weight: bold;
}}
QDockWidget::title {{
    background: {COLORS["panel_dark"]};
    padding: 5px 8px;
    border-bottom: 1px solid {COLORS["border"]};
}}
QGroupBox {{
    border: 1px solid {COLORS["border"]};
    border-radius: 3px;
    margin-top: 14px;
    padding-top: 6px;
    background: {COLORS["panel"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
    color: {COLORS["text_dim"]};
}}
QPushButton {{
    background: {COLORS["panel"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 3px;
    padding: 4px 10px;
}}
QPushButton:hover {{ background: #464646; }}
QPushButton:pressed, QPushButton:checked {{
    background: {COLORS["accent_dim"]};
    border-color: {COLORS["accent"]};
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 3px;
}}
QToolButton:hover {{ background: #464646; border-color: {COLORS["border"]}; }}
QToolButton:checked {{
    background: {COLORS["accent_dim"]};
    border-color: {COLORS["accent"]};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {COLORS["panel_dark"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 2px;
    padding: 2px 4px;
    selection-background-color: {COLORS["accent"]};
}}
QComboBox::drop-down {{ border: none; width: 16px; }}
/* The spin-box steppers are deliberately left to the platform style: Qt's stylesheet
   engine has no way to draw an arrow glyph without an image asset, and a half-styled
   spin box loses its arrows altogether. */
QHeaderView::section {{
    background: {COLORS["panel_dark"]};
    border: none;
    border-right: 1px solid {COLORS["border"]};
    border-bottom: 1px solid {COLORS["border"]};
    padding: 3px 6px;
}}
QTreeWidget, QTreeView, QTableWidget, QTableView, QListWidget {{
    background: {COLORS["panel_dark"]};
    border: 1px solid {COLORS["border"]};
    alternate-background-color: #303030;
}}
QTreeView::item:selected, QTableView::item:selected, QListWidget::item:selected {{
    background: {COLORS["accent_dim"]};
}}
QTabBar::tab {{
    background: {COLORS["panel_dark"]};
    padding: 5px 12px;
    border: 1px solid {COLORS["border"]};
    border-bottom: none;
}}
QTabBar::tab:selected {{ background: {COLORS["panel"]}; }}
QStatusBar {{
    background: {COLORS["panel_dark"]};
    border-top: 1px solid {COLORS["border"]};
}}
QStatusBar QLabel {{ padding: 0 8px; }}
QSlider::groove:horizontal {{
    height: 4px; background: {COLORS["panel_dark"]}; border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {COLORS["accent"]}; width: 12px; margin: -5px 0; border-radius: 6px;
}}
QScrollBar:vertical {{ background: {COLORS["bg"]}; width: 12px; }}
QScrollBar::handle:vertical {{
    background: #555; border-radius: 5px; min-height: 24px; margin: 2px;
}}
QScrollBar:horizontal {{ background: {COLORS["bg"]}; height: 12px; }}
QScrollBar::handle:horizontal {{
    background: #555; border-radius: 5px; min-width: 24px; margin: 2px;
}}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QMenuBar {{ background: {COLORS["panel_dark"]}; }}
QMenuBar::item:selected {{ background: {COLORS["accent_dim"]}; }}
QMenu {{ background: {COLORS["panel"]}; border: 1px solid {COLORS["border"]}; }}
QMenu::item:selected {{ background: {COLORS["accent_dim"]}; }}
QToolBar {{
    background: {COLORS["panel_dark"]};
    border-bottom: 1px solid {COLORS["border"]};
    spacing: 2px;
}}
"""
