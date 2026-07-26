"""GUI entry point.

The GUI imports the core; the core never imports the GUI (specification section 0.4,
enforced by validation test V14).
"""

from __future__ import annotations

import sys

from xraysim.core.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Launch the xraysim GUI."""
    from PySide6 import QtWidgets

    from xraysim.gui.main_window import MainWindow
    from xraysim.gui.theme.dark import STYLESHEET

    configure_logging()

    args = sys.argv if argv is None else [sys.argv[0], *argv]
    app = QtWidgets.QApplication(args)
    app.setApplicationName("xraysim")
    app.setOrganizationName("xraysim")
    app.setStyleSheet(STYLESHEET)

    scene = None
    scene_args = [a for a in args[1:] if not a.startswith("-")]
    if scene_args:
        from xraysim.core.serialize import load_scene

        try:
            scene = load_scene(scene_args[0])
        except Exception as exc:  # pragma: no cover - user input
            logger.error("could not load %s: %s", scene_args[0], exc)

    window = MainWindow(scene)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
