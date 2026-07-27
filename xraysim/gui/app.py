"""GUI entry point.

The GUI imports the core; the core never imports the GUI (specification section 0.4,
enforced by validation test V14).
"""

from __future__ import annotations

import argparse
import sys

from xraysim.core.logging_config import configure_logging, get_logger

logger = get_logger(__name__)

USAGE_EPILOG = """
environment overrides
  QT_QPA_PLATFORM=xcb        force the X11 backend (chosen automatically on a Wayland
                             session, because moderngl detects contexts through GLX)
  QT_QPA_PLATFORM=wayland    force the Wayland backend
  LIBGL_ALWAYS_SOFTWARE=1    force software rendering (llvmpipe)

If the 3D viewport reports that it is unavailable, the X-ray renderer is unaffected:
it runs on CUDA or the CPU, never on OpenGL. Use the X-ray Render View dock (F9).
"""


def main(argv: list[str] | None = None) -> int:
    """Launch the xraysim GUI."""
    parser = argparse.ArgumentParser(
        prog="xraysim-gui",
        description="Scene authoring and interactive X-ray rendering.",
        epilog=USAGE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("scene", nargs="?", help="scene JSON to open on startup")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--platform",
        default=None,
        help="Qt platform plugin (xcb, wayland, offscreen); overrides auto-detection",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.version:
        import xraysim as xs

        print(f"xraysim {xs.__version__}")
        return 0

    configure_logging(args.log_level)

    from xraysim.gui import glsetup

    # Must run before QApplication: Qt reads QT_QPA_PLATFORM once, at construction, and
    # the dynamic loader's search path was frozen before this process started.
    gl_env = glsetup.prepare(force_platform=args.platform)

    from PySide6 import QtWidgets

    from xraysim.gui.main_window import MainWindow
    from xraysim.gui.theme import apply_theme

    app = QtWidgets.QApplication([sys.argv[0]])
    app.setApplicationName("xraysim")
    app.setOrganizationName("xraysim")
    apply_theme(persist=False)  # load saved preference; do not rewrite settings on launch

    scene = None
    if args.scene:
        from xraysim.core.serialize import load_scene

        try:
            scene = load_scene(args.scene)
        except Exception as exc:  # pragma: no cover - user input
            logger.error("could not load %s: %s", args.scene, exc)

    window = MainWindow(scene)
    window.gl_environment = gl_env
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
