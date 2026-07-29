"""Application artwork: the window/taskbar icon and the startup splash screen.

The image files live beside this module so that a wheel, an editable checkout and the
PyInstaller freeze all resolve them the same way. Paths follow the convention already
used for the shipped physics tables (``xraysim/materials/xcom.py``): resolve relative
to ``__file__`` rather than the working directory.

Qt is imported inside the functions, not at module scope, so that merely importing this
package does not pull in PySide6 (``INV-02``).

``packaging/xraysim.ico``, the executable icon for the PyInstaller freeze, is derived
from ``logo.png``; see ``docs/DEPENDENCIES.md`` for how it was generated.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PySide6 import QtGui

RESOURCE_DIR = Path(__file__).resolve().parent

LOGO_FILENAME = "logo.png"
SPLASH_FILENAME = "splash.png"

SPLASH_WIDTH_PX = 800
"""Width the splash is drawn at, in device-independent pixels.

The stored artwork is 1536x1024, which covers most of a 1080p desktop at native size.
800 keeps the wordmark legible without dominating the screen; the full-resolution file
is kept so that a high-DPI screen still gets a sharp downscale.
"""

APP_USER_MODEL_ID = "xraysim"
"""Windows shell identity, matching ``QApplication.applicationName``.

Without it the taskbar groups the process under the host ``python.exe`` and shows the
interpreter's icon, whatever ``setWindowIcon`` says.
"""


def resource_path(name: str) -> Path:
    """Return the absolute path of a shipped resource file.

    Parameters
    ----------
    name
        File name relative to this package, e.g. ``"logo.png"``.

    Raises
    ------
    FileNotFoundError
        If the resource is missing, which means the package was built or frozen
        without its data files.
    """
    path = RESOURCE_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"missing GUI resource: {path}")
    return path


def app_icon() -> QtGui.QIcon:
    """The application icon, for ``QApplication.setWindowIcon``."""
    from PySide6 import QtGui

    return QtGui.QIcon(str(resource_path(LOGO_FILENAME)))


def splash_pixmap(device_pixel_ratio: float = 1.0) -> QtGui.QPixmap:
    """The splash artwork, scaled to :data:`SPLASH_WIDTH_PX` logical pixels.

    Parameters
    ----------
    device_pixel_ratio
        The target screen's ratio. The pixmap is rasterized at
        ``SPLASH_WIDTH_PX * device_pixel_ratio`` device pixels and tagged with the
        ratio, so Qt lays it out at the logical width on any display.
    """
    from PySide6 import QtCore, QtGui

    pixmap = QtGui.QPixmap(str(resource_path(SPLASH_FILENAME)))
    if pixmap.isNull():
        return pixmap
    scaled = pixmap.scaledToWidth(
        round(SPLASH_WIDTH_PX * device_pixel_ratio),
        QtCore.Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(device_pixel_ratio)
    return scaled


def apply_taskbar_identity() -> None:
    """Declare an explicit AppUserModelID so Windows uses our icon in the taskbar.

    A no-op on every other platform, and silently skipped if the shell call is
    unavailable — it is cosmetic, and must never keep the GUI from starting.
    """
    import sys

    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(  # type: ignore[attr-defined]
            APP_USER_MODEL_ID
        )
    except Exception:  # pragma: no cover - shell integration is best-effort
        pass
