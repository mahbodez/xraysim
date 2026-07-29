"""PyInstaller onedir recipe for the xraysim GUI (Windows).

Invoked by ``tools/build_gui_exe.py``. Paths are resolved relative to the
repository root (the parent of ``packaging/``).
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

SPECDIR = Path(SPECPATH).resolve()
ROOT = SPECDIR.parent
DATA_DIR = ROOT / "xraysim" / "data"
GUI_RESOURCE_DIR = ROOT / "xraysim" / "gui" / "resources"
ICON = SPECDIR / "xraysim.ico"

# Shipped physics tables — required at runtime; paths use ``Path(__file__)``.
datas = [
    (str(DATA_DIR / "nist_xcom.npz"), "xraysim/data"),
    (str(DATA_DIR / "spectra_w.npz"), "xraysim/data"),
    (str(DATA_DIR / "materials_icru.json"), "xraysim/data"),
]
datas += collect_data_files("xraysim", includes=["data/*"])

# Window/taskbar icon and splash artwork. Resolved at runtime relative to the
# resources package, so the freeze must reproduce that directory layout.
datas += [
    (str(GUI_RESOURCE_DIR / "logo.png"), "xraysim/gui/resources"),
    (str(GUI_RESOURCE_DIR / "splash.png"), "xraysim/gui/resources"),
]

hiddenimports: list[str] = [
    "xraysim.gui.app",
    "xraysim.gui.main_window",
    "xraysim.gui.glsetup",
    "xraysim.gui.theme",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "moderngl",
    "pyqtgraph",
    "warp",
    "scipy.special",
    "scipy.ndimage",
]

# Warp / moderngl ship native binaries and data that the default Analysis graph
# often misses. Do *not* collect_all("PySide6") — that pulls every Qt module
# (Qt3D, Bluetooth, …) and balloons the tree; the stock PySide6 hooks cover
# what the GUI actually imports.
binaries: list = []
for pkg in ("warp", "moderngl", "shiboken6"):
    try:
        pkg_datas, pkg_binaries, pkg_hidden = collect_all(pkg)
    except Exception:
        continue
    datas += pkg_datas
    binaries += pkg_binaries
    # collect_all(warp) enumerates tests/examples; keep them out of the freeze.
    hiddenimports += [
        h
        for h in pkg_hidden
        if not h.startswith(("warp.tests", "warp.examples", "warp.jax_experimental"))
    ]

# Conda puts libffi next to the env, which Analysis sometimes misses.
for _ffi_candidate in (
    Path(sys.prefix) / "Library" / "bin" / "ffi-8.dll",
    Path(sys.prefix) / "DLLs" / "ffi-8.dll",
    Path(sys.prefix) / "ffi-8.dll",
):
    if _ffi_candidate.is_file():
        binaries.append((str(_ffi_candidate), "."))
        break

block_cipher = None

a = Analysis(
    [str(ROOT / "xraysim" / "gui" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Optional extras and test/dev tooling — not part of the GUI freeze.
        "fastapi",
        "uvicorn",
        "pytest",
        "mypy",
        "ruff",
        "IPython",
        "jupyter",
        "matplotlib",
        "matplotlib.tests",
        "numpy.tests",
        "scipy.tests",
        "tkinter",
        "_tkinter",
        "warp.tests",
        "warp.examples",
        "warp.jax_experimental",
        # Unused Qt modules (kept out even if something soft-imports them).
        "PySide6.Qt3DAnimation",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DExtras",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DRender",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtPositioning",
        "PySide6.QtLocation",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Conda / wheels often pull ICU and UCRT stubs into _internal. Those shadow the
# Windows System32 copies that the official PySide6 Qt6Core.dll is built against,
# and the result is:
#   ImportError: DLL load failed while importing QtWidgets:
#   The specified procedure could not be found.
# Keep the system DLLs; do not ship replacements.
_EXCLUDE_DLL_NAMES = {
    "icuuc.dll",
    "icuin.dll",
    "icuio.dll",
    "icutu.dll",
    "icule.dll",
    "iculx.dll",
    "ucrtbase.dll",
}


def _exclude_shipped_system_dll(dest_name: str) -> bool:
    name = Path(str(dest_name)).name.lower()
    if name in _EXCLUDE_DLL_NAMES:
        return True
    if name.startswith("icudt") or name.startswith("api-ms-win-"):
        return True
    return False


a.binaries = [b for b in a.binaries if not _exclude_shipped_system_dll(b[0])]
a.datas = [d for d in a.datas if not _exclude_shipped_system_dll(d[0])]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="xraysim-gui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # research tool: keep stdout for --version / logs
    icon=str(ICON) if ICON.is_file() else None,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="xraysim-gui",
)
