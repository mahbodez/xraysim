#!/usr/bin/env python3
"""Freeze the xraysim GUI into a Windows onedir executable with PyInstaller.

Build-time only
---------------
This script is a packaging helper. Nothing under ``xraysim/`` imports PyInstaller.
PyInstaller is GPL-2.0-or-later with the Bootloader Exception; that exception exists
so the frozen application is *not* GPL-contaminated. See ``docs/DEPENDENCIES.md``.

Usage
-----
    conda activate xraysim
    conda install -c conda-forge pyinstaller   # once
    python tools/build_gui_exe.py

Output lands in ``dist/xraysim-gui/xraysim-gui.exe`` (onedir). Re-run cleans the
previous ``build/xraysim-gui`` and ``dist/xraysim-gui`` trees first.

CUDA
----
GPU renders still need a normal host NVIDIA/CUDA stack, the same as the editable
install. The freeze does not redistribute the CUDA toolkit.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "xraysim-gui.spec"
DIST_DIR = ROOT / "dist" / "xraysim-gui"
BUILD_DIR = ROOT / "build" / "xraysim-gui"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-only",
        action="store_true",
        help="remove previous build/dist trees and exit",
    )
    parser.add_argument(
        "--noconfirm",
        action="store_true",
        default=True,
        help="pass --noconfirm to PyInstaller (default: on)",
    )
    args = parser.parse_args(argv)

    for path in (BUILD_DIR, DIST_DIR):
        if path.exists():
            shutil.rmtree(path)
            print(f"removed {path}")

    if args.clean_only:
        return 0

    if not SPEC.is_file():
        print(f"missing spec: {SPEC}", file=sys.stderr)
        return 1

    try:
        import PyInstaller.__main__
    except ImportError:
        print(
            "PyInstaller is not installed. "
            "Install build-time only with: conda install -c conda-forge pyinstaller",
            file=sys.stderr,
        )
        return 1

    pyinstaller_args = [
        "--distpath",
        str(ROOT / "dist"),
        "--workpath",
        str(ROOT / "build"),
        str(SPEC),
    ]
    if args.noconfirm:
        pyinstaller_args.insert(0, "--noconfirm")

    print("running: pyinstaller", " ".join(pyinstaller_args))
    PyInstaller.__main__.run(pyinstaller_args)

    exe = DIST_DIR / "xraysim-gui.exe"
    if not exe.is_file():
        print(f"build finished but executable missing: {exe}", file=sys.stderr)
        return 1
    print(f"ok: {exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
