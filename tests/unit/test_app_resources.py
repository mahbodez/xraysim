"""The application icon and the start-up splash (`xraysim/gui/resources`).

What can be tested here is that the artwork ships, resolves, and decodes -- that a wheel
or a freeze missing the PNGs fails loudly rather than launching with a blank splash. What
the splash *looks like* is not something a unit test can answer, so it is left to the
manual check.

The path-resolution half needs no Qt on purpose: it is what proves the resources package
can be imported without pulling in PySide6 (V14 / INV-02).
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from xraysim.gui import resources


class TestResourcePaths:
    def test_the_shipped_artwork_resolves(self) -> None:
        for name in (resources.LOGO_FILENAME, resources.SPLASH_FILENAME):
            path = resources.resource_path(name)
            assert path.is_file()
            assert path.stat().st_size > 0

    def test_a_missing_resource_is_an_error_not_a_blank_image(self) -> None:
        with pytest.raises(FileNotFoundError, match="missing GUI resource"):
            resources.resource_path("no-such-file.png")

    def test_importing_the_resources_package_does_not_import_qt(self) -> None:
        # Qt is imported inside the accessors; module import must stay clean so that
        # `import xraysim` cannot drag PySide6 in through this package.
        code = "import xraysim.gui.resources, sys; assert 'PySide6' not in sys.modules"
        assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0

    def test_the_taskbar_identity_call_never_raises(self) -> None:
        # Cosmetic shell integration: it must not be able to stop the GUI starting.
        resources.apply_taskbar_identity()


@pytest.mark.gui
class TestArtworkLoads:
    @pytest.fixture(scope="class")
    def qapp(self):  # type: ignore[no-untyped-def]
        from PySide6 import QtWidgets

        return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_the_icon_decodes_and_carries_sizes(self, qapp) -> None:  # type: ignore[no-untyped-def]
        icon = resources.app_icon()
        assert not icon.isNull()
        assert icon.availableSizes()

    def test_the_splash_is_scaled_to_the_declared_logical_width(self, qapp) -> None:  # type: ignore[no-untyped-def]
        pixmap = resources.splash_pixmap(1.0)
        assert not pixmap.isNull()
        assert pixmap.width() == resources.SPLASH_WIDTH_PX

    def test_a_high_dpi_splash_keeps_its_logical_width(self, qapp) -> None:  # type: ignore[no-untyped-def]
        pixmap = resources.splash_pixmap(2.0)
        assert pixmap.width() == resources.SPLASH_WIDTH_PX * 2
        assert pixmap.devicePixelRatio() == 2.0
        # Qt lays the pixmap out at device pixels / ratio, i.e. the declared width.
        assert pixmap.width() / pixmap.devicePixelRatio() == resources.SPLASH_WIDTH_PX

    def test_the_splash_screen_constructs_and_closes(self, qapp) -> None:  # type: ignore[no-untyped-def]
        from PySide6 import QtWidgets

        splash = QtWidgets.QSplashScreen(resources.splash_pixmap(1.0))
        splash.show()
        qapp.processEvents()
        window = QtWidgets.QWidget()
        window.show()
        splash.finish(window)
        qapp.processEvents()
        assert not splash.isVisible()
        window.close()
