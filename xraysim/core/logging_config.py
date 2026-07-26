"""Project-wide logging setup.

Several messages in this project are *load-bearing for correctness*, not diagnostics --
specification section 5.1 in particular demands that the assumed image orientation
convention (LPS vs RAS) be logged loudly, because a silent orientation flip produces a
mirror-image radiograph that looks entirely plausible. Those use :func:`log_assumption`,
which is deliberately hard to filter out.
"""

from __future__ import annotations

import logging
import os
import sys

_CONFIGURED = False

DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)-28s %(message)s"
DEFAULT_DATEFMT = "%H:%M:%S"


def configure_logging(level: int | str | None = None, *, force: bool = False) -> None:
    """Install a stderr handler on the ``xraysim`` logger.

    Idempotent. The level can also be set via the ``XRAYSIM_LOG_LEVEL`` environment
    variable. Library consumers who configure logging themselves may simply never call
    this -- nothing in the core calls it implicitly.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return

    if level is None:
        level = os.environ.get("XRAYSIM_LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger("xraysim")
    root.setLevel(level)
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, DEFAULT_DATEFMT))
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``xraysim`` namespace."""
    if not name.startswith("xraysim"):
        name = f"xraysim.{name}"
    return logging.getLogger(name)


def log_assumption(logger: logging.Logger, message: str, *args: object) -> None:
    """Log an assumption the user must be able to audit later.

    Used for orientation conventions, HU mapping choices, silent unit conversions and
    similar decisions where being wrong yields plausible-looking output. Always emitted
    at WARNING so it survives a default log configuration.
    """
    logger.warning("ASSUMPTION: " + message, *args)
