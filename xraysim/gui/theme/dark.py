"""Dark DCC-style theme (specification section 10).

Kept for import compatibility; the live catalogue lives in :mod:`xraysim.gui.theme`.
"""

from __future__ import annotations

from xraysim.gui.theme import THEMES, stylesheet_for

COLORS = dict(THEMES["graphite"].colors)
STYLESHEET = stylesheet_for(COLORS)
