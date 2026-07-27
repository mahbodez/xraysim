"""Progressive refinement for the interactive viewport (specification section 7.4).

* While navigating or dragging: quarter resolution (half per axis), no noise, no
  post-processing, nearest upsample. Target >= 30 fps.
* On idle for 150 ms: full resolution, full chain.
* Cancellable: a new interaction event aborts the in-flight full-resolution render.
* **Never block the Qt event loop.** The renderer runs on a worker thread, and Warp
  streams are per-thread.

This module contains no Qt. It exposes a plain-threading engine with callbacks, so the
GUI layer can adapt it to signals and the headless tests can drive it directly.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from xraysim.core.logging_config import get_logger
from xraysim.render.cache import RenderCache

if TYPE_CHECKING:  # pragma: no cover
    from xraysim.api.facade import RenderResult, RenderSettings
    from xraysim.core.scene import Scene

__all__ = ["ProgressiveRenderer", "RenderQuality", "RenderRequest"]

logger = get_logger(__name__)

IDLE_DELAY_SECONDS = 0.15
"""Section 7.4: idle time before the full-resolution refinement starts."""

INTERACTIVE_SCALE = 0.5
"""Half per axis = quarter the rays."""


class RenderQuality(Enum):
    """Which rung of the refinement ladder a render is on."""

    INTERACTIVE = "interactive"
    FULL = "full"


@dataclass
class RenderRequest:
    """One queued render."""

    quality: RenderQuality
    generation: int
    settings: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ProgressiveRenderer:
    """Background render driver with interactive/full refinement.

    Usage::

        pr = ProgressiveRenderer(scene, on_result=my_callback)
        pr.start()
        pr.request_interactive()   # while dragging
        pr.request_full()          # on mouse release / idle timer

    ``on_result(result, quality, generation)`` is invoked from the worker thread. GUI
    callers must marshal to the UI thread themselves (a queued Qt signal does this).
    """

    def __init__(
        self,
        scene: Scene,
        *,
        base_settings: RenderSettings | None = None,
        on_result: Callable[[RenderResult, RenderQuality, int], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
        idle_delay: float = IDLE_DELAY_SECONDS,
    ) -> None:
        from xraysim.api.facade import RenderSettings

        self.scene = scene
        self.base_settings = base_settings or RenderSettings()
        self.interactive_settings: RenderSettings | None = None
        """Verbatim settings for preview renders.

        Without this the preview is derived from ``base_settings``, so raising the full
        render to 1024 also raises the preview to 512 and the interactive frame rate
        collapses at exactly the moment the user starts dragging. Setting it pins the
        two ends of the ladder independently.
        """

        self.on_result = on_result
        self.on_error = on_error
        self.idle_delay = idle_delay

        self.cache = RenderCache()
        scene.changed.connect(self.cache.on_scene_changed)

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pending: RenderRequest | None = None
        self._generation = 0
        self._last_interaction = 0.0
        self.last_result: RenderResult | None = None
        self.stats: dict[str, Any] = {}

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Start the worker thread."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="xraysim-render", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the worker thread and wait for it."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def __enter__(self) -> ProgressiveRenderer:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ requests
    def request_interactive(self) -> int:
        """Queue a quarter-resolution preview and cancel any in-flight full render."""
        return self._queue(RenderQuality.INTERACTIVE)

    def request_full(self) -> int:
        """Queue a full-resolution render."""
        return self._queue(RenderQuality.FULL)

    def notify_interaction(self) -> None:
        """Tell the renderer the user is interacting.

        Bumps the generation counter, which is what makes the in-flight full-resolution
        render abandon its result rather than overwrite a newer preview.
        """
        with self._lock:
            self._generation += 1
            self._last_interaction = time.perf_counter()
        self.request_interactive()

    def _queue(self, quality: RenderQuality) -> int:
        with self._lock:
            self._generation += 1
            generation = self._generation
            self._pending = RenderRequest(quality=quality, generation=generation)
        self._wake.set()
        return generation

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        """Worker loop. Warp streams are per-thread, so all rendering happens here."""
        while not self._stop.is_set():
            self._wake.wait(timeout=0.25)
            self._wake.clear()
            if self._stop.is_set():
                break

            with self._lock:
                request = self._pending
                self._pending = None
            if request is None:
                # No explicit request: promote to full resolution once the user has been
                # idle for long enough (section 7.4).
                if (
                    self.last_result is not None
                    and self._last_interaction > 0.0
                    and time.perf_counter() - self._last_interaction > self.idle_delay
                    and self.stats.get("last_quality") == RenderQuality.INTERACTIVE.value
                ):
                    self._last_interaction = 0.0
                    self._queue(RenderQuality.FULL)
                continue

            try:
                self._render(request)
            except Exception as exc:  # pragma: no cover - surfaced to the GUI
                logger.exception("progressive render failed")
                if self.on_error is not None:
                    self.on_error(exc)

    def _render(self, request: RenderRequest) -> None:
        """Execute one request, abandoning the result if it has been superseded."""
        import copy

        from xraysim.api.facade import render

        if request.quality is RenderQuality.INTERACTIVE:
            if self.interactive_settings is not None:
                settings = copy.copy(self.interactive_settings)
            else:
                # Section 7.4: no noise, no post-processing, nearest upsample.
                settings = copy.copy(self.base_settings)
                settings.resolution_scale = (
                    self.base_settings.resolution_scale * INTERACTIVE_SCALE
                )
                settings.subsamples = 1
                settings.apply_noise = False
                settings.apply_postproc = False
                settings.apply_mtf = False
        else:
            settings = copy.copy(self.base_settings)

        t0 = time.perf_counter()
        result = render(self.scene, settings.aovs, settings=settings, cache=self.cache)
        elapsed = time.perf_counter() - t0

        with self._lock:
            superseded = request.generation < self._generation
        if superseded:
            logger.debug(
                "discarding %s render (generation %d < %d)",
                request.quality.value, request.generation, self._generation,
            )
            return

        self.last_result = result
        self.stats = {
            "last_seconds": elapsed,
            "last_fps": 1.0 / max(elapsed, 1e-9),
            "last_quality": request.quality.value,
        }
        if request.quality is RenderQuality.INTERACTIVE:
            self._last_interaction = time.perf_counter()

        if self.on_result is not None:
            self.on_result(result, request.quality, request.generation)


def upsample_nearest(image: Any, shape_hw: tuple[int, int]) -> Any:
    """Nearest-neighbour upsample of a preview to the display resolution.

    Nearest, not bilinear: a blurred preview reads as "the render is soft", while a
    blocky one reads as "this is a preview", which is the honest signal.
    """
    import numpy as np

    src = np.asarray(image)
    h, w = shape_hw
    yi = np.clip((np.arange(h) * src.shape[0] // max(h, 1)), 0, src.shape[0] - 1)
    xi = np.clip((np.arange(w) * src.shape[1] // max(w, 1)), 0, src.shape[1] - 1)
    return src[np.ix_(yi, xi)]
