"""Optional Windows Graphics Capture stream for a single borderless game window."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from live_poe2_capture import (
    HUD_H,
    HUD_W,
    enable_dpi_awareness,
    find_window_client_rect_with_hwnd,
)
from PIL import Image


class WindowFrameStream:
    """Keep one fresh frame from exactly one HWND. Never substitute the desktop."""

    def __init__(self, window: str, *, compact: bool) -> None:
        try:
            import cv2
            from windows_capture import WindowsCapture
        except ImportError as exc:
            raise RuntimeError("--native-window requires windows-capture 2.0.1 and opencv-python") from exc

        enable_dpi_awareness()
        self.window = window
        self._cv = cv2
        self._factory = WindowsCapture
        self._compact = compact
        self._control = None
        self._hwnd: int | None = None
        self._lock = threading.Condition()
        self._latest: tuple[float, int, int, np.ndarray] | None = None
        self.last_rgb: np.ndarray | None = None
        self._closed = False
        self.target_hwnd: int | None = None
        self.last_captured_at: float | None = None
        self.status_note = ""

    def _start(self, hwnd: int) -> None:
        stream = self._factory(window_hwnd=hwnd, cursor_capture=False)
        self._hwnd = hwnd

        @stream.event
        def on_frame_arrived(frame: Any, control: Any) -> None:
            # Windows supplies SystemRelativeTime in 100 ns units on the QPC
            # timebase used by perf_counter. Preserve it through the entire pipeline.
            stamp = frame.timespan / 10_000_000
            if not 0 <= time.perf_counter() - stamp <= 0.15:
                return
            w, h = frame.width, frame.height
            factor = min(w // HUD_W, h // HUD_H) if self._compact else 1
            pixels = frame.frame_buffer
            cv = self._cv
            if factor >= 2:
                pixels = cv.resize(pixels, (w // factor, h // factor), interpolation=cv.INTER_AREA)
            # The mapped BGRA buffer is only borrowed for the duration of this callback.
            rgb = cv.cvtColor(pixels, cv.COLOR_BGRA2RGB)
            rgb.setflags(write=False)
            with self._lock:
                if not self._closed:
                    self._latest = stamp, w, h, rgb
                    self._lock.notify()

        @stream.event
        def on_closed() -> None:
            self._invalidate()

        self._control = stream.start_free_threaded()

    def _invalidate(self) -> None:
        with self._lock:
            self._closed = True
            self._latest = None
            self._lock.notify_all()

    def read_frame(self) -> Image.Image | None:
        """Consume a frame once. Missing, decorated, changed or frozen windows release inputs."""
        self.target_hwnd = self.last_captured_at = self.last_rgb = None
        found = find_window_client_rect_with_hwnd(self.window)
        if found is None:
            self.status_note = "Waiting for game window"
            return None
        hwnd, (x0, y0, x1, y1) = found
        if self._hwnd is None:
            self._start(hwnd)
        if self._hwnd != hwnd or self._closed:
            raise RuntimeError("Game window changed or closed. Restart the HUD to reconnect.")
        with self._lock:
            self._lock.wait_for(lambda: self._latest is not None or self._closed, timeout=0.075)
            item, self._latest = self._latest, None
        if item is None or not 0 <= time.perf_counter() - item[0] <= 0.15:
            self.status_note = "Waiting for a fresh window frame · try a 60 FPS foreground cap"
            return None
        stamp, w, h, rgb = item
        if (w, h) != (x1 - x0, y1 - y0):
            self.status_note = "Native capture needs borderless windowed mode"
            return None
        self.target_hwnd = hwnd
        self.last_captured_at = stamp
        self.status_note = f"Window capture · {w}x{h}"
        # The control loop and model worker share this owned, immutable RGB buffer.
        self.last_rgb = rgb
        return Image.fromarray(rgb)

    def close(self) -> None:
        """Stop capture without holding a lock required by the frame callback."""
        self._invalidate()
        if self._control is not None:
            control, self._control = self._control, None
            control.stop()
