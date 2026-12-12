"""Stable exploration and bounded obstacle recovery for the screen-only campaign controller."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image

from live_poe2_capture import estimate_camera_flow
from live_poe2_vision_ui import MinimapAnalysis, UiFrameScan

Vec = tuple[float, float]


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _unit(x: float, y: float) -> Vec:
    size = math.hypot(x, y)
    return (x / size, y / size) if size > 1e-6 else (0.0, 0.0)


@dataclass(frozen=True)
class PreparedScan:
    """Pixels and motion evidence committed together only if the scan is still current."""

    generation: int
    scan: UiFrameScan
    time: float
    gray: np.ndarray | None = None  # Absent for an immediate safety interrupt.
    shift: Vec | None = None


def measure_travel(frame: Image.Image | np.ndarray, previous: PreparedScan | None, now: float) -> tuple[np.ndarray, Vec | None]:
    """Measure signed camera travel between map scans, including slow subpixel movement at high FPS."""
    rgb = np.asarray(frame)
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] < 90 or rgb.shape[1] < 160:
        return np.zeros((90, 160), dtype=np.uint8), None
    h, w = rgb.shape[:2]
    # Bound the work for 4K sources. Keep the same sampling grid on consecutive scans.
    small = rgb[::max(1, h // 360), ::max(1, w // 640), :3]
    gray = np.asarray(Image.fromarray(small).convert("L").resize((160, 90), Image.Resampling.BILINEAR))
    if previous is None or previous.gray is None or not 0.08 <= now - previous.time <= 0.55:
        return gray, None
    dx, dy, confidence = estimate_camera_flow(previous.gray, gray)
    return gray, (dx, dy) if confidence >= 0.16 else None


@dataclass(frozen=True)
class Recovery:
    """One escape command or a latched stop after all detours failed."""

    direction: Vec
    stage: int
    dodge: bool = False
    blocked: bool = False


class RouteNavigator:
    """Commit to a consistent path and measure progress independently of the control tick rate."""

    def __init__(self, bias: Vec, riverbank: bool) -> None:
        self.bias = bias
        self.riverbank = riverbank
        self.heading = bias
        self._sample_time = -math.inf
        self._candidate: Vec | None = None
        self._change_after = -math.inf
        self._history: deque[tuple[float, Vec]] = deque(maxlen=48)
        self._last_motion = -math.inf
        self._moving: bool | None = None
        self._stall_start: float | None = None
        self._progress_start: float | None = None
        self.stage = 0
        self._anchor: Vec | None = None
        self._detour: Vec = bias
        self._detour_end = -math.inf
        self.blocked = False
        self._loop_attempts = 0

    def avoid(self, now: float) -> Vec | None:
        """Keep the original obstacle on the minimap while moving around it."""
        return self._anchor if now < self._detour_end + 1.5 else None

    def explore(self, mm: MinimapAnalysis, stamp: float, now: float) -> Vec:
        """Count each independent map reading once, irrespective of how often the HUD reuses it."""
        if stamp == self._sample_time or now < self._change_after:
            return self.heading
        self._sample_time = stamp
        target = self.bias
        if mm.visible and mm.frontier_conf >= 0.12:
            frontier = _unit(mm.frontier_dx, mm.frontier_dy)
            # On the linear beach, darkness behind the player is often water or already cleared ground.
            if _dot(frontier, frontier) > 0.5 and (not self.riverbank or _dot(frontier, self.bias) > 0.35):
                target = frontier
        if _dot(target, self.heading) > 0.94:
            self._candidate = None
        elif self._candidate is not None and _dot(target, self._candidate) > 0.90:
            # Choose movement directly. Rotating WASD through intermediate keys walks a semicircle.
            self.heading = target
            self._candidate = None
            self._change_after = now + 0.70
        else:
            self._candidate = target
        return self.heading

    def _check_motion(self, sample: PreparedScan | None, now: float, speed: float) -> tuple[bool, bool]:
        """Distinguish no motion, a closed loop, and real travel using a short displacement history."""
        if sample is not None and sample.time != self._last_motion:
            self._last_motion = sample.time
            if sample.shift is None:
                self._moving = None
                self._history.clear()
            else:
                self._moving = math.hypot(*sample.shift) >= 0.65
                self._history.append((sample.time, sample.shift))
                while self._history and sample.time - self._history[0][0] > 4.0:
                    self._history.popleft()
                if self._history and sample.time - self._history[0][0] >= 2.5:
                    path = sum(math.hypot(*v) for _, v in self._history)
                    net = math.hypot(sum(v[0] for _, v in self._history), sum(v[1] for _, v in self._history))
                    if path >= 12.0 and net < 0.22 * path:
                        return False, True
                    if net >= 18.0 and net > 0.75 * path:
                        self._loop_attempts = 0
        if self._moving is not None and now - self._last_motion <= 0.55:
            return self._moving, False
        return speed >= 0.035, False

    def recovery(self, now: float, speed: float, sample: PreparedScan | None) -> Recovery | None:
        """Try two sides of the same obstruction, then briefly back out. Never rotate indefinitely."""
        if self.blocked:
            return Recovery((0.0, 0.0), self.stage, blocked=True)
        if now < self._detour_end:
            return Recovery(self._detour, self.stage, self.stage == 1 and now < self._detour_end - 0.72)

        moving, loop = self._check_motion(sample, now, speed)
        if moving:
            self._stall_start = None
            if self._progress_start is None:
                self._progress_start = now
            if now - self._progress_start >= 1.0:
                self.stage = 0
                self._anchor = None
            return None
        self._progress_start = None
        if self._stall_start is None:
            self._stall_start = now
        if not loop and now - self._stall_start < 1.40:
            return None

        self._history.clear()
        self._stall_start = None
        self._candidate = None
        if loop:
            self.stage = max(self.stage, self._loop_attempts)
            self._loop_attempts += 1
        if self.stage >= 3:
            self.blocked = True
            return Recovery((0.0, 0.0), self.stage, blocked=True)
        if self._anchor is None:
            self._anchor = self.heading
        x, y = self._anchor
        # The first two attempts retain forward travel. The third is a short straight backstep.
        if self.stage < 2:
            side = 1 if self.stage == 0 else -1
            self._detour = _unit(x - side * y, y + side * x)
            duration = 0.85
        else:
            self._detour = (-x, -y)
            duration = 0.38
        self.stage += 1
        self._detour_end = now + duration
        self.heading = self.bias if self.riverbank else self._anchor
        self._change_after = self._detour_end + 0.65
        return Recovery(self._detour, self.stage, dodge=self.stage == 1)
