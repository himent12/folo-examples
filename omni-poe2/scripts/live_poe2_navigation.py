"""Stable exploration and bounded obstacle recovery for the screen-only campaign controller."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from live_poe2_capture import estimate_camera_flow
from live_poe2_control import MAX_INPUT_AGE_S
from live_poe2_encounter import Encounter
from live_poe2_path import MapRoute, clearance_in, open_detour
from live_poe2_quest import QuestScan
from live_poe2_vision_ui import MinimapAnalysis, UiFrameScan
from PIL import Image

Vec = tuple[float, float]


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _unit(x: float, y: float) -> Vec:
    size = math.hypot(x, y)
    return (x / size, y / size) if size > 1e-6 else (0.0, 0.0)


_EMPTY_BUTTONS: dict[str, bool] = {
    "move_w": False,
    "move_a": False,
    "move_s": False,
    "move_d": False,
    "primary_attack": False,
    "secondary_skill": False,
    "skill_burst": False,
    "dodge_roll": False,
    "life_flask": False,
}


def _vec_to_wasd(dx: float, dy: float, deadzone: float = 0.25) -> dict[str, bool]:
    out = dict(_EMPTY_BUTTONS)
    if dy <= -deadzone:
        out["move_w"] = True
    elif dy >= deadzone:
        out["move_s"] = True
    if dx <= -deadzone:
        out["move_a"] = True
    elif dx >= deadzone:
        out["move_d"] = True
    return out


def make_nav_control(
    *,
    dx: float,
    dy: float,
    cursor_mode: str,
    aim_xy: tuple[float, float] | None = None,
    click_lmb: bool = False,
    dodge: bool = False,
    pause_inputs: bool = False,
    hero_xy: tuple[float, float] = (0.50, 0.46),
) -> dict[str, Any]:
    """Translate a world direction and an independent screen target into the controller schema."""
    hx, hy = hero_xy
    ndx, ndy = _unit(dx, dy)
    buttons = _vec_to_wasd(ndx, ndy)
    buttons["primary_attack"] = bool(click_lmb)
    buttons["dodge_roll"] = bool(dodge)
    if aim_xy is not None:
        ax, ay = max(0.06, min(0.94, aim_xy[0])), max(0.08, min(0.84, aim_xy[1]))
    else:
        ax = max(0.10, min(0.90, hx + ndx * 0.24))
        ay = max(0.12, min(0.78, hy + ndy * 0.22))
    ctrl: dict[str, Any] = {
        "aim_x": round(ax, 4),
        "aim_y": round(ay, 4),
        "hero_x": round(hx, 4),
        "hero_y": round(hy, 4),
        "move_dx": round(ndx, 4),
        "move_dy": round(ndy, 4),
        "cursor_mode": cursor_mode,
        "buttons": buttons,
    }
    if aim_xy is not None and cursor_mode == "nav_exit":
        ctrl["interact"] = True
    if pause_inputs:
        ctrl["pause_inputs"] = True
    return ctrl


@dataclass(frozen=True)
class PreparedScan:
    """Pixels and motion evidence committed together only if the scan is still current."""

    generation: int
    scan: UiFrameScan
    time: float
    gray: np.ndarray | None = None  # Absent for an immediate safety interrupt.
    shift: Vec | None = None
    route: MapRoute | None = None
    encounter: Encounter | None = None
    quest: QuestScan | None = None
    ocr_frame: Image.Image | np.ndarray | None = field(default=None, compare=False, repr=False)


@dataclass
class ScanTiming:
    """Keep capture times separate from the clock used to schedule scans and animation."""

    scan: float | None = None
    target: float | None = None
    cast: float | None = None

    def commit(self, pending: PreparedScan, stamp: float | None) -> None:
        """A camera-adjusted track still depends on the frame that last saw the enemy."""
        self.scan = stamp
        scene = pending.encounter
        if scene is None or scene.target is None:
            self.target = None
        elif scene.seen == scene.time:
            self.target = stamp

    def fresh_target(self, scene: Encounter | None, now: float) -> Encounter | None:
        """Discard an expired sighting before it can affect pursuit, dodging or healing."""
        if self.target is None or 0 <= now - self.target < MAX_INPUT_AGE_S:
            return scene
        self.target = None
        return replace(scene, target=None) if scene is not None else None

    def bind(self, ctrl: dict[str, Any]) -> None:
        """A faster HUD tick cannot grant a new deadline to a cached decision."""
        stamp = self.scan
        if stamp is None:
            return
        if ctrl.get("cursor_mode") in ("melee_target", "nav_unstuck") and self.target is not None:
            stamp = min(stamp, self.target)
        if ctrl.get("buttons", {}).get("secondary_skill"):
            if self.cast is None:
                self.cast = stamp
            stamp = min(stamp, self.cast)
        else:
            self.cast = None
        ctrl["observed_at"] = stamp


def measure_travel(
    frame: Image.Image | np.ndarray, previous: PreparedScan | None, now: float
) -> tuple[np.ndarray, Vec | None]:
    """Measure signed camera travel between map scans, including slow subpixel movement at high FPS."""
    rgb = np.asarray(frame)
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] < 90 or rgb.shape[1] < 160:
        return np.zeros((90, 160), dtype=np.uint8), None
    h, w = rgb.shape[:2]
    # Bound the work for 4K sources. Keep the same sampling grid on consecutive scans.
    small = rgb[:: max(1, h // 360), :: max(1, w // 640), :3]
    gray = np.asarray(Image.fromarray(small).convert("L").resize((160, 90), Image.Resampling.BILINEAR))
    if (
        previous is None
        or previous.gray is None
        or gray.shape != previous.gray.shape
        or not 0.08 <= now - previous.time <= 0.55
    ):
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
        self._candidate_votes = 0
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
        self._attempted: list[Vec] = []

    def avoid(self, now: float) -> Vec | None:
        """Keep the original obstacle on the minimap while moving around it."""
        return self._anchor if now < self._detour_end + 1.5 else None

    def explore(self, mm: MinimapAnalysis, stamp: float, now: float, route: MapRoute | None = None) -> Vec:
        """Count each independent map reading once, irrespective of how often the HUD reuses it."""
        if stamp == self._sample_time:
            return self.heading
        # Trust a calibrated route immediately on acquisition or before hitting a wall.
        if (
            route is not None
            and route.heading is not None
            and (not math.isfinite(self._sample_time) or clearance_in(route, self.heading) < 3)
        ):
            self.heading = route.heading
            self._sample_time = stamp
            self._candidate = None
            self._candidate_votes = 0
            return self.heading
        if now < self._change_after:
            return self.heading
        self._sample_time = stamp
        target = route.heading if route and route.heading else self.bias
        if route is None and mm.visible and mm.frontier_conf >= 0.12:
            frontier = _unit(mm.frontier_dx, mm.frontier_dy)
            if _dot(frontier, frontier) > 0.5:
                target = frontier
        if _dot(target, self.heading) > 0.94:
            self._candidate = None
            self._candidate_votes = 0
        else:
            if self._candidate is not None and _dot(target, self._candidate) > 0.90:
                self._candidate_votes += 1
            else:
                self._candidate = target
                self._candidate_votes = 1
            # Require an extra consistent scan before a sharp reversal when runway ahead is still clear.
            needed = (
                3
                if (
                    route is not None
                    and _dot(target, self.heading) < -0.2
                    and clearance_in(route, self.heading) >= 4
                )
                else 2
            )
            if self._candidate_votes >= needed:
                # Choose movement directly. Rotating WASD through intermediate keys walks a semicircle.
                self.heading = target
                self._candidate = None
                self._candidate_votes = 0
                self._change_after = now + (0.25 if route else 0.70)
        return self.heading

    def _check_motion(self, sample: PreparedScan | None, now: float, speed: float) -> tuple[bool, bool]:
        """Distinguish no motion, a closed loop, and real travel using a short displacement history."""
        if sample is not None and sample.time != self._last_motion:
            self._last_motion = sample.time
            # A short map blink can coincide with the turn of a pacing loop.
            # Keep both legs, but never join unrelated paths across a pause.
            if self._history and sample.time - self._history[-1][0] > 0.65:
                self._history.clear()
            if sample.shift is None:
                self._moving = None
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
        route = sample.route if sample else None
        if now < self._detour_end:
            if route is None or clearance_in(route, self._detour) >= 2:
                return Recovery(
                    self._detour,
                    self.stage,
                    route is None and self.stage == 1 and now < self._detour_end - 0.72,
                )
            self._detour_end = now

        moving, loop = self._check_motion(sample, now, speed)
        if moving:
            self._stall_start = None
            if self._progress_start is None:
                self._progress_start = now
            # Mere motion can be a repeated sidestep against the same wall.
            # With registered travel require net progress before trying that
            # wall again. Without a map, retain the optical-flow fallback.
            if self.stage and now - self._progress_start >= 1.0:
                steps = [v for t, v in self._history if t >= self._progress_start]
                if steps and math.hypot(sum(x for x, _ in steps), sum(y for _, y in steps)) < 10.0:
                    return None
                self.stage = 0
                self._anchor = None
                self._attempted.clear()
            return None
        self._progress_start = None
        if self._stall_start is None:
            self._stall_start = now
        # A registered pin plus several stationary map readings is stronger
        # evidence than a single weak optical-flow estimate on a rainy beach.
        stationary = (
            route is not None
            and len(self._history) >= 5
            and now - self._last_motion <= 0.35
            and all(math.hypot(*v) < 0.65 for _, v in list(self._history)[-5:])
        )
        if not loop and now - self._stall_start < (0.80 if stationary else 1.40):
            return None

        self._history.clear()
        self._stall_start = None
        self._candidate = None
        self._candidate_votes = 0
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
        if route is not None:
            detour = open_detour(route, self._anchor, self._attempted)
            if detour is None:
                self.blocked = True
                return Recovery((0.0, 0.0), self.stage, blocked=True)
            self._detour = detour
            self._attempted.append(detour)
            duration = min(0.65, 0.11 * clearance_in(route, detour))
        self.stage += 1
        self._detour_end = now + duration
        self.heading = self._detour if route else self._anchor
        self._change_after = self._detour_end + (0.0 if route else 0.65)
        return Recovery(self._detour, self.stage, dodge=route is None and self.stage == 1)
