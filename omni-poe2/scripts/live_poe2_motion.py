"""Time-based cursor motion shared by live navigation and the HUD preview."""

from __future__ import annotations

import math
from typing import Any

Point = tuple[int, int]
Rect = tuple[int, int, int, int]


def glide_mode(ctrl: dict[str, Any]) -> str | None:
    """Smooth free aiming only. Precision clicks must use their exact requested coordinates."""
    mode = ctrl.get("cursor_mode")
    if mode in ("nav_explore", "nav_unstuck") or (mode == "nav_exit" and not ctrl.get("interact")):
        return "travel"
    if mode == "nav_plate":
        buttons = ctrl.get("buttons")
        if isinstance(buttons, dict) and buttons.get("primary_attack") is True:
            return None
    if mode in ("melee_target", "nav_plate"):
        return "aim"
    if mode in ("evade_vector", "center_guard", "target_lock", "kite_target"):
        buttons = ctrl.get("buttons")
        if isinstance(buttons, dict) and not any(
            buttons.get(key) is True for key in ("primary_attack", "secondary_skill", "skill_burst")
        ):
            return "aim"
    return None


class CursorGlide:
    """Critically damped two-axis motion with a resolution-scaled speed limit and a quiet endpoint."""

    def __init__(self, start: Point, rect: Rect, now: float) -> None:
        self.rect = rect
        self.target = start
        self.position = (float(start[0]), float(start[1]))
        self.velocity = (0.0, 0.0)
        self.mode = "travel"
        self.last_step = now - 1.0 / 120.0
        self.updated = now

    def aim(self, target: Point, mode: str, now: float) -> None:
        """Retarget without losing velocity or restarting the motion on each model tick."""
        self.updated = now
        self.mode = mode
        threshold = max(2.0, self.rect[2] * (0.005 if mode == "travel" else 0.002))
        if math.dist(target, self.target) >= threshold:
            self.target = target

    def step(self, now: float) -> Point:
        """Advance once using elapsed seconds. Never catch up a long stall with a single jump."""
        dt = max(0.0, min(1.0 / 30.0, now - self.last_step))
        self.last_step = now
        x, y = self.position
        vx, vy = self.velocity
        tx, ty = self.target
        dx, dy = tx - x, ty - y
        travel = self.mode == "travel"
        omega = 23.0 if travel else 43.0
        # Exact critically damped response, with radial speed limiting for long traversals.
        decay = math.exp(-omega * dt)
        max_speed = self.rect[2] * (1.35 if travel else 2.6)
        radius = min(1.0, math.e * max_speed / (omega * max(1e-6, math.hypot(dx, dy))))
        dx, dy = dx * radius, dy * radius
        jx, jy = vx - omega * dx, vy - omega * dy
        mx, my = dx + (jx * dt - dx) * decay, dy + (jy * dt - dy) * decay
        vx, vy = (vx - omega * dt * jx) * decay, (vy - omega * dt * jy) * decay
        scale = min(1.0, max_speed / max(1e-6, math.hypot(vx, vy)))
        self.velocity = vx * scale, vy * scale
        stride = min(1.0, max_speed * dt / max(1e-6, math.hypot(mx, my)))
        mx, my = mx * stride, my * stride
        rx, ry, rw, rh = self.rect
        x = max(rx, min(rx + rw - 1, x + mx))
        y = max(ry, min(ry + rh - 1, y + my))
        if math.hypot(tx - x, ty - y) < 1.0 and math.hypot(vx, vy) < 45.0:
            x, y = tx, ty
            self.velocity = (0.0, 0.0)
        self.position = x, y
        return round(x), round(y)
