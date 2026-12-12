"""Keep the Monk moving across a Miller windup until the delayed strike passes."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from live_poe2_path import MapRoute, clearance_in
from live_poe2_volley import sidestep

if TYPE_CHECKING:
    from live_poe2_encounter import Encounter

Vec = tuple[float, float]


def locate_miller(
    boxes: list[dict[str, Any]] | None, previous: Vec | None, *, exclude: Callable[[Vec], bool] | None = None
) -> Vec | None:
    """Estimate the bearing from large enemy proposals during a confirmed boss bar."""

    def number(x: Any) -> float:
        return float(x) if type(x) in (float, int) and math.isfinite(x) else 0.0

    candidates = []
    for b in boxes or ():
        if not isinstance(b, dict) or type(b.get("class_id")) is not int or b["class_id"] != 1:
            continue
        x, y, w, h, score = (number(b.get(key)) for key in ("cx", "cy", "w", "h", "score"))
        if not (0.08 < x < 0.92 and 0.09 < y < 0.82 and 0.045 < w < 0.29 and 0.14 <= h <= 0.45):
            continue
        if score < 0.27 or (h < 0.185 and w < 0.12):
            continue
        if exclude and exclude((x, y)):
            continue
        near = previous and math.hypot((previous[0] - x) * 16 / 9, previous[1] - y) < 0.15
        candidates.append((score + min(0.32, h) + (0.22 if near else 0.0), (x, y)))
    return max(candidates)[1] if candidates else None


def flank(
    body: Vec | None,
    origin: Vec,
    previous: Vec,
    route: MapRoute,
    heading: Vec,
    aspect: float = 16 / 9,
) -> Vec | None:
    """Steer tangentially as the boss turns. Avoid returning toward a delayed fissure."""
    if body is None:
        body = origin
    dx, dy = (body[0] - 0.50) * aspect, body[1] - 0.46
    distance = math.hypot(dx, dy)
    if distance < 0.055:
        return sidestep((origin[0], origin[1] - 0.055), route.clearance, heading, boss=True)
    dx, dy = dx / distance, dy / distance
    choices = []
    for i, free in enumerate(route.clearance):
        if free < 3:
            continue
        a = math.pi * i / 4
        x, y = math.cos(a), math.sin(a)
        toward = x * dx + y * dy
        continuity = x * previous[0] + y * previous[1]
        if toward > 0.48 or abs(toward) > 0.88 or continuity < -0.4:
            continue
        # At long range favor wrapping around the boss, keeping it on
        # screen. At short range leave enough space for the roll.
        ideal = 0.25 if distance > 0.32 else -0.16
        score = -1.6 * abs(toward - ideal) + 0.60 * continuity + 0.07 * min(10, free)
        choices.append((score, (x, y)))
    return max(choices)[1] if choices else None


def circle(body: Vec, hero: Vec, aspect: float, route: MapRoute) -> Vec:
    """Keep the Monk alongside the Miller and bias movement back toward his body."""
    dx, dy = (body[0] - hero[0]) * aspect, body[1] - hero[1] + 0.026
    if math.hypot(dx, dy) < 0.025:
        return 0.0, 0.0
    for sign in (1, -1):
        # Send the same discrete WASD lane that the map checked.
        angle = math.atan2(0.63 * dy + sign * dx, 0.63 * dx - sign * dy)
        lane = round(angle * 4 / math.pi) % 8
        if route.clearance[lane] >= 3:
            return math.cos(lane * math.pi / 4), math.sin(lane * math.pi / 4)
    return 0.0, 0.0


class MillerDodge:
    """Track a single warning across scans, independently of the current health or target."""

    def __init__(self) -> None:
        self.flash_at = self.turned = self.contact = self.last_close = -math.inf
        self.warning: Vec | None = None
        self.side: Vec | None = None
        self.delay = 0.0
        self.light: Vec | None = None
        self.requested = -math.inf

    def _cross(
        self, now: float, body: Vec | None, route: MapRoute, heading: Vec, last_roll: float, aspect: float
    ) -> tuple[Vec, bool] | None:
        warning = self.warning
        if warning is None:
            return None
        origin = warning[0], warning[1] + 0.055
        if self.side is not None and clearance_in(route, self.side) < 3:
            # A lane that closes during the windup can leave a narrow
            # adjacent exit. Use the same minimum as the ongoing turn.
            self.side = flank(body, origin, self.side, route, heading, aspect)
            self.turned = now
        if self.side is None:
            self.side = sidestep(warning, route.clearance, heading, boss=True)
            if self.side is None and body:
                self.side = sidestep((body[0], body[1] - 0.055), route.clearance, heading, boss=True)
            self.turned = now
        if self.side is None:
            return None
        age = now - self.flash_at
        # Follow the turn in the windup. A last-moment reversal sends the
        # Monk back into the impact, so keep the final direction if open.
        if age < self.delay - 0.08 and now - self.turned >= 0.25 and last_roll < self.flash_at:
            self.side = flank(body, origin, self.side, route, heading, aspect) or self.side
            self.turned = now
        if clearance_in(route, self.side) < 3:
            return None
        due = self.delay <= age <= self.delay + 0.24 and now - last_roll > 0.61
        return self.side, due and last_roll < self.flash_at + self.delay

    def update(
        self,
        scene: Encounter,
        now: float,
        hp: float,
        route: MapRoute,
        heading: Vec,
        last_roll: float,
        hurt: float,
    ) -> tuple[Vec, bool] | None:
        """Return a clear movement lane and whether to request Space on the current tick."""
        if not 0 <= now - scene.time < 0.15:
            return None
        body = scene.miller_xy
        if scene.boss_flash and scene.time - self.flash_at > 1.85:
            self.flash_at = self.turned = scene.time
            self.warning = scene.boss_flash
            self.side = None
            self.light = None
            x, y = body or (self.warning[0], self.warning[1] + 0.055)
            # A charge from a distance arrives sooner than a close slam.
            self.delay = 1.225 if math.hypot((x - 0.50) * scene.aspect, y - 0.46) < 0.39 else 0.80
        elif scene.boss_flash and self.side is None:
            # An initial warning directly over the player has no bearing.
            # Keep the original deadline while acquiring a usable direction.
            self.warning = scene.boss_flash
        age = now - self.flash_at
        distance = math.hypot((body[0] - 0.50) * scene.aspect, body[1] - 0.46) if body else math.inf
        if age < (1.65 if self.delay > 1.0 else 1.36):
            # Plan the exit as soon as the warning appears, even when a
            # close strike can finish before the Monk needs to start moving.
            crossing = self._cross(now, body, route, heading, last_roll, scene.aspect)
            if age < 0.46 and distance < 0.205 and hp >= 0.40 and self.delay > 1.0:
                return None
            return crossing

        # A repeat basic swing is plausible only during uninterrupted
        # close contact. A minion or a distant boss cannot start this clock.
        if (
            not body
            or distance >= 0.216
            or scene.rigid
            or not scene.target
            or not scene.on_miller(scene.target)
            or scene.seen != scene.time
            or scene.target.source not in ("FOLO", "target outline", "health bar")
        ):
            self.contact = -math.inf
            self.light = None
            return None
        if (
            self.light
            and 0 <= last_roll - self.requested < 0.15
            and 0 <= now - last_roll < 0.24
            and clearance_in(route, self.light) >= 3
        ):
            return self.light, False
        if self.contact == -math.inf or scene.time - self.last_close > 0.36:
            self.contact = scene.time
        self.last_close = scene.time
        if distance >= 0.20 or now - last_roll <= 1.59 or age < 2.32:
            return None
        if not (1.21 < now - hurt < 1.53 or now - max(self.contact, last_roll) > 1.51):
            return None
        side = sidestep((body[0], body[1] - 0.045), route.clearance, heading, boss=True)
        if side is None or clearance_in(route, side) < 3:
            return None
        self.light, self.requested = side, now
        return side, True
