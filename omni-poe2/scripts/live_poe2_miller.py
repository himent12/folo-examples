"""Keep the Monk moving across a Miller windup until the delayed strike passes."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from live_poe2_path import MapRoute
from live_poe2_volley import sidestep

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
) -> Vec | None:
    """Steer tangentially as the boss turns. Avoid returning toward a delayed fissure."""
    if body is None:
        body = origin
    dx, dy = (body[0] - 0.50) * 16 / 9, body[1] - 0.46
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
