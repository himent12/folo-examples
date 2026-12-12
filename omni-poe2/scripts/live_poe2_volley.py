"""Screen-space glow and volley cues in the Riverbank starter encounter."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from live_poe2_capture import cv2

Vec = tuple[float, float]


@dataclass(frozen=True)
class Windup:
    """Time-stamped, camera-aligned cluster of quill tips."""

    xy: Vec
    first: float
    hits: int
    scans: int = 1
    changed: bool = False

    def ready(self, now: float) -> bool:
        """A compact, growing spark cluster. A static light cannot remain a threat."""
        return self.scans >= 2 and self.changed and 0.088 <= now - self.first <= 0.56


def _clusters(
    rgb: np.ndarray,
    channels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Iterator[tuple[Vec, int]]:
    """Use a 640 by 360 RGB combat crop, excluding orbs, overhead HUD and the burning hero."""
    rgb = rgb[38:284, 101:538, :3]
    # Thin glowing tips around a darker body. Counting diffuse hot pixels
    # under the player would confuse a burning debuff with a second attacker.
    if channels is not None:
        r, _, _, rg, rb, gb = channels
        m = (r > 91) & (rg > 25) & (gb > 7) & (rb > 63)
    elif cv2 is not None:
        r, g, b = cv2.split(rgb)
        m = (r > 91) & (cv2.subtract(r, g) > 25) & (cv2.subtract(g, b) > 7) & (cv2.subtract(r, b) > 63)
    else:
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        m = (r > 91) & (r - g > 25) & (g - b > 7) & (r - b > 63)
    m[180:, :105] = False
    m[:93, 389:] = False
    m[98:157, 200:238] = False
    if int(np.count_nonzero(m)) < 9:
        return
    if cv2 is not None:
        sums = cv2.boxFilter(
            m.view("u1"), cv2.CV_16U, (25, 25), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
    else:
        t = np.pad(m, ((13, 12), (13, 12))).cumsum(0, dtype="i4").cumsum(1, dtype="i4")
        sums = t[25:, 25:] + t[:-25, :-25] - t[:-25, 25:] - t[25:, :-25]
    sums[:13] = sums[-13:] = 0
    sums[:, :13] = sums[:, -13:] = 0
    for _ in range(6):
        y, x = map(int, np.unravel_index(sums.argmax(), sums.shape))
        h = int(sums[y, x])
        if h < 9:
            break
        sums[max(y - 30, 0) : y + 31, max(x - 30, 0) : x + 31] = 0
        yy, xx = np.nonzero(m[y - 12 : y + 13, x - 12 : x + 13])
        yy += y - 12
        xx += x - 12
        ux, uy = xx.mean(), yy.mean()
        crop = rgb[yy, xx, :]
        halo = m[max(y - 24, 0) : y + 25, max(x - 24, 0) : x + 25]
        spread = int(halo.sum()) - h
        bright = int((crop[:, 0] >= 220).sum())
        sparks = int(((crop[:, 0] >= 132) & (crop[:, 1] > 72)).sum())
        if not (10 <= h <= 80 and spread < 6 and bright <= 0.30 * h and sparks >= 3):
            continue
        if np.ptp(xx) < 6 or np.ptp(yy) < 7 or crop[:, 1].mean() >= 100:
            continue
        xy = float(ux + 101) / 640, float(uy + 38) / 360
        if 0.112 <= math.hypot((xy[0] - 0.5) * 16 / 9, xy[1] - 0.46) <= 0.50:
            yield xy, h


def scan_windup(
    rgb: np.ndarray,
    now: float,
    previous: Windup | None,
    shift: Vec,
    *,
    channels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Windup | None:
    """Require repeated sightings on the same world point before granting a sidestep."""
    best = None
    for xy, hits in _clusters(rgb, channels=channels):
        candidate = Windup(xy, now, hits)
        if previous:
            dx = xy[0] - previous.xy[0] - shift[0]
            dy = xy[1] - previous.xy[1] - shift[1]
            if math.hypot(dx * 16 / 9, dy) < 0.042:
                changed = previous.changed or hits >= previous.hits + 3
                return Windup(xy, previous.first, hits, previous.scans + 1, changed)
        if best is None:
            best = candidate
    return best


def _crossfire(sources: tuple[Vec, ...], clearance: tuple[int, ...], heading: Vec) -> Vec | None:
    """Cross as many flight paths as possible without turning into another shot."""
    axes = []
    for sx, sy in sources:
        dx, dy = (sx - 0.5) * 16 / 9, sy - 0.46
        distance = math.hypot(dx, dy)
        if distance >= 0.075:
            axes.append((dx / distance, dy / distance))
    choices = []
    for i, free in enumerate(clearance):
        if free < 4:
            continue
        x, y = math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)
        toward = [x * u + y * v for u, v in axes]
        crossed = sum(abs(dot) <= 0.842 for dot in toward)
        if not crossed:
            continue
        # Prefer crossing all rays. In a narrow lane, move away from a
        # blocked ray while crossing the others. Preserve the leading
        # threat as the tie-breaker when two directions are equally safe.
        into = sum(dot > 0.842 for dot in toward)
        value = (
            sum(abs(x * v - y * u) for u, v in axes) / len(axes)
            + 0.10 * (x * heading[0] + y * heading[1])
            + min(free, 10) * 0.035
        )
        choices.append((crossed, -into, abs(toward[0]) <= 0.842, value, (x, y)))
    return max(choices)[-1] if choices else None


def sidestep(
    source: Vec,
    clearance: tuple[int, ...],
    heading: Vec,
    *,
    boss: bool = False,
    airborne: bool = False,
    others: tuple[Vec, ...] = (),
) -> Vec | None:
    """Close the gap on a windup, then favour crossing the line of a projectile in flight."""
    if airborne and others:
        return _crossfire((source, *others), clearance, heading)
    dx = (source[0] - 0.5) * 16 / 9
    # A boss warning flares near its shoulders. Estimate its centre before choosing a tangent.
    dy = source[1] - 0.46 + (0.055 if boss else 0.0)
    radius = math.hypot(dx, dy)
    if radius < (0.035 if boss else 0.075 if airborne else 0.132):
        return None
    choices = []
    for i, free in enumerate(clearance):
        if free < 4:
            continue
        angle = i * math.pi / 4
        x, y = math.cos(angle), math.sin(angle)
        toward = (x * dx + y * dy) / radius
        if abs(toward) > 0.842 or (boss and toward > 0.40):
            continue
        value = (
            (-0.65 if boss else 0.0 if airborne else 1.75) * toward
            + 1.4 * abs(x * dy - y * dx) / radius
            + 0.28 * (x * heading[0] + y * heading[1])
            + min(free, 10) * 0.075
        )
        choices.append((value, (x, y)))
    return max(choices)[1] if choices else None
