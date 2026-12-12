"""Recognize approaching fiery quills on the Riverbank's 640 × 360 combat view."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from live_poe2_capture import cv2

Vec = tuple[float, float]
# Four pixels per occupancy cell. Coordinates inside the detector are in pixels.
_HERO = (320, 164)
_SHAPE = (90, 160)


@dataclass(frozen=True)
class Quills:
    """One frame of sparks plus short-lived bearings of exits and lightning flashes."""

    time: float
    incoming: Vec | None
    cells: np.ndarray | None
    sparks: tuple[tuple[float, float, float, float], ...] = ()
    exits: tuple[tuple[float, float], ...] = ()
    lightning: tuple[tuple[float, float], ...] = ()


def _orange(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find orange pixels while masking the HUD and the hero's own burning status."""
    crop = rgb[:318]
    if cv2 is not None:
        r, g, b = cv2.split(crop)
        mask = (r >= 112) & (b <= 140) & (cv2.subtract(r, g) >= 26)
        mask &= (cv2.subtract(g, b) >= 10) & (cv2.subtract(r, b) >= 64)
    else:
        r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
        mask = (r >= 112) & (b <= 140) & (r - g >= 26) & (g - b >= 10) & (r - b >= 64)
    mask[282:, :212] = mask[282:, 408:] = False
    mask[:122, 502:] = mask[:56, :42] = mask[:24, 232:408] = False
    mask[126:188, 298:342] = False
    # Bound work on transitions and full-screen effects.
    count = np.count_nonzero(mask)
    if not 10 <= count <= 3500:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    if cv2 is not None:
        points = cv2.findNonZero(mask.view("u1")).reshape(-1, 2)
        return points[:, 0], points[:, 1]
    y, x = np.nonzero(mask)
    return x, y


def _clusters(cells: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Group nearby tips within two grid steps, including diagonal neighbours."""
    if cv2 is not None:
        # One-sided dilation plus 8-connectivity joins cells up to distance two.
        spread = cv2.dilate(cells.view("u1"), np.ones((2, 2), "u1"))
        _, label = cv2.connectedComponents(spread, connectivity=8)
        ids = label[y, x]
        order = np.argsort(ids, kind="stable")
        for group in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
            if 10 <= group.size <= 440:
                yield group
        return
    groups = {}
    for i, pos in enumerate(zip(x.tolist(), y.tolist())):
        groups.setdefault(pos, []).append(i)
    while groups:
        first, ids = groups.popitem()
        stack = [first]
        while stack:
            a, b = stack.pop()
            for i in range(a - 2, a + 3):
                for j in range(b - 2, b + 3):
                    found = groups.pop((i, j), None)
                    if found:
                        stack.append((i, j))
                        ids.extend(found)
        if 10 <= len(ids) <= 440:
            yield np.asarray(sorted(ids))


def _old_cells(cells: np.ndarray, shift: Vec) -> np.ndarray:
    """Move last scan's fire with the terrain, allowing a one-cell registration error."""
    dx, dy = round(shift[0] * 160), round(shift[1] * 90)
    moved = np.zeros_like(cells)
    if abs(dx) < 160 and abs(dy) < 90:
        moved[max(0, dy) : min(90, 90 + dy), max(0, dx) : min(160, 160 + dx)] = cells[
            max(0, -dy) : min(90, 90 - dy), max(0, -dx) : min(160, 160 - dx)
        ]
    wide = moved.copy()
    wide[1:] |= moved[:-1]
    wide[:-1] |= moved[1:]
    moved = wide.copy()
    moved[:, 1:] |= wide[:, :-1]
    moved[:, :-1] |= wide[:, 1:]
    return moved


def _near(rgb, x, y, pad):
    return rgb[
        max(0, int(y.min()) - pad) : int(y.max()) + pad + 1, max(0, int(x.min()) - pad) : int(x.max()) + pad + 1
    ]


def _warmth(rgb, x, y):
    crop = _near(rgb, x, y, 2)
    red = crop[..., 0].astype(np.int16)
    warm = (red >= 100) & (red - crop[..., 2] >= 45)
    return float(crop[..., 1][warm].mean())


def _approaching(sparks, shift, dt, angle, radius, tip):
    """Match one predecessor before measuring closing speed or rejecting an outgoing streak."""
    # A volley can put several sparks on the same bearing. Match the centre
    # and the near tip together after taking out camera motion. Coordinate
    # tie-breaks make the result independent of connected component order.
    cx, cy = radius * math.cos(angle), radius * math.sin(angle)
    best = None
    for x, y, tx, ty in sparks:
        x, tx = x + 640 * shift[0], tx + 640 * shift[0]
        y, ty = y + 360 * shift[1], ty + 360 * shift[1]
        if math.cos(angle - math.atan2(y, x)) < math.cos(0.42):
            continue
        travel = math.hypot(tip[0] - tx, tip[1] - ty)
        distance = math.hypot(x - cx, y - cy)
        if min(travel, distance) > 1250 * dt:
            continue
        match = (travel + distance, travel, x, y, tx, ty)
        if best is None or match < best:
            best = match
    if best is None:
        return False
    _, travel, x, y, tx, ty = best
    old_near = math.hypot(tx, ty)
    dc, dp = math.hypot(x, y) - radius, old_near - math.hypot(*tip)
    if dc <= -8 and dp <= -4:
        return None
    closing = max(dc, dp)
    return (
        dc >= 2
        and dp >= 4
        and closing >= 8
        and 85 * dt <= closing <= 1250 * dt
        and travel >= 5
        and (tx - tip[0]) * tx + (ty - tip[1]) * ty >= 0.55 * travel * old_near
    )


def scan_quills(rgb: np.ndarray, now: float, previous: Quills | None, shift: Vec) -> Quills:
    """Return a bearing only for novel, incoming streaks crossing the hero's path."""
    if previous and not 0.03 <= now - previous.time <= 0.30:
        previous = None
    exits = [(t, a) for t, a in previous.exits if now - t <= 0.48] if previous else []
    blue = [(t, a) for t, a in previous.lightning if now - t <= 0.42] if previous else []
    xs, ys = _orange(rgb)
    if not xs.size:
        return Quills(now, None, None, (), tuple(exits), tuple(blue))
    gx, gy = xs // 4, ys // 4
    cells = np.zeros(_SHAPE, dtype=bool)
    cells[gy, gx] = True
    fresh = None
    if previous and previous.cells is not None:
        fresh = ~_old_cells(previous.cells, shift)[gy, gx]
    sparks, candidates = [], []
    for ids in _clusters(cells, gx, gy):
        x, y = xs[ids], ys[ids]
        cx, cy = float(x.mean()) - _HERO[0], float(y.mean()) - _HERO[1]
        radius = math.hypot(cx, cy)
        if radius < 30:
            continue
        pixels = rgb[y, x]
        if np.median(pixels[:, 0].astype(np.int16) - pixels[:, 1]) < 42 or pixels[:, 2].mean() > 78:
            continue
        angle = math.atan2(cy, cx)
        patch = _near(rgb, x, y, 10)
        b = patch[..., 2].astype(np.int16)
        lightning = np.count_nonzero((b > 125) & (b - patch[..., 0] > 24))
        n = ids.size
        if lightning > 20 and 4 * lightning >= n:
            blue.append((now, angle))
            continue
        px, py = x.astype(np.float32) - _HERO[0], y.astype(np.float32) - _HERO[1]
        if n <= 380:
            k = np.argmin(px * px + py * py)
            sparks.append((cx, cy, float(px[k]), float(py[k])))
        if n < 12:
            continue
        # The principal axis of a streak points towards its brighter tip.
        dx, dy = px - cx, py - cy
        xx, xy, yy = float(dx @ dx) / n, float(dx @ dy) / n, float(dy @ dy) / n
        gap = math.hypot(xx - yy, 2 * xy)
        width2 = max(0.0, (xx + yy - gap) * 0.5)
        ratio = math.sqrt((xx + yy + gap) * 0.5 / max(0.25, width2))
        if width2 > 64 or ratio < 2.1:
            continue
        axis = 0.5 * math.atan2(2 * xy, xx - yy)
        vx, vy = math.cos(axis), math.sin(axis)
        if vx * cx + vy * cy > 0:
            vx, vy = -vx, -vy
        align = -(cx * vx + cy * vy) / radius
        miss = abs(cx * vy - cy * vx)
        if miss > 34 or align < 0.75:
            continue
        proj = dx * vx + dy * vy
        low, high = float(proj.min()), float(proj.max())
        length = high - low
        if length < 16:
            continue
        if fresh is not None:
            new = fresh[ids]
            if new.sum() < 5 or (new.mean() < 0.40 and new[proj >= high - 0.35 * length].mean() < 0.30):
                continue
        tip = (cx + high * vx, cy + high * vy)
        tracked = (
            _approaching(previous.sparks, shift, now - previous.time, angle, radius, tip) if previous else False
        )
        if tracked is None:
            continue
        if not tracked:
            # A single scan needs stronger shape, aim and brightness evidence.
            if (
                n < 18
                or length < (28 if previous else 36)
                or ratio < (3 if previous else 4.2)
                or width2 > 6.5**2
            ):
                continue
            if miss > 28 or align < 0.85 or radius < 34 or math.hypot(cx + low * vx, cy + low * vy) < 48:
                continue
            if any(math.cos(angle - a) <= -math.cos(0.65) for _, a in exits):
                continue
        # A fading tail can briefly be as bright as the leading edge on a
        # tracked ray. A clearly hotter far end contradicts an incoming match.
        head, tail = proj >= high - 0.28 * length, proj <= low + 0.28 * length
        if _warmth(rgb, x[head], y[head]) + (20 if tracked else 0) < _warmth(rgb, x[tail], y[tail]):
            continue
        candidates.append((tracked, align, -radius, angle, ((cx + _HERO[0]) / 640, (cy + _HERO[1]) / 360)))
    blue = blue[-8:]
    best = max(
        (c for c in candidates if all(math.cos(c[3] - a) < math.cos(0.60) for _, a in blue)), default=None
    )
    if best:
        exits.append((now, best[3]))
    return Quills(now, best[4] if best else None, cells, tuple(sparks), tuple(exits[-6:]), tuple(blue))
