"""Recognize Riverbank world plates by their small capitals, word spacing and surrounds."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from live_poe2_capture import cv2
from live_poe2_gate import gate_center
from live_poe2_path import MapRoute, clearance_in


@dataclass(frozen=True)
class WorldPlate:
    """A point on a text plate, never an extrapolated object position."""

    kind: str
    xy: tuple[float, float]


def _ink(rgb: np.ndarray) -> np.ndarray:
    # Neutral text only. Reject coloured drops, fire, cyan labels and gold HUD highlights.
    if rgb.dtype == np.uint8:
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        return (
            (g > 109)
            & ((np.maximum(r, b) - np.minimum(r, b)) < 44)
            & ((np.maximum(g, r) - np.minimum(g, r)) < 32)
        )
    p = rgb.astype(np.int16)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    return (g > 109) & (np.abs(r - b) < 44) & (np.abs(g - r) < 32)


def _chest(s: np.ndarray, cx: int, cy: int, scale: float) -> WorldPlate | None:
    h, w = s.shape[:2]
    half = round(42 * scale)
    rad = round(10 * scale)
    y0, x0 = cy - rad, cx - half
    if x0 < 0 or y0 < 0 or cx + half > w or cy + rad > h:
        return None
    box = s[y0 : cy + rad, x0 : cx + half]
    fg = _ink(box)
    ink = fg.sum(axis=1) >= half * 0.27
    if not ink[rad]:
        return None
    blank = np.flatnonzero(~ink)
    top = int(blank[blank < rad].max(initial=-1)) + 1
    end = int(blank[blank > rad].min(initial=ink.size))
    if top < 1 or end == len(fg) or not 4 * scale <= end - top <= 9.5 * scale:
        return None
    body = fg[top:end]
    cols = np.flatnonzero(body.sum(axis=0) >= max(2, round(1.55 * scale)))
    if len(cols) < half * 0.61:
        return None
    x1, x2 = int(cols[0]), int(cols[-1] + 1)
    width = x2 - x1
    if not 61 * scale <= width <= 77 * scale:
        return None
    center = (x1 + x2) // 2
    tx, ty = x0 + center, y0 + (top + end) // 2
    if ty > 0.81 * h and not 0.285 * w < tx < 0.713 * w:
        return None
    # A long blank between the two words, then the taller initial of the second word.
    pivot = int(x1 + width * 0.492)
    margin = max(2, round(3 * scale))
    core = body[:, pivot - margin : pivot + margin + 1].sum(axis=0)
    if np.count_nonzero(core == 0) < max(2, int(2 * scale)):
        return None
    dark = box[top:end, x1:x2, 1]
    if np.count_nonzero(dark < 84) < 0.36 * dark.size:
        return None
    higher = fg[max(0, top - round(3 * scale)) : top, :]
    cap1 = higher[:, x1 : x1 + round(9 * scale)]
    cap2 = higher[:, pivot : pivot + round(12 * scale)]
    extra = int(higher.sum()) - int(cap1.sum()) - int(cap2.sum())
    if not cap1.any() or not cap2.any() or extra > 4 * scale * scale:
        return None
    # Check the separating space, the initial L and the crossbar of the final T.
    profile = body[:, x1:x2]
    tails = profile[:, -round(0.071 * width) :]
    if profile[:, : round(0.044 * width)].mean() < 0.34 or tails[0].sum() < max(1, round(scale)):
        return None
    if profile[:, round(0.46 * width) : round(0.533 * width)].mean() > 0.085:
        return None
    if profile[-1, : round(0.082 * width)].sum() < 1.8 * scale:
        return None
    # A tutorial beacon leaves a broad, warm plume directly above the chest.
    plume = s[
        max(0, ty - round(78 * scale)) : ty - round(15 * scale), tx - round(24 * scale) : tx + round(24 * scale)
    ]
    if not plume.size:
        return None
    r, g, b = plume.astype(np.int16).transpose(2, 0, 1)
    if np.count_nonzero((r > 54) & (r - b > 15) & (g - b > 4)) < 0.10 * r.size:
        return None
    return WorldPlate("chest", (tx / w, ty / h))


def _gem(s: np.ndarray, x: int, y: int, scale: float) -> WorldPlate | None:
    """Teal skill name on black, white socket dots at the right, tutorial beam above."""
    h, w = s.shape[:2]
    half, dy = round(65 * scale), round(12 * scale)
    if x < half or x + half >= w or y < 76 * scale or y > 0.79 * h:
        return None
    crop = s[y - dy : y + dy, x - half : x + half]
    r, g, b = crop.astype(np.int16).transpose(2, 0, 1)
    ink = (g > 70) & (g - r > 28) & (b - r > 22) & (np.abs(g - b) < 34)
    # Hover adds a teal border. Keep only the row group containing the text.
    blanks = np.flatnonzero(ink.sum(axis=1) < 3 * scale)
    ink[: int(blanks[blanks < dy].max(initial=-1)) + 1] = False
    ink[int(blanks[blanks > dy].min(initial=len(ink))) :] = False
    yy, xx = np.nonzero(ink)
    if len(xx) < 64 * scale * scale or not 6 * scale <= int(yy.max() - yy.min()) + 1 <= 13 * scale:
        return None
    left, right = int(xx.min()), int(xx.max())
    if not 85 * scale <= right - left <= 108 * scale:
        return None
    top, end = int(yy.min()), int(yy.max()) + 1
    if top < 1 or end >= len(ink) or (g[top:end, left:right] < 54).mean() < 0.40:
        return None
    dots = _ink(crop[top:end, right + round(3 * scale) : right + round(10 * scale)])
    if not dots.size or dots[: len(dots) // 2].sum() < 2 * scale or dots[len(dots) // 2 :].sum() < 2 * scale:
        return None
    tx, ty = x - half + (left + right) // 2, y - dy + (top + end) // 2
    plume = s[ty - round(70 * scale) : ty - round(13 * scale), tx - round(28 * scale) : tx + round(28 * scale)]
    r, g, b = plume.astype(np.int16).transpose(2, 0, 1)
    if np.count_nonzero((r > 98) & (r - b > 27) & (g - b > 13)) < 32 * scale * scale:
        return None
    return WorldPlate("skill_gem", (tx / w, ty / h))


def _runs(xs: np.ndarray, ys: np.ndarray, scale: float, step: int, max_gap: int = 11):
    """Return horizontal runs on single rows, allowing gaps between words."""
    split = np.flatnonzero((np.diff(ys) != 0) | (np.diff(xs) > max_gap * scale / step)) + 1
    starts, ends = np.r_[0, split], np.r_[split, len(xs)]
    nonempty = ends - starts >= max(7, round(17 * scale / step))
    starts, ends = starts[nonempty], ends[nonempty] - 1
    width = (xs[ends] - xs[starts] + 1) * step / scale
    return (xs[starts] + xs[ends]) * step // 2, ys[starts] * step, width


def find_plate(s: np.ndarray, *, after_boss: bool | None = None) -> WorldPlate | None:
    """Limit live scans to tutorial items or the gate. Run both for standalone inspection."""
    if after_boss is not False:
        if (point := gate_center(s)) is not None:
            return WorldPlate("encampment", point)
        if after_boss:
            return None
    h, w = s.shape[:2]
    scale = h / 720.0
    if h < 480 or w < h:
        return None
    step = max(1, round(2 * scale))
    x0, y0 = int(0.04 * w), int(0.065 * h)
    p = s[y0 : int(0.872 * h) : step, x0 : int(0.96 * w) : step]
    g_mask = p[..., 1] > 88
    if cv2 is not None:
        pts = cv2.findNonZero(g_mask.view(np.uint8))
        if pts is None or pts.shape[0] < 10:
            return None
        pts2 = pts.reshape(-1, 2)
        xs = pts2[:, 0]
        ys = pts2[:, 1]
    else:
        idx = np.flatnonzero(g_mask)
        if idx.size < 10:
            return None
        ys, xs = np.divmod(idx, g_mask.shape[1])
    px = p[ys, xs]
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    teal = (
        ((g - np.uint8(28)) > r)
        & (b > 22)
        & ((b - np.uint8(22)) > r)
        & ((np.maximum(g, b) - np.minimum(g, b)) < 34)
    )
    if int(np.count_nonzero(teal)) >= 14:
        xx, yy, width = _runs(xs[teal], ys[teal], scale, step, max_gap=24)
        for i in np.flatnonzero((width >= 80) & (width <= 111))[:12]:
            if (plate := _gem(s, x0 + int(xx[i]), y0 + int(yy[i]), scale)) is not None:
                return plate
    valid = _ink(px)
    xx, yy, width = _runs(xs[valid], ys[valid], scale, step)
    hits = (width >= 54) & (width <= 82)
    for i in np.flatnonzero(hits)[:40]:
        if (plate := _chest(s, x0 + int(xx[i]), y0 + int(yy[i]), scale)) is not None:
            return plate
    return None


@dataclass(frozen=True)
class PlateMove:
    """A short approach, a stationary interaction, or a quiet confirmation window."""

    direction: tuple[float, float]
    aim: tuple[float, float]
    click: bool
    detail: str


class PlateApproach:
    """Bound the approach and require a fresh, stationary read before a precision click."""

    def __init__(self) -> None:
        self.reset()
        self._ignore_until: dict[str, float] = {}

    def reset(self) -> None:
        """Cancel any pending click on combat, loss of focus or an interrupted scan."""
        self._kind = ""
        self._started = self._settled = self._pressed = -math.inf
        self._attempts = 0
        self._anchor: tuple[float, float] | None = None

    def step(
        self,
        plate: WorldPlate | None,
        now: float,
        scan_time: float,
        hero: tuple[float, float],
        route: MapRoute,
        aspect: float,
    ) -> PlateMove | None:
        """Never click from a predicted location, a stale scan, or an unconfirmed label."""
        if not 0 <= now - scan_time < 0.2:
            self.reset()
            return None
        if not plate:
            # Leave time for a newly opened chest to drop an item.
            if now - self._pressed < 0.45 and self._anchor is not None:
                return PlateMove((0.0, 0.0), self._anchor, False, "Check interaction")
            self._settled = -math.inf
            self._anchor = None
            return None
        kind = plate.kind
        if kind not in ("chest", "encampment", "skill_gem") or now < self._ignore_until.get(kind, -math.inf):
            return None
        if kind != self._kind:
            self.reset()
            self._kind, self._started = kind, now
        if now - self._started > 3.2 or (self._attempts >= 2 and now - self._pressed > 0.45):
            self._ignore_until[kind] = now + 8.0
            self.reset()
            return None
        x, y = plate.xy
        label = {"chest": "Large Chest", "encampment": "Clearfell Encampment", "skill_gem": "Skill Gem"}[kind]
        dx, dy = (x - hero[0]) * aspect, y - hero[1]
        # The object sits slightly below its plate on the ground plane.
        direction = dx, dy + 0.035
        if math.hypot(*direction) > 0.19:
            if clearance_in(route, direction) < 2:
                return None
            self._anchor = None
            self._settled = -math.inf
            return PlateMove(direction, (x, y + 0.033), False, "Approach " + label)
        if not (0.09 < x < 0.91 and 0.10 < y < 0.79):
            return None
        if self._anchor is None or math.dist(self._anchor, plate.xy) > 0.008:
            self._anchor, self._settled = plate.xy, scan_time
        # Repeated decisions on one scan cannot satisfy the stationary check.
        if scan_time - self._settled >= 0.105 and self._attempts < 2 and now - self._pressed > 0.85:
            self._pressed = now
            self._attempts += 1
        return PlateMove((0.0, 0.0), plate.xy, now - self._pressed < 0.085, "Interact · " + label)
