"""Riverbank starter Monk. Fuse visually distinct enemy cues and track one reachable target."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from PIL import Image

from live_poe2_capture import phase_correlate_numpy
from live_poe2_path import MapRoute, clearance_in

Vec = tuple[float, float]


@dataclass(frozen=True)
class Target:
    """A normalized aim point on the body, with the evidence that produced it."""

    xy: Vec
    source: str
    score: float

    def box(self) -> dict[str, Any]:
        """Show the same target on the HUD that drives the controller."""
        return dict(cx=self.xy[0], cy=self.xy[1], w=0.048, h=0.115, score=self.score,
                    class_id=1, class_name="enemy", source=self.source)


@dataclass(frozen=True)
class Encounter:
    """Immutable evidence from one distinct scan. Timeouts are in seconds, never render frames."""

    time: float
    gray: np.ndarray
    motion: tuple[Vec, ...]
    target: Target | None
    seen: float
    aspect: float
    visible: tuple[Target, ...] = ()

    def overlay(self, boxes: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Include sighted enemies on the HUD even if too far to chase or behind a wall."""
        cues = [self.target] if self.target and self.target.source in ("target outline", "health bar") else []
        for t in self.visible:
            if all(_distance(t.xy, other.xy, self.aspect) > 0.055 for other in cues):
                cues.append(t)
        return [t.box() for t in cues[:6]] + list(boxes or ())


def _number(n: Any) -> float:
    return float(n) if type(n) in (float, int) and math.isfinite(n) else 0.0


def _distance(a: Vec, b: Vec, aspect: float) -> float:
    return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1])


def _playfield(x: float, y: float) -> bool:
    return (0.08 < x < 0.92 and 0.105 < y < 0.795
            and not (x > 0.765 and y < 0.385)
            and not (x < 0.175 and y < 0.31)
            and not (x < 0.26 and y > 0.65))


def urgent_evasion(tel: dict[str, Any], encounter: Encounter | None) -> bool:
    """Leave an imminent dodge to the reflex engine, including hazards during melee."""
    ctrl = tel.get("control")
    buttons = ctrl.get("buttons") if isinstance(ctrl, dict) else None
    if not isinstance(buttons, dict) or buttons.get("dodge_roll") is not True:
        return False
    if _number(tel.get("cur_threat_risk")) < 0.55:
        return False
    for b in tel.get("cur_boxes") or []:
        if not isinstance(b, dict) or b.get("class_id") not in (2, 3) or _number(b.get("score")) < 0.45:
            continue
        xy = _number(b.get("cx")), _number(b.get("cy"))
        if not _playfield(*xy) or _distance(xy, (0.5, 0.46), 1.78) > 0.24:
            continue
        # A small hazard box on the highlighted body is often the misclassified zombie itself.
        if encounter and encounter.target and _distance(xy, encounter.target.xy, encounter.aspect) < 0.065:
            if b.get("class_id") == 2 and _number(b.get("w")) < 0.10:
                continue
        return True
    return False


def _box_sum(a: np.ndarray, ry: int, rx: int) -> np.ndarray:
    """Centered rectangular sums, using one padded integral image."""
    s = np.pad(a, ((ry+1, ry), (rx+1, rx))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    h, w = ry * 2 + 1, rx * 2 + 1
    return s[h:, w:] + s[:-h, :-w] - s[:-h, w:] - s[h:, :-w]


def _red_targets(rgb: np.ndarray) -> list[Target]:
    """Read short floating bars and red target outlines separately from the top monster plate."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    # A hovering / auto-selected monster shows its name and life at the very top of the field.
    red = (r - g >= 19) & (r - b >= 9) & (r >= 40) & (b >= g - 5)
    named = red[7:30, 262:378].sum() >= 32
    red[:36] = red[278:] = False
    red[:, :50] = red[:, 590:] = False
    red[:128, 488:] = red[:110, :114] = red[226:, :163] = False
    result = []
    if red.sum() < 9:
        return result
    # Each fill is a thin, flat run 10-40 px long at 360p. Reject the player mana strip and fire.
    rows = red & (r >= 54) & (r - g >= 32)
    for y in np.flatnonzero(rows.sum(1) >= 10):
        edges = np.flatnonzero(np.diff(np.pad(rows[y], 1)))
        for x1, x2 in edges.reshape(-1, 2):
            if not 10 <= x2 - x1 <= 40 or (r[y, x1:x2] - b[y, x1:x2]).mean() < 26:
                continue
            x = (x1 + x2) // 2
            if red[y-4:y+5, x1:x2].sum() > (x2-x1)*4:
                continue
            if (b[y+1:y+6, x1:x2] - r[y+1:y+6, x1:x2] > 48).sum() >= x2-x1:
                continue
            xy = x / 640, (y + 27) / 360
            if _playfield(*xy) and not any(math.dist(t.xy, xy) < 0.020 for t in result):
                result.append(Target(xy, "health bar", 0.92))
    if named:
        # A thin outline spans multiple scanlines. Blood spots, the life globe and text do not.
        sums = _box_sum(red, 22, 15)
        sums[:22] = sums[-22:] = 0
        for _ in range(3):
            y, x = np.unravel_index(sums.argmax(), sums.shape)
            if sums[y, x] < 20:
                break
            sums[max(0,y-27):y+28, max(0,x-20):x+21] = 0
            yy, xx = np.nonzero(red[y-22:y+23, x-15:x+16])
            if not 20 <= len(yy) <= 630 or np.ptp(yy) < 16 or np.ptp(xx) < 6:
                continue
            xy = float(x - 15 + xx.mean()) / 640, float(y - 22 + yy.mean()) / 360
            if _playfield(*xy) and not any(_distance(t.xy, xy, 1.78) < 0.055 for t in result):
                result.append(Target(xy, "target outline", 0.96))
    return result


def _motion(gray: np.ndarray, prev: np.ndarray) -> tuple[Vec, tuple[Vec, ...]]:
    """Remove camera travel and find compact movement above local rain and lighting changes."""
    (dx, dy), confidence = phase_correlate_numpy(prev[16:148, 54:266], gray[16:148, 54:266])
    if confidence < 0.10 or math.hypot(dx, dy) > 48:
        return (0.0, 0.0), ()
    # Compare on the overlapping interior only. Clamping to the local min/max accommodates
    # subpixel scrolling without mistaking every high-contrast rock edge for movement.
    old = np.roll(prev, (round(dy), round(dx)), axis=(0, 1))
    padded = np.pad(old, 1, mode="edge")
    shifts = [padded[y:y+180, x:x+320] for y in range(3) for x in range(3)]
    light = gray - np.maximum.reduce(shifts)
    dark = np.minimum.reduce(shifts) - gray
    mask = (light > 6) | (dark > 6)
    mask[:max(14, 15 + round(dy))] = mask[min(148, 148 + round(dy)):] = False
    mask[:, :max(24, 25 + round(dx))] = mask[:, min(295, 294 + round(dx)):] = False
    mask[:65, 245:] = mask[:51, :54] = mask[115:, :80] = False
    mask[56:104, 145:175] = False
    shift = dx / 320, dy / 180
    if not 13 <= mask.sum() < 1800:
        return shift, ()
    peaks = _box_sum(mask, 9, 6)
    peaks = 5 * peaks - _box_sum(mask, 18, 12)
    candidates = []
    for _ in range(5):
        y, x = np.unravel_index(peaks.argmax(), peaks.shape)
        if peaks[y, x] < 88:
            break
        peaks[max(0,y-16):y+17, max(0,x-12):x+13] = 0
        xy = float(x) / 320, float(y) / 180
        if not _playfield(*xy) or not 0.105 < _distance(xy, (0.50, 0.45), 1.78) < 0.48:
            continue
        # A passing body hides some ground and uncovers other ground. Reflections on
        # wet rock often only brighten or only dim, even after camera compensation.
        region = np.s_[y-9:y+10, x-6:x+7]
        active = mask[region]
        bright = np.count_nonzero(active & (light[region] > 6))
        if min(bright, np.count_nonzero(active) - bright) >= 2:
            candidates.append(xy)
    return shift, tuple(candidates)


def observe(frame: Image.Image | np.ndarray, boxes: list[dict[str, Any]] | None, now: float,
            previous: Encounter | None) -> Encounter | None:
    """Associate silhouettes across distinct frames after removing camera travel."""
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3 or min(a.shape[:2]) < 160:
        return None
    aspect = a.shape[1] / a.shape[0]
    image = frame if isinstance(frame, Image.Image) and frame.mode == "RGB" else Image.fromarray(a[:, :, :3])
    if image.size == (1280, 720):
        image = image.reduce(2)
    elif image.size != (640, 360):
        image = image.resize((640, 360), Image.Resampling.BILINEAR)
    gray = np.asarray(image.convert("L").reduce(2), dtype=np.int16)
    candidates = _red_targets(np.asarray(image))
    visible = tuple(candidates)
    hero = (0.5, 0.45)
    if previous and not 0.035 <= now - previous.time <= 0.40:
        previous = None
    shift, motion = _motion(gray, previous.gray) if previous else ((0.0, 0.0), ())
    tracked = None
    if previous:
        if previous.target:
            x, y = previous.target.xy
            tracked = (x + shift[0], y + shift[1])
        for xy in motion:
            old = xy[0] - shift[0], xy[1] - shift[1]
            prior = min(previous.motion, key=lambda p: _distance(old, p, aspect), default=None)
            if prior is None:
                continue
            travel = _distance(old, prior, aspect)
            closing = _distance(prior, hero, aspect) - _distance(old, hero, aspect)
            if 0.009 < travel < 0.086 and closing > 0.004 and _distance(xy, hero, aspect) < 0.34:
                candidates.append(Target(xy, "approaching motion", 0.56))
    for box in boxes or []:
        if not isinstance(box, dict) or type(box.get("class_id")) is not int or box["class_id"] != 1:
            continue
        xy = _number(box.get("cx")), _number(box.get("cy"))
        score = _number(box.get("score"))
        if not _playfield(*xy) or _distance(xy, hero, aspect) < 0.035:
            continue
        if score >= 0.34 or (score >= 0.14 and any(_distance(xy, p, aspect) < 0.06 for p in motion)):
            candidates.append(Target(xy, "FOLO", min(1, score + 0.25)))
    def priority(target: Target) -> float:
        locked = tracked is not None and _distance(target.xy, tracked, aspect) < 0.085
        return _distance(target.xy, hero, aspect) - 0.34 * target.score - 0.09 * locked

    candidates = [t for t in candidates if _distance(t.xy, hero, aspect) <= 0.52]
    confirmed = [t for t in candidates if t.source != "approaching motion"]
    target = min(confirmed or candidates, key=priority, default=None)
    seen = now
    if not confirmed and previous and previous.target and tracked and now - previous.seen < 0.24:
        if _playfield(*tracked):
            target = Target(tracked, previous.target.source, previous.target.score)
            seen = previous.seen
    return Encounter(now, gray, motion, target, seen, aspect, visible)


def melee_command(encounter: Encounter | None, now: float, hero: Vec,
                  route: MapRoute | None, striking: bool = False) -> tuple[Target, float, float, bool] | None:
    """Walk into range, stop and swing. Do not pursue a fading track or push into a wall."""
    if encounter is None or encounter.target is None or now - encounter.seen > 0.25:
        return None
    t = encounter.target
    dx = (t.xy[0] - hero[0]) * encounter.aspect
    dy = t.xy[1] - hero[1]
    distance = math.hypot(dx, dy)
    if t.source == "approaching motion" or distance > 0.52:
        return None
    if distance <= (0.163 if striking else 0.145):
        return t, 0.0, 0.0, True
    # A single model box can land on shoreline clutter. Avoid turning over 120°
    # away from the route for a distant box, including its short tracked tail.
    # Still respond to nearby enemies and to bars or outlines in any direction.
    if t.source == "FOLO" and distance > 0.25 and route and route.heading:
        hx, hy = route.heading
        if dx * hx + dy * hy < -0.5 * distance:
            return None
    if encounter.seen < encounter.time:
        return t, 0.0, 0.0, False
    if route and clearance_in(route, (dx, dy)) < 2:
        return None
    return t, dx, dy, False
