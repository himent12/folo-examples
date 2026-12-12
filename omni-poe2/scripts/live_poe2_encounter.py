"""Riverbank starter Monk. Fuse visually distinct enemy cues and track one reachable target."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from live_poe2_capture import (
    correlate_spectra,
    cv2,
    phase_correlate_numpy,
    unit_spectrum,
)
from live_poe2_checkpoint import checkpoint_foot
from live_poe2_miller import circle, locate_miller
from live_poe2_path import MapRoute, clearance_in
from live_poe2_quills import Quills, scan_quills
from live_poe2_rigidity import SceneHistory
from live_poe2_survival import life_flask_fill
from live_poe2_thunder import thunder_equipped
from live_poe2_volley import Windup, scan_windup
from PIL import Image

Vec = tuple[float, float]
_MILLER_REACH = 0.175


@dataclass(frozen=True)
class Target:
    """A normalized aim point on the body, with the evidence that produced it."""

    xy: Vec
    source: str
    score: float

    def box(self) -> dict[str, Any]:
        """Show the same target on the HUD that drives the controller."""
        return {
            "cx": self.xy[0],
            "cy": self.xy[1],
            "w": 0.048,
            "h": 0.115,
            "score": self.score,
            "class_id": 1,
            "class_name": "enemy",
            "source": self.source,
        }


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
    experience: float | None = None
    last_kill: float = -math.inf
    fallen: Vec | None = None
    flask: float | None = None
    windup: Windup | None = None
    thunder_frames: int = 0
    pack: tuple[Target, ...] = ()
    boss_flash: Vec | None = None
    history: SceneHistory = field(default_factory=SceneHistory)
    rigid: bool = False
    hero_glow_until: float = -math.inf
    boss_active: bool = False
    dodge_prompt: bool = False
    miller_xy: Vec | None = None
    checkpoint: Vec | None = None
    _motion_cache: tuple[np.ndarray, np.ndarray | None, np.ndarray | None] | None = field(
        default=None, repr=False, compare=False
    )
    nearby_boxes: tuple[Vec, ...] = ()
    quills: Quills | None = field(default=None, repr=False, compare=False)

    def on_miller(self, target: Target) -> bool:
        """Require a localized boss. The persistent nameplate also covers his summons."""
        return (
            self.boss_active
            and self.miller_xy is not None
            and _distance(target.xy, self.miller_xy, self.aspect) <= 0.12
        )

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
    return (
        0.08 < x < 0.92
        and 0.105 < y < 0.795
        and not (x > 0.765 and y < 0.385)
        and not (x < 0.175 and y < 0.31)
        and not (x < 0.26 and y > 0.65)
    )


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
        # Falling Thunder leaves two small orange streaks behind the Miller.
        # His compact attack warning has a separate, timed dodge above this step.
        if (
            encounter
            and encounter.boss_active
            and encounter.thunder_frames >= 2
            and b["class_id"] == 2
            and 0 < _number(b.get("w")) < 0.10
            and 0 < _number(b.get("h")) < 0.14
        ):
            continue
        # A small hazard box on the highlighted body is often the misclassified zombie itself.
        if (
            encounter
            and encounter.target
            and _distance(xy, encounter.target.xy, encounter.aspect) < 0.065
            and b.get("class_id") == 2
            and _number(b.get("w")) < 0.10
        ):
            continue
        return True
    return False


def _box_sum(a: np.ndarray, ry: int, rx: int) -> np.ndarray:
    """Centered rectangular sums with zero padding and a NumPy integral-image fallback."""
    if cv2 is not None:
        # The largest window has 1,395 binary samples. Keep subtraction signed.
        return cv2.boxFilter(
            a.view(np.uint8),
            cv2.CV_32S,
            (2 * rx + 1, 2 * ry + 1),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
    s = np.pad(a, ((ry + 1, ry), (rx + 1, rx))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    h, w = ry * 2 + 1, rx * 2 + 1
    return s[h:, w:] + s[:-h, :-w] - s[:-h, w:] - s[h:, :-w]


def dodge_prompt(frame: np.ndarray) -> bool:
    """Read the centered gold Dodge heading above a line of pale tutorial text."""
    h, w = frame.shape[:2]
    if abs(w / h - 16 / 9) > 0.03 or h < 450:
        return False
    title = frame[round(0.605 * h) : round(0.631 * h), round(0.47 * w) : round(0.525 * w)]
    r, g, b = title.astype(np.int16).transpose(2, 0, 1)
    gold = (r > 100) & (g > 70) & (r - b > 46) & (g - b > 19)
    if not 0.055 < gold.mean() < 0.30 or gold.any(axis=0).mean() < 0.39:
        return False
    panel = frame[round(0.60 * h) : round(0.67 * h), round(0.409 * w) : round(0.586 * w)]
    if np.count_nonzero(panel[:, :, 0] < 30) < 0.65 * panel.shape[0] * panel.shape[1]:
        return False
    line = frame[round(0.644 * h) : round(0.669 * h), round(0.409 * w) : round(0.586 * w)]
    pale = (line[:, :, 0] > 103) & (line[:, :, 1] > 95) & (line[:, :, 2] > 77)
    return bool(0.04 < pale.mean() < 0.22 and pale.any(axis=0).mean() > 0.36)


def _crimson_ring(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> Vec | None:
    """Detect an expanding PC warning ring, even when its white core interrupts the red arc."""
    red = (r >= 127) & (r - g >= 66) & (r - b >= 36) & (b - g >= -7) & (b - g < 66)
    if np.count_nonzero(red) < 44:
        return None
    # Work from pairs of opposite red patches. Sample 24 points on their
    # circumference, requiring a clear centre. Plain hover rims and damage
    # sparks can be as bright as the ring but lack the circular structure.
    patch = _box_sum(red, 2, 2)
    yy, xx = np.nonzero(patch >= 6)
    if not 28 <= xx.size <= 6000:
        return None
    fine = _box_sum(red, 1, 1)
    height, width = red.shape
    for d, dy, dx in _WARNING_ARCS:
        keep = (xx + 2 * d < width) & (yy >= d) & (yy + d < height)
        x, y = xx[keep] + d, yy[keep]
        paired = (patch[y, x + d] >= 6) & (patch[y, x] < 7) & ((patch[y - d, x] >= 3) | (patch[y + d, x] >= 3))
        x, y = x[paired], y[paired]
        if not x.size:
            continue
        ry, rx = y[:, None] + dy, x[:, None] + dx
        outer = patch[ry, rx]
        inner = fine[ry, rx]
        # Reward both coverage and thickness. A saturated arc gets no
        # extra credit for white pixels on just one side of the circle.
        scores = (outer >= 6).sum(1) + np.minimum(5, inner).sum(1) * 0.20 + (outer >= 14).sum(1) * 0.45
        i = int(scores.argmax())
        if scores[i] >= 39:
            return float(x[i] + 58) / 640, float(y[i] + 22) / 360
    return None


_WARNING_ARCS = tuple(
    (
        d,
        np.rint(np.sin(np.arange(24) * np.pi / 12) * d).astype(int),
        np.rint(np.cos(np.arange(24) * np.pi / 12) * d).astype(int),
    )
    for d in (7, 10, 13, 16)
)


def miller_flash(rgb: np.ndarray) -> Vec | None:
    """Localize a dense crimson warning on the 640x360 combat image, excluding HUD elements."""
    r, g, b = rgb[22:312, 58:582].astype(np.int16).transpose(2, 0, 1)
    # Suppress the HUD on the private red-channel copy. The charge can
    # start just outside either wing of the boss bar.
    r[:14, 119:407] = 0
    r[19:33, 182:312] = 0
    r[:76, 479:] = 0
    r[210:, :122] = r[210:, 357:] = 0
    rg, bg = r - g, b - g
    ring = _crimson_ring(r, g, b)
    if ring is not None:
        return ring
    bloom = ((r >= 130) & (rg >= 70) & (r - b >= 35) & (bg >= 10)) | ((r >= 225) & (rg >= 45) & (bg >= 5))
    if np.count_nonzero(bloom) >= 24:
        thick = _box_sum(bloom, 3, 3)
        y, x = np.unravel_index(thick.argmax(), thick.shape)
        if thick[y, x] >= 21:
            # A bright core must coincide with the bloom. Disconnected hover
            # outlines, damage text and lightning sparks are insufficient.
            region = np.s_[max(0, y - 13) : y + 14, max(0, x - 13) : x + 14]
            core = (r[region] >= 175) & (rg[region] >= 75) & (bg[region] >= 20)
            # A lightning impact is mostly white with a thin magenta rim.
            # Require carmine across the bloom if no ring has formed.
            coat = bg[region][bloom[region]]
            if (
                np.count_nonzero(thick[region] >= 19) >= 17
                and np.count_nonzero(coat >= 26) >= 0.75 * coat.size
                and np.count_nonzero(_box_sum(core, 2, 2) >= 8) >= 10
            ):
                return float(x + 58) / 640, float(y + 22) / 360
    # On the PC HUD the warning sometimes appears nearly pure red against
    # the burning barricade. Require a larger, highly saturated patch.
    hot = (r >= 140) & (rg >= 100) & (r - b >= 55) & (bg >= 2) & (g < 102)
    if np.count_nonzero(hot) >= 50:
        density = _box_sum(hot, 3, 3)
        y, x = np.unravel_index(density.argmax(), density.shape)
        region = np.s_[max(0, y - 18) : y + 19, max(0, x - 18) : x + 19]
        if density[y, x] >= 25 and np.count_nonzero(density[region] >= 16) >= 90:
            return float(x + 58) / 640, float(y + 22) / 360
    return None


def _wounded_bars(
    rgb: np.ndarray, r_full: np.ndarray, on_pf: np.ndarray, y_off: int = 0, x_off: int = 0
) -> list[Target]:
    """Recover short red fills by verifying the rest of the empty 19 px rail at 360p."""
    if int(np.count_nonzero(on_pf)) < 2:
        return []
    out = []
    # The red part shrinks from the right and the brown glass stays level.
    # A short core alone could be blood, a torch or an outline.
    active_rows = np.flatnonzero(on_pf.sum(1) >= 2)
    for ry in active_rows:
        y = int(ry) + y_off
        row_on = np.zeros(r_full.shape[1], dtype=bool)
        row_on[x_off : x_off + on_pf.shape[1]] = on_pf[ry]
        r_row = r_full[y]
        edge = row_on[1:-9] & row_on[:-10] & ~row_on[2:-8] & (r_row[3:-7] <= 65) & (r_row[8:-2] <= 65)
        for last in np.flatnonzero(edge):
            end = int(last) + 2
            if r_row[end - 2 : end].max() < 111:
                continue
            off = np.flatnonzero(~row_on[end - 10 : end])
            if not off.size:
                continue
            x = end - 9 + int(off[-1])
            glass = rgb[y, end + 1 : x + 18].astype(np.int16)
            red, green, blue = glass[len(glass) // 2]
            if not (30 <= red <= 62 and 14 <= red - green <= 30 and 1 <= green - blue <= 13):
                continue
            if np.ptp(glass, axis=0).max() > 16:
                continue
            y0_p = max(0, ry - 3)
            y1_p = min(on_pf.shape[0], ry + 4)
            x0_p = max(0, x - x_off)
            x1_p = min(on_pf.shape[1], end - x_off)
            if int(np.count_nonzero(on_pf[y0_p:y1_p, x0_p:x1_p])) > (end - x) * 3:
                continue
            xy = (x + 9.5) / 640, (y + 27) / 360
            visible = _playfield(*xy) or (0.30 < xy[0] < 0.71 and 0.79 <= xy[1] <= 0.825)
            if visible and not any(math.dist(t.xy, xy) < 0.02 for t in out):
                out.append(Target(xy, "health bar", 0.92))
    return out


def _red_targets(
    rgb: np.ndarray, *, boss_active: bool = False
) -> tuple[list[Target], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None]:
    """Read short floating bars and red target outlines separately from the top monster plate."""
    # Check the top nameplate crop (23x124) separately from the playfield ROI (248x540).
    plate_crop = rgb[7:30, 258:382]
    if cv2 is not None and rgb.dtype == np.uint8:
        pr, pg, pb = cv2.split(plate_crop)
        prg = cv2.subtract(pr, pg)
        prb = cv2.subtract(pr, pb)
        pgb = cv2.subtract(pg, pb)
    else:
        pr, pg, pb = plate_crop.astype(np.int16).transpose(2, 0, 1)
        prg, prb, pgb = pr - pg, pr - pb, pg - pb
    pred = (prg >= 19) & (prb >= 9) & (pr >= 40) & (pgb <= 5)
    named = int(np.count_nonzero(pred[:, 4:120])) >= 32
    if named:
        # The red curtain at the checkpoint can cover the whole upper screen.
        # A real plate has a saturated, left-aligned fill or bright centered
        # type even when the enemy has very little life remaining.
        area = np.s_[1:11, :]
        strong = pred[area] & (pr[area] >= 85) & (prg[area] >= 48) & (prb[area] >= 35)
        title = np.s_[1:11, 41:83]
        white = (pr[title] > 136) & (pg[title] > 126) & (pb[title] > 121)
        named = int(strong[:, :21].sum()) >= 10 or int(strong.sum(1).max()) >= 40 or int(white.sum()) >= 8

    # Split and difference the combined playfield + windup ROI [36:284, 50:590] once.
    roi = rgb[36:284, 50:590]
    if cv2 is not None and rgb.dtype == np.uint8:
        r_roi, g_roi, b_roi = cv2.split(roi)
        rg_roi = cv2.subtract(r_roi, g_roi)
        rb_roi = cv2.subtract(r_roi, b_roi)
        gb_roi = cv2.subtract(g_roi, b_roi)
        windup_ch = (
            r_roi[2:, 51:488],
            g_roi[2:, 51:488],
            b_roi[2:, 51:488],
            rg_roi[2:, 51:488],
            rb_roi[2:, 51:488],
            gb_roi[2:, 51:488],
        )
    else:
        r_roi, g_roi, b_roi = roi.astype(np.int16).transpose(2, 0, 1)
        rg_roi, rb_roi, gb_roi = r_roi - g_roi, r_roi - b_roi, g_roi - b_roi
        windup_ch = None

    r, g, b = r_roi[:242], g_roi[:242], b_roi[:242]
    rg, rb, gb = rg_roi[:242], rb_roi[:242], gb_roi[:242]
    red = (rg >= 19) & (rb >= 9) & (r >= 40) & (gb <= 5)
    red[:92, 438:] = red[:74, :64] = red[190:, :113] = False
    result: list[Target] = []
    if int(np.count_nonzero(red)) < 2:
        return result, windup_ch
    # Each fill is a thin, flat run 10-40 px long at 360p. Reject the player mana strip and fire.
    rows = red & (r >= 54) & (rg >= 32)
    result.extend(_wounded_bars(rgb, rgb[:, :, 0], rows & (rg >= 72) & (rb >= 67), y_off=36, x_off=50))
    if int(np.count_nonzero(rows)) >= 10:
        for ry in np.flatnonzero(rows.sum(1) >= 10):
            y = int(ry) + 36
            edges = np.flatnonzero(np.diff(np.pad(rows[ry], 1)))
            for rx1, rx2 in edges.reshape(-1, 2):
                width = int(rx2 - rx1)
                if not 10 <= width <= 40 or float(rb[ry, rx1:rx2].mean()) < 26:
                    continue
                x1, x2 = int(rx1) + 50, int(rx2) + 50
                x = (x1 + x2) // 2
                if int(np.count_nonzero(red[max(0, ry - 4) : ry + 5, rx1:rx2])) > width * 4:
                    continue
                if boss_active:
                    # A thin minion bar is isolated vertically. Glowing timber
                    # makes several parallel red streaks above and below it.
                    top_b = red[max(0, ry - 7) : max(0, ry - 2), rx1:rx2]
                    bot_b = red[min(242, ry + 3) : min(242, ry + 8), rx1:rx2]
                    top_max = int(top_b.sum(axis=1).max()) if top_b.size else 0
                    bot_max = int(bot_b.sum(axis=1).max()) if bot_b.size else 0
                    if max(top_max, bot_max) >= 0.7 * width:
                        continue
                below = rgb[y + 1 : y + 6, x1:x2]
                if int(np.count_nonzero((below[:, :, 2].astype(np.int16) - below[:, :, 0]) > 48)) >= width:
                    continue
                xy = x / 640, (y + 27) / 360
                if _playfield(*xy) and not any(math.dist(t.xy, xy) < 0.020 for t in result):
                    result.append(Target(xy, "health bar", 0.92))
    if boss_active:
        # The permanent boss plate does not imply that the pointer is on
        # an enemy. The burning barricade has many red-orange edges. Require
        # the pink component of the hover outline before ranking clusters.
        red &= (r >= 75) & (b > 34) & (rg >= 48) & (b.astype(np.int16) - g >= 9)
    if named and int(np.count_nonzero(red)) >= 20:
        # A thin outline spans multiple scanlines. Blood spots, the life globe and text do not.
        # `red` is zero outside [36:278, 50:590], so a 45x31 box only has nonzero sums on [14:300, 35:605].
        rh, rw = red.shape
        red_pad = np.zeros((rh + 44, rw + 30), dtype=np.uint8)
        red_pad[22 : 22 + rh, 15 : 15 + rw] = red
        if cv2 is not None:
            sums = cv2.boxFilter(red_pad, cv2.CV_16S, (31, 45), normalize=False, borderType=cv2.BORDER_CONSTANT)
        else:
            sums = _box_sum(red_pad.view(bool), 22, 15)
        sums[:8] = 0
        for _ in range(3):
            ry, rx = np.unravel_index(sums.argmax(), sums.shape)
            if sums[ry, rx] < 20:
                break
            sums[max(0, ry - 27) : ry + 28, max(0, rx - 20) : rx + 21] = 0
            y, x = int(ry) + 14, int(rx) + 35
            y0_r, y1_r = max(0, ry - 22), min(rh + 44, ry + 23)
            x0_r, x1_r = max(0, rx - 15), min(rw + 30, rx + 16)
            yy, xx = np.nonzero(red_pad[y0_r:y1_r, x0_r:x1_r])
            if not 20 <= len(yy) <= 630 or np.ptp(yy) < 16 or np.ptp(xx) < 6:
                continue
            xy = float(x0_r + 35 + xx.mean()) / 640, float(y0_r + 14 + yy.mean()) / 360
            if _playfield(*xy) and not any(_distance(t.xy, xy, 1.78) < 0.055 for t in result):
                result.append(Target(xy, "target outline", 0.96))
    return result, windup_ch


_FFT_MOTION = (144, 216)


def _motion(
    gray: np.ndarray,
    prev: np.ndarray,
    *,
    cur_fft: np.ndarray | None = None,
    prev_fft: np.ndarray | None = None,
    gray_u8: np.ndarray | None = None,
    prev_u8: np.ndarray | None = None,
) -> tuple[Vec, tuple[Vec, ...]]:
    """Remove camera travel and find compact movement above local rain and lighting changes."""
    if cur_fft is not None and prev_fft is not None:
        (dx, dy), confidence = correlate_spectra(prev_fft, cur_fft, _FFT_MOTION)
    else:
        (dx, dy), confidence = phase_correlate_numpy(prev[16:148, 54:266], gray[16:148, 54:266])
    if confidence < 0.10 or math.hypot(dx, dy) > 48:
        return (0.0, 0.0), ()
    rdy, rdx = round(dy), round(dx)
    y0, y1 = max(14, 15 + rdy), min(148, 148 + rdy)
    x0, x1 = max(24, 25 + rdx), min(295, 294 + rdx)
    # Compare on the overlapping interior only. Clamping to the local min/max accommodates
    # subpixel scrolling without mistaking every high-contrast rock edge for movement.
    if (
        cv2 is not None
        and gray_u8 is not None
        and prev_u8 is not None
        and y1 > y0
        and x1 > x0
        and y0 - rdy >= 1
        and y1 - rdy <= prev_u8.shape[0] - 1
        and x0 - rdx >= 1
        and x1 - rdx <= prev_u8.shape[1] - 1
    ):
        src_p = prev_u8[y0 - rdy - 1 : y1 - rdy + 1, x0 - rdx - 1 : x1 - rdx + 1]
        g_sub = gray_u8[y0:y1, x0:x1]
        light_sub = cv2.subtract(g_sub, cv2.dilate(src_p, None)[1:-1, 1:-1]) > 6
        dark_sub = cv2.subtract(cv2.erode(src_p, None)[1:-1, 1:-1], g_sub) > 6
        mask = np.zeros(gray.shape, dtype=bool)
        mask[y0:y1, x0:x1] = light_sub | dark_sub
        light_gt6 = None
    else:
        old = np.roll(prev, (rdy, rdx), axis=(0, 1))
        if cv2 is not None:
            light = gray - cv2.dilate(old, None)
            dark = cv2.erode(old, None) - gray
        else:
            padded = np.pad(old, 1, mode="edge")
            shifts = [padded[y : y + 180, x : x + 320] for y in range(3) for x in range(3)]
            light = gray - np.maximum.reduce(shifts)
            dark = np.minimum.reduce(shifts) - gray
        light_gt6 = light > 6
        mask = light_gt6 | (dark > 6)
        mask[:y0] = mask[y1:] = False
        mask[:, :x0] = mask[:, x1:] = False
        light_sub = None
    mask[:65, 245:] = mask[:51, :54] = mask[115:, :80] = False
    mask[56:104, 145:175] = False
    shift = dx / 320, dy / 180
    if not 13 <= int(np.count_nonzero(mask)) < 1800:
        return shift, ()
    if cv2 is not None:
        u1 = mask.view(np.uint8)
        peaks = cv2.boxFilter(u1, cv2.CV_16S, (13, 19), normalize=False, borderType=cv2.BORDER_CONSTANT)
        peaks *= 5
        peaks -= cv2.boxFilter(u1, cv2.CV_16S, (25, 37), normalize=False, borderType=cv2.BORDER_CONSTANT)
    else:
        peaks = _box_sum(mask, 9, 6)
        peaks = 5 * peaks - _box_sum(mask, 18, 12)
    candidates = []
    for _ in range(5):
        y, x = np.unravel_index(peaks.argmax(), peaks.shape)
        if peaks[y, x] < 88:
            break
        peaks[max(0, y - 16) : y + 17, max(0, x - 12) : x + 13] = 0
        xy = float(x) / 320, float(y) / 180
        if not _playfield(*xy) or not 0.105 < _distance(xy, (0.50, 0.45), 1.78) < 0.48:
            continue
        # A passing body hides some ground and uncovers other ground. Reflections on
        # wet rock often only brighten or only dim, even after camera compensation.
        region = np.s_[y - 9 : y + 10, x - 6 : x + 7]
        active = mask[region]
        if light_sub is not None:
            ry0 = max(y - 9, y0)
            ry1 = min(y + 10, y1)
            rx0 = max(x - 6, x0)
            rx1 = min(x + 7, x1)
            if ry1 > ry0 and rx1 > rx0:
                bright = int(
                    np.count_nonzero(
                        mask[ry0:ry1, rx0:rx1] & light_sub[ry0 - y0 : ry1 - y0, rx0 - x0 : rx1 - x0]
                    )
                )
            else:
                bright = 0
        else:
            bright = int(np.count_nonzero(active & light_gt6[region]))
        if min(bright, int(np.count_nonzero(active)) - bright) >= 2:
            candidates.append(xy)
    return shift, tuple(candidates)


def _downsample_for_observe(
    frame: Image.Image | np.ndarray, a: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Produce `(rgb_640x360_u8, gray_320x180_i16, gray_320x180_u8)` with OpenCV fast path and PIL fallback."""
    h, w = a.shape[:2]
    if cv2 is not None and a.dtype == np.uint8 and (w, h) in ((1280, 720), (640, 360)):
        rgb = a[:, :, :3]
        if (w, h) == (1280, 720):
            rgb640 = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        else:
            rgb640 = rgb
        gray_u8 = cv2.resize(cv2.cvtColor(rgb640, cv2.COLOR_RGB2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        return rgb640, gray_u8.astype(np.int16), gray_u8

    image = frame if isinstance(frame, Image.Image) and frame.mode == "RGB" else Image.fromarray(a[:, :, :3])
    if image.size == (1280, 720):
        image = image.reduce(2)
    elif image.size != (640, 360):
        image = image.resize((640, 360), Image.Resampling.BILINEAR)
    gray_u8 = np.asarray(image.convert("L").reduce(2), dtype=np.uint8)
    return np.asarray(image), gray_u8.astype(np.int16), gray_u8


def _experience(frame: np.ndarray) -> float | None:
    """Read the starter HUD's narrow gold experience bar along the bottom edge."""
    h, w = frame.shape[:2]
    half = round(h * 0.355)
    if h < 500 or half >= w // 2:
        return None
    left = w // 2 - half
    strip = frame[h - round(h * 7 / 720) : h - round(h * 4 / 720), left : left + 2 * half, :3]
    r, g, b = strip.astype(np.int16).transpose(2, 0, 1)
    gold = ((r > 115) & (r > g + 7) & (g > b + 8) & (r > b + 31)).any(axis=0)
    # The fill starts at the left cap, with small gaps at segment boundaries.
    # Reject floating glints and other HUD layouts.
    filled = np.flatnonzero(gold)
    if filled.size < 6 or filled[0] > 4 or filled.size < 0.78 * (1 + filled[-1]):
        return None
    return float((filled[-1] + 1) / gold.size)


def observe(
    frame: Image.Image | np.ndarray,
    boxes: list[dict[str, Any]] | None,
    now: float,
    previous: Encounter | None,
    *,
    boss_active: bool = False,
) -> Encounter | None:
    """Associate silhouettes across distinct frames after removing camera travel."""
    a = np.asarray(frame)
    if a.ndim != 3 or a.shape[2] < 3 or min(a.shape[:2]) < 160:
        return None
    aspect = a.shape[1] / a.shape[0]
    rgb, gray, gray_u8 = _downsample_for_observe(frame, a)
    # The next tick reuses the spectrum for this exact grayscale image.
    gray.setflags(write=False)
    candidates, windup_ch = _red_targets(rgb, boss_active=boss_active)
    visible = tuple(candidates)
    hero = (0.5, 0.45)
    if previous and not 0.035 <= now - previous.time <= 0.40:
        previous = None
    # On checkpoint activation the Monk glows bright red for a fraction of
    # a second. Model results arrive slightly later than the source frame.
    # Ignore body-overlapping proposals during that pulse. A separate monster
    # nameplate or health bar can still confirm an actual close opponent.
    hero_glow_until = previous.hero_glow_until if previous else -math.inf
    if not visible:
        red, green, blue = rgb[130:185, 305:334].astype(np.int16).transpose(2, 0, 1)
        glow = (red > 90) & (red - green > 42) & (red - blue > 9) & (blue > 40)
        if np.count_nonzero(glow) >= 115:
            hero_glow_until = now + 0.30
    experience = _experience(a)
    last_kill = previous.last_kill if previous else -math.inf
    cur_motion_fft = unit_spectrum(
        gray_u8[16:148, 54:266] if gray_u8 is not None else gray[16:148, 54:266], _FFT_MOTION
    )
    if previous:
        mc = previous._motion_cache
        if mc is not None and mc[0] is previous.gray:
            prev_mfft, prev_u8 = mc[1], mc[2]
        else:
            prev_mfft = (
                unit_spectrum(previous.gray[16:148, 54:266], _FFT_MOTION)
                if previous.gray.shape == (180, 320)
                else None
            )
            prev_u8 = None
        shift, motion = _motion(
            gray,
            previous.gray,
            cur_fft=cur_motion_fft,
            prev_fft=prev_mfft,
            gray_u8=gray_u8,
            prev_u8=prev_u8,
        )
    else:
        shift, motion = (0.0, 0.0), ()
    fallen = previous.fallen if previous else None
    if (
        previous
        and previous.target
        and experience is not None
        and previous.experience is not None
        and (experience - previous.experience > 0.006 or (previous.experience > 0.90 and experience < 0.15))
        and _distance(previous.target.xy, hero, aspect) < 0.22
    ):
        last_kill = now
        fallen = previous.target.xy
    if fallen is not None:
        fallen = fallen[0] + shift[0], fallen[1] + shift[1]
        if now - last_kill > 3.5 or not _playfield(*fallen):
            fallen = None
    recovering = now - last_kill < 2.75
    history = previous.history if previous else SceneHistory()
    history = history.step(
        gray, now, shift, aspect, fallen if last_kill == now else None, tuple(cue.xy for cue in visible)
    )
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
    proposals = []
    probes = []
    for box in boxes or []:
        if not isinstance(box, dict) or type(box.get("class_id")) is not int or box["class_id"] != 1:
            continue
        xy = _number(box.get("cx")), _number(box.get("cy"))
        score = _number(box.get("score"))
        overlapping = boss_active and score >= 0.55 and _number(box.get("h")) >= 0.17
        distance = _distance(xy, hero, aspect)
        if not _playfield(*xy) or distance < (0.015 if overlapping else 0.035):
            continue
        if now < hero_glow_until and abs(xy[0] - 0.50) < 0.018 and abs(xy[1] - 0.45) < 0.070:
            continue
        proposals.append((xy, score, distance))
        if (
            not boss_active
            and score >= 0.32
            and 0.105 <= distance <= 0.52
            and (distance <= 0.42 or history.stationary(xy, aspect))
        ):
            probes.append((score, distance, xy))
    history = history.inspect_approach(probes, aspect, motion)

    def unoccupied_kill(xy: Vec) -> bool:
        if fallen and _distance(xy, fallen, aspect) < 0.094:
            return not any(_distance(xy, cue.xy, aspect) < 0.075 for cue in visible)
        return history.grave_age(xy, aspect, 0.094) < 3.5

    # A large dying minion can outrank the actual boss. Filter before ranking,
    # even for earlier kills. A live bar or outline reopens the spot.
    def exclude_body(xy: Vec) -> bool:
        # Within reach, also check the surrounding death animation before
        # selecting a body. Farther out only an overlapping grave bars
        # pursuit. An adjacent stationary boss can still be approached.
        radius = 0.18 if _distance(xy, hero, aspect) <= _MILLER_REACH else 0.095
        return unoccupied_kill(xy) or (
            history.grave_age(xy, aspect, radius) < 6.0 and history.rigid(xy, aspect, stale=False)
        )

    body = (
        locate_miller(boxes, previous.miller_xy if previous else None, exclude=exclude_body)
        if boss_active
        else None
    )
    nearby = []
    for xy, score, distance in proposals:
        # A kill leaves a bright, enemy-shaped corpse. A visible bar or outline
        # on the next target still wins immediately during the short cooldown.
        # The Monk's own animation often moves beside a weak proposal.
        # Inside melee range, require motion through the center of a faint box.
        tight = score < 0.25 and distance < 0.19
        moving = any(_distance(xy, p, aspect) < (0.035 if tight else 0.06) for p in motion)
        if unoccupied_kill(xy) or (xy != body and fallen and _distance(xy, fallen, aspect) < 0.094):
            # The death animation moves and can produce a very strong box.
            # Reacquire here only from a live outline or health bar.
            continue
        if recovering and score < 0.72 and (not moving or distance < 0.19):
            continue
        if score >= 0.14 and distance <= 0.30 and len(nearby) < 16:
            nearby.append(xy)
        # Passing behind a tall prop can produce both motion and a weak
        # detection on the same scan. Inspect it first. Only a second
        # sighting at the camera-adjusted location can start melee.
        if not boss_active and 0.14 <= score < 0.56 and moving and distance <= 0.163:
            old_xy = xy[0] - shift[0], xy[1] - shift[1]
            moving = bool(
                previous
                and now - previous.time <= 0.24
                and (
                    any(_distance(old_xy, p, aspect) < 0.085 for p in previous.nearby_boxes)
                    or any(_distance(old_xy, t.xy, aspect) < 0.085 for t in previous.visible)
                )
            )
        # In the Miller arena, a distant stationary shape may be a sentry
        # behind the barricade. Keep it available to hover, but require
        # stronger evidence to break pursuit or walk towards it.
        distant = boss_active and distance > 0.25
        if not boss_active and history.stationary(xy, aspect):
            # A corpse alongside the path can lure the player back and forth
            # at the edge of melee range. Keep hovering, but don't pursue it.
            candidates.append(Target(xy, "FOLO proposal", score))
        elif score >= (0.68 if distant else 0.56) or (score >= 0.14 and moving):
            candidates.append(Target(xy, "FOLO", min(0.93, score + 0.20)))
        elif score >= 0.32 and not recovering:
            # Looking at a proposal can reveal an outline. It cannot authorize a strike.
            candidates.append(Target(xy, "FOLO proposal", score))

    # Hovered proposals have already had a chance to expose a live cue.
    probe = (
        tracked
        if not boss_active
        and previous
        and previous.target
        and previous.target.source == "FOLO proposal"
        and 0.10 <= now - previous.seen <= 0.24
        else None
    )

    def is_rigid(xy: Vec, *, stale: bool = False) -> bool:
        inspected = probe is not None and _distance(probe, xy, aspect) < 0.045
        return history.rigid(xy, aspect, stale=stale, inspected=inspected)

    # Remove rigid detections from the pack before ranking. A stale lock on
    # the body must not displace another enemy or authorize a crowd skill.
    rejected_boxes: list[Vec] = []

    def rejected_here(xy: Vec) -> bool:
        return any(_distance(xy, p, aspect) < 0.04 for p in rejected_boxes)

    def near_kill(xy: Vec) -> bool:
        # Even during recovery a distant, unrelated enemy can be idle.
        return xy != body and (
            (recovering and not boss_active and _distance(xy, hero, aspect) <= 0.19)
            or history.grave_age(xy, aspect, 0.18) < 6.0
        )

    candidates = [t for t in candidates if _distance(t.xy, hero, aspect) <= 0.52]
    if history.kills:
        for candidate in candidates:
            xy = candidate.xy
            if candidate.source == "FOLO" and near_kill(xy) and not rejected_here(xy) and is_rigid(xy):
                rejected_boxes.append(xy)
                history = history.inspected(xy)

    if rejected_boxes:
        for i, candidate in enumerate(candidates):
            if candidate.source == "FOLO" and candidate.xy != body and rejected_here(candidate.xy):
                candidates[i] = Target(candidate.xy, "FOLO proposal", min(candidate.score, 0.72))

    def priority(target: Target) -> float:
        distance = _distance(target.xy, hero, aspect)
        locked = tracked is not None and _distance(target.xy, tracked, aspect) < 0.085
        # Stay on a visible, wounded enemy through a crowded swing instead
        # of stepping back and forth between bounding boxes. Another enemy
        # already at arm's length still beats a distant lock.
        wounded = target.source == "health bar" and distance <= 0.185
        # Prefer the Miller when already in reach. Never chase him through
        # a closer pack, or switch from a reliable outline to a weak box.
        boss = body is not None and distance <= _MILLER_REACH and _distance(target.xy, body, aspect) <= 0.095
        bonus = 0.13 if boss and target.source in ("health bar", "target outline") else 0.0
        return distance - 0.34 * target.score - (0.155 if locked else 0) - (0.055 if wounded else 0) - bonus

    confirmed = [t for t in candidates if t.source not in ("approaching motion", "FOLO proposal")]
    target = min(confirmed or candidates, key=priority, default=None)
    seen = now
    if (
        previous
        and previous.target
        and tracked
        and previous.seen > last_kill
        and now - previous.seen < 0.24
        and _playfield(*tracked)
    ):
        brief_flash = (
            previous.target.source in ("health bar", "target outline")
            and now - previous.seen < 0.17
            and _distance(tracked, hero, aspect) <= 0.155
            and target is not None
            and target.source == "FOLO"
            and _distance(tracked, target.xy, aspect) > 0.11
        )
        rejected = previous.target.source == "FOLO" and (
            rejected_here(tracked) or (not boss_active and history.stationary(tracked, aspect))
        )
        if not rejected and (not confirmed or brief_flash):
            target = Target(tracked, previous.target.source, previous.target.score)
            seen = previous.seen
    prior_charge = previous.windup if previous and now - previous.time <= 0.23 else None
    # The Miller summons Drowned. The flaring torches in his arena
    # resemble a charging crab and would consume the next dodge.
    windup = None if boss_active else scan_windup(rgb, now, prior_charge, shift, channels=windup_ch)
    thunder_frames = min(2, 1 + (previous.thunder_frames if previous else 0)) if thunder_equipped(a) else 0
    pack = tuple(t for t in confirmed if t.source != "FOLO" or t.score >= 0.58)
    rigid = bool(
        target
        and target.source == "FOLO"
        and _distance(target.xy, hero, aspect) <= 0.19
        # Current post-kill candidates already passed the check before ranking.
        and (seen < now or not history.kills or not near_kill(target.xy))
        and is_rigid(target.xy, stale=seen < now)
    )
    if target and seen == now and not boss_active:
        # Refresh a rejected patch only while the pixels still move with the
        # ground. Repeated detections alone cannot extend the timeout.
        recheck = (
            target.source == "FOLO proposal"
            and history.stationary(target.xy, aspect)
            and history.rigid(target.xy, aspect, stale=False)
        )
        if rigid or recheck:
            history = history.inspected(target.xy)
    if (
        not boss_active
        and target
        and target.source == "FOLO"
        and not rigid
        and _distance(target.xy, hero, aspect) <= _MILLER_REACH
    ):
        # An extrapolated position cannot overturn an earlier rejection. A new
        # detection, bar or outline can. This check does not affect pursuit.
        rigid = bool(previous and previous.rigid and seen < now) or history.static_contact(target.xy, aspect)
    flask = life_flask_fill(a)
    foot = checkpoint_foot(rgb) if flask is not None and flask < 0.10 else None
    return Encounter(
        now,
        gray,
        motion,
        target,
        seen,
        aspect,
        visible,
        experience,
        last_kill,
        fallen,
        flask,
        windup,
        thunder_frames,
        pack,
        miller_flash(rgb) if boss_active else None,
        history,
        rigid,
        hero_glow_until,
        boss_active,
        boss_active and dodge_prompt(a),
        body,
        foot,
        (gray, cur_motion_fft, gray_u8),
        tuple(nearby),
        None if boss_active else scan_quills(rgb, now, previous.quills if previous else None, shift),
    )


def arena_reposition(route: MapRoute) -> Vec:
    """Leave a pinched corner while the boss is out of sight, then wait on open ground."""
    free = route.clearance
    if sum(n <= 3 for n in free) < 2 or max(free) < 6:
        return 0.0, 0.0
    # Favor lanes with room on both sides. A long narrow passage can lead
    # back to the entrance, away from the fight.
    lanes = (j for j, length in enumerate(free) if length >= 6)
    i = max(lanes, key=lambda j: min(12, free[j]) + min(7, free[j - 1], free[(j + 1) % 8]))
    return math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)


def melee_command(
    encounter: Encounter | None, now: float, hero: Vec, route: MapRoute | None, striking: bool = False
) -> tuple[Target, float, float, bool] | None:
    """Walk into range, stop and swing. Do not pursue a fading track or push into a wall."""
    if encounter is None or encounter.target is None or now - encounter.seen > 0.25:
        return None
    t = encounter.target
    dx = (t.xy[0] - hero[0]) * encounter.aspect
    dy = t.xy[1] - hero[1]
    distance = math.hypot(dx, dy)
    if t.source in ("approaching motion", "FOLO proposal") or distance > 0.52:
        return None
    in_reach = 0.163 if striking else 0.145
    if encounter.on_miller(t) and encounter.time == encounter.seen:
        in_reach = _MILLER_REACH
        if route and encounter.miller_xy and distance <= in_reach and not encounter.rigid:
            # A fresh body can support a moving strike. Aim below the
            # bounding-box center to allow for the club overhead.
            if t.source == "FOLO":
                t = Target((t.xy[0], t.xy[1] + 0.018), t.source, t.score)
            sx, sy = circle(encounter.miller_xy, hero, encounter.aspect, route)
            return t, sx, sy, True
    if distance <= in_reach:
        if encounter.rigid and t.source == "FOLO":
            return None
        return t, 0.0, 0.0, True
    # A single model box can land on shoreline clutter. Avoid turning over 120°
    # away from the route for a distant box, including its short tracked tail.
    # Still respond to nearby enemies and to bars or outlines in any direction.
    if t.source == "FOLO" and not encounter.boss_active and distance > 0.25 and route and route.heading:
        hx, hy = route.heading
        if dx * hx + dy * hy < -0.5 * distance:
            return None
    if encounter.seen < encounter.time:
        return t, 0.0, 0.0, False
    if route and clearance_in(route, (dx, dy)) < 2:
        return None
    return t, dx, dy, False
