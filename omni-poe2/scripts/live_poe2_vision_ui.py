#!/usr/bin/env python3
"""Pure screen-pixel Path of Exile 2 UI, minimap frontier, doorway, loot & death scanner.

STRICT BOUNDARIES:
- Reads ONLY RGB screen pixels (zero game memory reading, zero DLL injection, zero hooking).
- Runs in < 0.5 ms CPU per frame using pure NumPy + Pillow (optional OCR hook if installed).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class UiWorldTarget:
    """Normalized screen-space interactable target detected from pixels."""

    kind: str  # "exit", "waypoint", "npc", "loot_high", "resurrect"
    cx: float
    cy: float
    confidence: float
    label: str = ""


@dataclass(frozen=True)
class MinimapAnalysis:
    """Walkable-frontier and icon-direction vectors extracted from PoE2's top-right corner minimap."""

    visible: bool = False
    frontier_dx: float = 0.0
    frontier_dy: float = 0.0
    frontier_conf: float = 0.0
    exit_dx: float = 0.0
    exit_dy: float = 0.0
    has_exit_marker: bool = False
    waypoint_dx: float = 0.0
    waypoint_dy: float = 0.0
    has_waypoint_marker: bool = False
    quest_dx: float = 0.0
    quest_dy: float = 0.0
    has_quest_marker: bool = False


@dataclass(frozen=True)
class UiFrameScan:
    """Complete low-Hz screen-pixel scan consumed by `CampaignMacroBrain`."""

    death_screen: bool = False
    resurrect_pos: tuple[float, float] = (0.50, 0.62)
    menu_open: bool = False
    dialog_open: bool = False
    zone_ocr: str | None = None
    minimap: MinimapAnalysis = field(default_factory=MinimapAnalysis)
    targets: list[UiWorldTarget] = field(default_factory=list)


_SECTOR_DIRS: tuple[tuple[float, float], ...] = tuple(
    (math.cos(i * math.pi / 4.0), math.sin(i * math.pi / 4.0)) for i in range(8)
)


def _norm_vec(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if not math.isfinite(n) or n < 1e-6:
        return 0.0, 0.0
    return dx / n, dy / n


def _ensure_rgb(frame_pil_or_rgb: Image.Image | np.ndarray) -> np.ndarray | None:
    """Validate and convert PIL/ndarray input to a 3-channel uint8 RGB array (slicing alpha if RGBA)."""
    if isinstance(frame_pil_or_rgb, Image.Image):
        frame = frame_pil_or_rgb
        arr = np.asarray(frame if frame.mode == "RGB" else frame.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(frame_pil_or_rgb)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return None
        if arr.dtype != np.uint8:
            arr = np.asarray(arr, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    return arr[:, :, :3]


def _downsample_rgb(raw_rgb: np.ndarray, target_w: int = 320, target_h: int = 180) -> np.ndarray:
    sh = max(1, raw_rgb.shape[0] // target_h)
    sw = max(1, raw_rgb.shape[1] // target_w)
    return raw_rgb[::sh, ::sw]


def _u8_sub_gt(a: np.ndarray, b: np.ndarray, thresh: int) -> np.ndarray:
    """Return `(a.astype(int16) - b.astype(int16)) > thresh` for uint8 arrays."""
    if a.dtype == np.uint8 and b.dtype == np.uint8 and 0 <= thresh <= 254:
        t = np.uint8(thresh)
        return (a > t) & ((a - t) > b)
    return (a.astype(np.int16) - b) > thresh


def _u8_sub_ge(a: np.ndarray, b: np.ndarray, thresh: int) -> np.ndarray:
    """Return `(a.astype(int16) - b.astype(int16)) >= thresh` for uint8 arrays."""
    if a.dtype == np.uint8 and b.dtype == np.uint8 and 0 <= thresh <= 255:
        t = np.uint8(thresh)
        return (a >= t) & ((a - t) >= b)
    return (a.astype(np.int16) - b) >= thresh


def _channel_sum(patch: np.ndarray) -> np.ndarray:
    """Compute `r + g + b` as int16 on an `(H, W, 3)` uint8 crop."""
    s = patch[:, :, 0].astype(np.int16)
    s += patch[:, :, 1]
    s += patch[:, :, 2]
    return s


def _channel_sat(patch: np.ndarray) -> np.ndarray:
    """Compute `max(r, g, b) - min(r, g, b)` as uint8 on an `(H, W, 3)` uint8 crop."""
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    hi = np.maximum(np.maximum(r, g), b)
    lo = np.minimum(np.minimum(r, g), b)
    hi -= lo
    return hi


def detect_death_screen(rgb: np.ndarray) -> tuple[bool, tuple[float, float]]:
    """Detect PoE2's dark desaturated death overlay + crimson banner & Resurrect button.

    Check two layouts separately so a detected banner always selects its own button.
    """
    arr = _ensure_rgb(rgb)
    if arr is None:
        return False, (0.50, 0.62)
    h, w = arr.shape[:2]
    if h < 90 or w < 160:
        return False, (0.50, 0.62)

    # The Riverbank layout shows thin red lettering near 68% of the screen,
    # with a separate gold checkpoint label and empty left orb. Requiring all
    # three avoids treating red spell effects or an empty flask as a button.
    p1 = arr[round(0.66 * h):round(0.702 * h), round(0.416 * w):round(0.584 * w)]
    tr, tg, tb = p1[:, :, 0], p1[:, :, 1], p1[:, :, 2]
    # Exact uint8 equivalents: r/255 > 0.38 <-> r >= 97, (r-g)/255 > 0.23 <-> r-g >= 59, (r-b)/255 > 0.20 <-> r-b >= 52.
    letters = (tr >= 97) & _u8_sub_ge(tr, tg, 59) & _u8_sub_ge(tr, tb, 52)
    l_frac = float(np.count_nonzero(letters)) / max(1, letters.size)
    if 0.04 <= l_frac <= 0.35 and float(np.count_nonzero(letters.any(axis=0))) / max(1, letters.shape[1]) >= 0.28:
        p2 = arr[round(0.732 * h):round(0.757 * h), round(0.445 * w):round(0.58 * w)]
        qr, qg, qb = p2[:, :, 0], p2[:, :, 1], p2[:, :, 2]
        gold = (qr >= 125) & (qg >= 103) & _u8_sub_ge(qr, qb, 13)
        g_frac = float(np.count_nonzero(gold)) / max(1, gold.size)
        if 0.025 <= g_frac <= 0.42 and float(np.count_nonzero(gold.any(axis=0))) / max(1, gold.shape[1]) >= 0.14:
            if float(tr.mean()) < 76.5:
                p3 = arr[round(0.865 * h):round(0.94 * h), round(0.044 * w):round(0.068 * w)]
                life_frac = float(np.count_nonzero(_u8_sub_ge(p3[:, :, 0], p3[:, :, 2], 31))) / max(1, p3.shape[0] * p3.shape[1])
                if life_frac < 0.08:
                    return True, (0.512, 0.744)

    # Alternate layout with the death banner across the center-upper third.
    by0, by1 = int(h * 0.30), int(h * 0.48)
    bx0, bx1 = int(w * 0.30), int(w * 0.70)
    bp = arr[by0:by1, bx0:bx1]
    br = bp[:, :, 0]
    bright_r = br >= 141  # br / 255 > 0.55
    min_banner_px = 0.035 * br.size
    if np.count_nonzero(bright_r) < min_banner_px:
        return False, (0.50, 0.62)
    br10 = br.astype(np.int16) * 10
    # br/255 > bg/255 * 1.9 + 0.12  <=>  10 * br > 19 * bg + 306  <=>  10 * br >= 19 * bg + 307
    red_banner = bright_r & (br10 >= bp[:, :, 1].astype(np.int16) * 19 + 307) & (br10 >= bp[:, :, 2].astype(np.int16) * 19 + 307)
    if np.count_nonzero(red_banner) < min_banner_px:
        return False, (0.50, 0.62)
    # A compact crimson boss telegraph can cover the same area as the
    # lettering at low resolution. A banner spans multiple words, and a
    # live red orb contradicts a checkpoint prompt on either layout.
    if np.count_nonzero(red_banner.any(axis=0)) < 0.40 * br.shape[1]:
        return False, (0.50, 0.62)
    orb = arr[round(0.865*h):round(0.94*h), round(0.044*w):round(0.068*w)]
    if _u8_sub_ge(orb[:, :, 0], orb[:, :, 2], 31).mean() >= 0.08:
        return False, (0.50, 0.62)

    # Outer frame saturation check (death screen heavily desaturates/dims the game world).
    top_l = arr[int(h * 0.08):int(h * 0.26), int(w * 0.06):int(w * 0.28)]
    sat = float(_channel_sat(top_l).mean()) / 255.0
    if sat > 0.16:
        return False, (0.50, 0.62)
    lum = float(top_l.mean()) / 255.0
    if lum > 0.24:
        return False, (0.50, 0.62)

    # Button region around center-lower (x in [0.38..0.62], y in [0.56..0.68]) has framed UI contrast.
    btn = arr[int(h * 0.56):int(h * 0.68), int(w * 0.38):int(w * 0.62)]
    btn_bright = float(np.count_nonzero(_channel_sum(btn) >= 230)) / max(1, btn.shape[0] * btn.shape[1])
    return (0.02 <= btn_bright <= 0.65), (0.50, 0.62)


def checkpoint_map_open(rgb: np.ndarray) -> bool:
    """Recognize the checkpoint travel overlay, which leaves both orbs visible."""
    h, w = rgb.shape[:2]
    # Short-circuit on the header's red channel before scanning any other region.
    plate = rgb[int(0.012 * h):int(0.042 * h), int(0.448 * w):int(0.552 * w)]
    r, g, b = plate[:, :, 0], plate[:, :, 1], plate[:, :, 2]
    if np.count_nonzero(r > 126) < r.size * 0.32:
        return False
    gold = (r > 126) & (g > 92) & _u8_sub_gt(r, b, 38)
    if np.count_nonzero(gold) < r.size * 0.32:
        return False
    # The boss bar and arrival banners do not have a red close button.
    close = rgb[int(0.013 * h):int(0.044 * h), int(0.624 * w):int(0.643 * w)]
    cr, cg, cb = close[:, :, 0], close[:, :, 1], close[:, :, 2]
    # Chroma subsampling spreads a small button into a dimmer red patch.
    red = (cr > 54) & _u8_sub_gt(cr, cg, 19) & _u8_sub_gt(cr, cb, 19)
    if np.count_nonzero(red) < max(1, 0.035 * red.size):
        return False
    # A nearly full boss bar can span the button region below a gold crown.
    # The actual close button sits apart from the gold title on a dark panel.
    gap = rgb[int(0.013 * h):int(0.044 * h), int(0.568 * w):int(0.612 * w)]
    gr, gg, gb = gap[:, :, 0], gap[:, :, 1], gap[:, :, 2]
    strip = (gr > 65) & _u8_sub_gt(gr, gg, 35) & _u8_sub_gt(gr, gb, 35)
    return not np.any(np.count_nonzero(strip, axis=1) > 0.75 * strip.shape[1])


def detect_menu_or_dialog(rgb: np.ndarray) -> tuple[bool, bool]:
    """Detect whether a full-side UI panel (Inventory/Passive Tree) or NPC dialog box is open."""
    arr = _ensure_rgb(rgb)
    if arr is None:
        return False, False
    h, w = arr.shape[:2]
    if h < 90 or w < 160:
        return False, False

    if checkpoint_map_open(arr):
        return True, False

    # Right-half solid dark inventory panel check (uniform low-variance slate panel across x in [0.58..0.96]).
    rp = arr[int(h * 0.18):int(h * 0.78), int(w * 0.58):int(w * 0.96)]
    r_sum = _channel_sum(rp)
    n_rp = max(1, r_sum.size)
    r_std = float(r_sum.std(dtype=np.float32)) / 765.0

    # The blue-tinted beach is often as dark as an inventory. Preserve uniform slate detection
    # and also look for the warm, framed header over the real, high-contrast inventory grid.
    cool = float(np.count_nonzero(_u8_sub_gt(rp[:, :, 2], rp[:, :, 0], 6))) / n_rp
    menu_open = False
    if r_std <= 0.055:
        if cool < 0.72 or r_std < 0.018:
            lum_ok = (r_sum >= 31) & (r_sum <= 137)
            if np.count_nonzero(lum_ok) >= 0.82 * n_rp:
                r_sat = _channel_sat(rp)
                menu_open = (float(np.count_nonzero(lum_ok & (r_sat <= 20))) / n_rp) >= 0.82
    elif cool < 0.60:
        if (float(np.count_nonzero(r_sum <= 84)) / n_rp) > 0.20:
            header = arr[:max(1, int(h * 0.09)), int(w * 0.68):]
            n_hdr = max(1, header.shape[0] * header.shape[1])
            warm_header = float(np.count_nonzero(_u8_sub_gt(header[:, :, 0], header[:, :, 2], 15))) / n_hdr
            menu_open = warm_header > 0.035

    # A centered stack of dark buttons separated by repeated horizontal gold rules
    # is the pause menu. The blue scenery to either side remains visible.
    if not menu_open:
        pane = arr[int(0.23 * h):int(0.60 * h), int(0.427 * w):int(0.57 * w)]
        pr, pg, pb = pane[:, :, 0], pane[:, :, 1], pane[:, :, 2]
        n_pane = max(1, pr.size)
        if (float(np.count_nonzero(pr > pb)) / n_pane) > 0.82 and float(pr.mean()) < 102.0:
            gold_rows = (_u8_sub_gt(pr, pb, 16) & (pr > 47) & _u8_sub_gt(pg, pb, 6)).mean(axis=1)
            bands = gold_rows > 0.74
            if int(np.count_nonzero(bands[1:] & ~bands[:-1])) >= 4:
                menu_open = True

    if menu_open:
        return True, False

    # NPC dialog box: wide dark framed parchment/slate strip in lower-center above skill bar.
    dp = arr[int(h * 0.62):int(h * 0.82), int(w * 0.24):int(w * 0.76)]
    d_sum = _channel_sum(dp)
    n_dp = max(1, d_sum.size)
    d_lum_ok = (d_sum >= 23) & (d_sum <= 122)
    if np.count_nonzero(d_lum_ok) < 0.72 * n_dp:
        return False, False
    d_sat = _channel_sat(dp)
    if (float(np.count_nonzero(d_lum_ok & (d_sat <= 17))) / n_dp) < 0.72:
        return False, False
    # Crisp bright text pixels inside dialog strip.
    dialog_txt = float(np.count_nonzero((d_sum >= 421) & (d_sat <= 56))) / n_dp
    return False, (0.015 <= dialog_txt <= 0.22)


@functools.lru_cache(maxsize=8)
def _minimap_geom(
    mh: int, mw: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cy, cx = mh * 0.5, mw * 0.5
    yy, xx = np.mgrid[0:mh, 0:mw]
    dx_grid = (xx - cx) / max(1.0, mw * 0.5)
    dy_grid = (yy - cy) / max(1.0, mh * 0.5)
    rad = np.hypot(dx_grid, dy_grid)
    in_ring = (rad >= 0.14) & (rad <= 0.92)
    near_ring = (rad >= 0.14) & (rad <= 0.50)
    far_ring = (rad > 0.48) & (rad <= 0.92)
    inv_rad = 1.0 / np.maximum(rad, 1e-4)
    near_mat = np.zeros((8, mh * mw), dtype=np.float64)
    far_mat = np.zeros((8, mh * mw), dtype=np.float64)
    near_cnt = np.zeros(8, dtype=np.int32)
    far_cnt = np.zeros(8, dtype=np.int32)
    for i, (sx, sy) in enumerate(_SECTOR_DIRS):
        cone = ((dx_grid * sx + dy_grid * sy) * inv_rad) >= 0.72
        nc = (cone & near_ring).ravel()
        fc = (cone & far_ring).ravel()
        nc_sum = int(np.count_nonzero(nc))
        fc_sum = int(np.count_nonzero(fc))
        near_cnt[i] = nc_sum
        far_cnt[i] = fc_sum
        if nc_sum > 0:
            near_mat[i] = nc.astype(np.float64) / nc_sum
        if fc_sum > 0:
            far_mat[i] = fc.astype(np.float64) / fc_sum
    return dx_grid, dy_grid, in_ring, near_mat, far_mat, near_cnt, far_cnt


def analyze_minimap(
    rgb: np.ndarray,
    *,
    explore_bias: tuple[float, float] = (0.7, -0.7),
    avoid_dir: tuple[float, float] | None = None,
) -> MinimapAnalysis:
    """Analyze PoE2's top-right corner minimap (`x=[0.80..0.99], y=[0.04..0.28]`).

    Extracts:
    - Distinct minimap markers: orange/gold zone doorway, cyan/blue waypoint/portal, yellow quest `!`.
    - 8-sector angular frontier direction favoring explored walkable corridors adjacent to dark fog-of-war
      while steering away from bright wall outlines and optional `avoid_dir` (recent backtrack/stuck heading).
    """
    arr = _ensure_rgb(rgb)
    if arr is None:
        return MinimapAnalysis()
    h, w = arr.shape[:2]
    if h < 120 or w < 200:
        return MinimapAnalysis()

    y0, y1 = int(h * 0.04), int(h * 0.28)
    x0, x1 = int(w * 0.80), int(w * 0.99)
    crop = arr[y0:y1, x0:x1]
    mh, mw = crop.shape[:2]
    if mh < 24 or mw < 24:
        return MinimapAnalysis()

    r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    # Exact scaled luminance: 299*r + 587*g + 114*b = 255000 * lum
    lum_i = r.astype(np.int32) * 299 + g.astype(np.int32) * 587 + b.astype(np.int32) * 114
    sat_u = _channel_sat(crop)

    # PoE2 minimap walls render as crisp blue-grey / pale-white thin lines over dark translucent background.
    wall_mask = (lum_i >= 91800) & (lum_i <= 234600) & (sat_u <= 76)
    wall_frac = float(np.count_nonzero(wall_mask)) / max(1, wall_mask.size)
    visible = 0.008 <= wall_frac <= 0.45

    dx_grid, dy_grid, in_ring, near_mat, far_mat, near_cnt, far_cnt = _minimap_geom(mh, mw)
    max_px = int(mh * mw * 0.12)

    def _marker_vec(mask: np.ndarray, min_px: int = 4) -> tuple[bool, float, float]:
        m = mask & in_ring
        cnt = int(np.count_nonzero(m))
        if cnt < min_px or cnt > max_px:
            return False, 0.0, 0.0
        vx = float(dx_grid[m].mean())
        vy = float(dy_grid[m].mean())
        nx, ny = _norm_vec(vx, vy)
        return (math.hypot(nx, ny) > 0.5), nx, ny

    rb_diff = r.astype(np.int16) - b
    # Warm orange/amber doorway / zone exit icon on minimap.
    orange_mask = (r >= 184) & (g >= 87) & (g <= 183) & (b <= 63) & (rb_diff >= 123)
    has_exit, exit_dx, exit_dy = _marker_vec(orange_mask, min_px=2)

    # Bright cyan/blue waypoint or town portal icon on minimap.
    blue_mask = (b >= 174) & (g >= 108) & (r <= 76) & (rb_diff <= -108)
    has_wp, wp_dx, wp_dy = _marker_vec(blue_mask, min_px=2)

    # Bright gold/yellow quest exclamation `!` / star icon on minimap.
    quest_mask = (r >= 205) & (g >= 184) & (b <= 76) & (rb_diff >= 133)
    has_q, q_dx, q_dy = _marker_vec(quest_mask, min_px=2)

    # 8-sector fog-of-war frontier explorer:
    # A good exploration heading has low wall density near the hero (passable!) and high dark fog
    # at outer radius (unexplored area!).
    bx, by = _norm_vec(float(explore_bias[0]), float(explore_bias[1]))
    avx, avy = _norm_vec(float(avoid_dir[0]), float(avoid_dir[1])) if avoid_dir is not None else (0.0, 0.0)
    wall_flat = wall_mask.ravel().astype(np.float64)
    fog_flat = ((lum_i <= 33150) & (sat_u <= 25)).ravel().astype(np.float64)

    near_wall_vec = near_mat @ wall_flat
    far_wall_vec = far_mat @ wall_flat
    far_fog_vec = far_mat @ fog_flat

    best_score = -1e9
    best_dir = (bx, by) if math.hypot(bx, by) > 0.1 else _norm_vec(0.7, -0.7)
    scores: list[float] = []
    for i, (sx, sy) in enumerate(_SECTOR_DIRS):
        near_wall = float(near_wall_vec[i]) if near_cnt[i] > 0 else 0.5
        far_fog = float(far_fog_vec[i]) if far_cnt[i] > 0 else 0.0
        far_wall = float(far_wall_vec[i]) if far_cnt[i] > 0 else 0.5
        bias_term = 0.16 * (sx * bx + sy * by)
        avoid_pen = 0.45 * max(0.0, sx * avx + sy * avy)
        # Prefer low near-wall blockage + moderate far-fog frontier + gentle explore bias.
        sc = (1.0 - 2.6 * near_wall) + 0.65 * far_fog - 0.55 * far_wall + bias_term - avoid_pen
        scores.append(sc)
        if sc > best_score:
            best_score = sc
            best_dir = (sx, sy)

    spread = (max(scores) - min(scores)) if scores else 0.0
    conf = max(0.0, min(1.0, spread * 1.4)) if visible else 0.0
    return MinimapAnalysis(
        visible=visible,
        frontier_dx=best_dir[0],
        frontier_dy=best_dir[1],
        frontier_conf=conf,
        exit_dx=exit_dx,
        exit_dy=exit_dy,
        has_exit_marker=has_exit,
        waypoint_dx=wp_dx,
        waypoint_dy=wp_dy,
        has_waypoint_marker=has_wp,
        quest_dx=q_dx,
        quest_dy=q_dy,
        has_quest_marker=has_q,
    )


def detect_world_interactables(
    rgb: np.ndarray,
    det_boxes: list[dict[str, Any]] | None = None,
) -> list[UiWorldTarget]:
    """Detect high-value loot plates and glowing quest/transition markers in the main viewport.

    Combines `FoloOmniModel`'s class `4` (`loot`) detections (prioritized by PoE2 rarity border
    colors: Unique orange / Currency cream / Rare yellow) with crisp viewport-center golden NPC
    exclamation `!` markers (above NPCs in town/zones) and cyan waypoint glows.
    """
    arr = _ensure_rgb(rgb)
    if arr is None:
        return []
    h, w = arr.shape[:2]
    if h < 120 or w < 200:
        return []
    targets: list[UiWorldTarget] = []

    # 1. Inspect `FoloOmniModel` class-4 loot boxes for high-value rarity colors (Unique / Rare / Currency).
    if isinstance(det_boxes, (list, tuple)):
        for b in det_boxes:
            if not isinstance(b, dict):
                continue
            cid = b.get("class_id")
            if isinstance(cid, bool) or cid is None:
                continue
            if isinstance(cid, float):
                if not (math.isfinite(cid) and cid.is_integer()):
                    continue
                cid = int(cid)
            elif not isinstance(cid, int):
                continue
            if cid != 4:
                continue
            raw_vals = (b.get("cx"), b.get("cy"), b.get("w"), b.get("h"), b.get("score", 0.0))
            if any(isinstance(v, bool) or v is None for v in raw_vals):
                continue
            try:
                cx, cy, bw, bh, sc = (float(v) for v in raw_vals)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (cx, cy, bw, bh, sc)):
                continue
            if bw <= 0.0 or bh <= 0.0:
                continue
            if sc < 0.48 or cy >= 0.80 or cy <= 0.08 or cx <= 0.08 or cx >= 0.86:
                continue
            # Clamp normalized dimensions before scaling to pixels so extreme finite floats (e.g. 1e308) cannot overflow.
            bw_c = min(1.0, bw)
            bh_c = min(1.0, bh)
            x0 = max(0, int((cx - 0.5 * bw_c) * w))
            y0 = max(0, int((cy - 0.5 * bh_c) * h))
            x1 = min(w, max(x0 + 2, int((cx + 0.5 * bw_c) * w)))
            y1 = min(h, max(y0 + 2, int((cy + 0.5 * bh_c) * h)))
            if x1 <= x0 or y1 <= y0:
                continue
            patch = arr[y0:y1, x0:x1]
            pr, pg, pb = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            n_patch = max(1, pr.size)
            is_unique = (float(np.count_nonzero((pr >= 184) & (pg >= 77) & (pg <= 158) & (pb <= 56))) / n_patch) >= 0.04
            is_rare = (float(np.count_nonzero((pr >= 199) & (pg >= 184) & (pb <= 89))) / n_patch) >= 0.05
            is_currency = (
                float(np.count_nonzero((pr >= 174) & (pg >= 143) & (pg <= 203) & (pb >= 87) & (pb <= 158) & _u8_sub_ge(pr, pb, 36)))
                / n_patch
            ) >= 0.06
            if not (is_unique or is_rare or is_currency):
                continue
            bonus = 0.25 if is_unique else (0.16 if is_currency else 0.12)
            tag = "Unique Loot" if is_unique else ("Currency" if is_currency else "Rare Loot")
            targets.append(UiWorldTarget("loot_high", cx, cy, min(1.0, sc + bonus), tag))

    # 2. Detect compact vertical golden quest `!` icon above NPCs in central playfield.
    # Exact uint8 equivalence: r/255 > 0.88 <-> r >= 225, g/255 > 0.76 <-> g >= 194, b/255 < 0.24 <-> b <= 61.
    # Note r >= 225 and b <= 61 automatically implies (r - b)/255 >= 164/255 > 0.64!
    wy0, wy1 = int(h * 0.14), int(h * 0.72)
    wx0, wx1 = int(w * 0.16), int(w * 0.80)
    play = arr[wy0:wy1, wx0:wx1]
    min_gq = max(4, int((wy1 - wy0) * (wx1 - wx0) * 0.00012))
    r_hi = play[:, :, 0] >= 225
    if int(np.count_nonzero(r_hi)) >= min_gq:
        gold_q = r_hi & (play[:, :, 1] >= 194) & (play[:, :, 2] <= 61)
        # Mask out detected loot nameplates so yellow Rare loot labels never collide with NPC `!` icons.
        for lt in targets:
            if lt.kind == "loot_high":
                lx0 = max(0, int((lt.cx - 0.08) * w) - wx0)
                lx1 = min(wx1 - wx0, int((lt.cx + 0.08) * w) - wx0)
                ly0 = max(0, int((lt.cy - 0.05) * h) - wy0)
                ly1 = min(wy1 - wy0, int((lt.cy + 0.05) * h) - wy0)
                if lx1 > lx0 and ly1 > ly0:
                    gold_q[ly0:ly1, lx0:lx1] = False
        gq_cnt = int(np.count_nonzero(gold_q))
        if min_gq <= gq_cnt <= int((wy1 - wy0) * (wx1 - wx0) * 0.008):
            ys, xs = np.nonzero(gold_q)
            span_w = int(xs.max() - xs.min()) + 1
            span_h = int(ys.max() - ys.min()) + 1
            # Compact vertical/square cluster check (rejects scattered fire sparks and wide horizontal plates).
            if (
                float(xs.std()) < w * 0.035
                and float(ys.std()) < h * 0.045
                and span_w <= max(14, int(w * 0.05))
                and span_h >= int(span_w * 0.85)
            ):
                ncx = (wx0 + float(xs.mean())) / w
                ncy = (wy0 + float(ys.mean()) + h * 0.05) / h  # click NPC body slightly below `!`
                targets.append(UiWorldTarget("npc", ncx, min(0.76, ncy), 0.72, "Quest NPC (!)"))

    targets.sort(key=lambda t: t.confidence, reverse=True)
    return targets


def read_zone_header_ocr(rgb: np.ndarray, *, timeout: float = 0.35) -> str | None:
    """Optionally read PoE2's top-right zone name via `pytesseract` (bounded timeout); returns `None` otherwise."""
    try:
        import pytesseract  # type: ignore
    except Exception:
        return None
    arr = _ensure_rgb(rgb)
    if arr is None:
        return None
    h, w = arr.shape[:2]
    if h < 120 or w < 240:
        return None
    crop = arr[0:int(h * 0.06), int(w * 0.74):w]
    try:
        txt = str(pytesseract.image_to_string(Image.fromarray(crop), config="--psm 7", timeout=timeout)).strip()
        return txt if len(txt) >= 3 else None
    except Exception:
        return None


def scan_poe2_safety_fast(frame_pil_or_rgb: Image.Image | np.ndarray) -> tuple[bool, tuple[float, float], bool, bool]:
    """Sub-millisecond per-tick safety check `(death_screen, resurrect_pos, menu_open, dialog_open)`."""
    raw_rgb = _ensure_rgb(frame_pil_or_rgb)
    if raw_rgb is None:
        return False, (0.50, 0.62), False, False
    rgb = _downsample_rgb(raw_rgb, target_w=200, target_h=112)
    dead, res_pos = detect_death_screen(rgb)
    menu_open, dialog_open = (False, False) if dead else detect_menu_or_dialog(rgb)
    return dead, res_pos, menu_open, dialog_open


def scan_poe2_ui_frame(
    frame_pil_or_rgb: Image.Image | np.ndarray,
    *,
    det_boxes: list[dict[str, Any]] | None = None,
    explore_bias: tuple[float, float] = (0.7, -0.7),
    avoid_dir: tuple[float, float] | None = None,
    enable_ocr: bool = False,
    skip_minimap: bool = False,
) -> UiFrameScan:
    """Run all lightweight pixel-only PoE2 UI & minimap analyzers on one frame."""
    raw_rgb = _ensure_rgb(frame_pil_or_rgb)
    if raw_rgb is None:
        return UiFrameScan()
    rgb = _downsample_rgb(raw_rgb, target_w=320, target_h=180)

    dead, res_pos = detect_death_screen(rgb)
    menu_open, dialog_open = (False, False) if dead else detect_menu_or_dialog(rgb)
    blocked_ui = dead or menu_open or dialog_open
    minimap = MinimapAnalysis() if (blocked_ui or skip_minimap) else analyze_minimap(
        rgb, explore_bias=explore_bias, avoid_dir=avoid_dir,
    )
    targets = [] if blocked_ui else detect_world_interactables(rgb, det_boxes)
    if dead:
        targets = [UiWorldTarget("resurrect", res_pos[0], res_pos[1], 1.0, "Resurrect at Checkpoint")]
    # Never invoke synchronous OCR while a death overlay, menu panel, or NPC dialog needs immediate pause/release.
    zone_ocr = read_zone_header_ocr(raw_rgb) if (enable_ocr and not blocked_ui) else None
    return UiFrameScan(
        death_screen=dead,
        resurrect_pos=res_pos,
        menu_open=menu_open,
        dialog_open=dialog_open,
        zone_ocr=zone_ocr,
        minimap=minimap,
        targets=targets,
    )
