#!/usr/bin/env python3
"""Pure screen-pixel Path of Exile 2 UI, minimap frontier, doorway, loot & death scanner.

STRICT BOUNDARIES:
- Reads ONLY RGB screen pixels (zero game memory reading, zero DLL injection, zero hooking).
- Runs in < 3 ms CPU per frame using pure NumPy + Pillow (optional OCR hook if installed).
"""

from __future__ import annotations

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
        arr = np.asarray(frame_pil_or_rgb.convert("RGB"), dtype=np.uint8)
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
    f = arr.astype(np.float32) / 255.0
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]

    # The Riverbank layout shows thin red lettering near 68% of the screen,
    # with a separate gold checkpoint label and empty left orb. Requiring all
    # three avoids treating red spell effects or an empty flask as a button.
    def patch(left: float, top: float, right: float, bottom: float) -> np.ndarray:
        return f[round(top*h):round(bottom*h), round(left*w):round(right*w)].transpose(2, 0, 1)

    tr, tg, tb = patch(0.416, 0.66, 0.584, 0.702)
    letters = (tr > 0.38) & (tr - tg > 0.23) & (tr - tb > 0.20)
    if 0.04 <= letters.mean() <= 0.35 and letters.any(axis=0).mean() >= 0.28:
        qr, qg, qb = patch(0.445, 0.732, 0.58, 0.757)
        gold = (qr > 0.49) & (qg > 0.40) & (qr - qb > 0.05)
        life, _, blue = patch(0.044, 0.865, 0.068, 0.94)
        if (0.025 <= gold.mean() <= 0.42 and gold.any(axis=0).mean() >= 0.14
                and tr.mean() < 0.30 and (life - blue > 0.12).mean() < 0.08):
            return True, (0.512, 0.744)

    # Alternate layout with the death banner across the center-upper third.
    by0, by1 = int(h * 0.30), int(h * 0.48)
    bx0, bx1 = int(w * 0.30), int(w * 0.70)
    br, bg, bb = r[by0:by1, bx0:bx1], g[by0:by1, bx0:bx1], b[by0:by1, bx0:bx1]
    red_banner = (br > 0.55) & (br > bg * 1.9 + 0.12) & (br > bb * 1.9 + 0.12)
    banner_frac = float(red_banner.mean())

    # Outer frame saturation check (death screen heavily desaturates/dims the game world).
    top_l = f[int(h * 0.08):int(h * 0.26), int(w * 0.06):int(w * 0.28)]
    sat = float((top_l.max(axis=2) - top_l.min(axis=2)).mean())
    lum = float(top_l.mean())

    # Button region around center-lower (x in [0.38..0.62], y in [0.56..0.68]) has framed UI contrast.
    btn = f[int(h * 0.56):int(h * 0.68), int(w * 0.38):int(w * 0.62)]
    btn_bright = float((btn.mean(axis=2) > 0.30).mean())

    is_dead = banner_frac >= 0.035 and sat <= 0.16 and lum <= 0.24 and 0.02 <= btn_bright <= 0.65
    return is_dead, (0.50, 0.62)


def detect_menu_or_dialog(rgb: np.ndarray) -> tuple[bool, bool]:
    """Detect whether a full-side UI panel (Inventory/Passive Tree) or NPC dialog box is open."""
    arr = _ensure_rgb(rgb)
    if arr is None:
        return False, False
    h, w = arr.shape[:2]
    if h < 90 or w < 160:
        return False, False
    f = arr.astype(np.float32) / 255.0
    # Right-half solid dark inventory panel check (uniform low-variance slate panel across x in [0.58..0.96]).
    rp = f[int(h * 0.18):int(h * 0.78), int(w * 0.58):int(w * 0.96)]
    r_lum = rp.mean(axis=2)
    r_sat = rp.max(axis=2) - rp.min(axis=2)
    # Inventory / stash / vendor panels have large uniform dark-brown/slate grids with crisp golden/grey borders.
    panel_dark = float(((r_lum >= 0.04) & (r_lum <= 0.18) & (r_sat <= 0.08)).mean())
    r_std = float(r_lum.std())
    # The blue-tinted beach is often as dark as an inventory. Preserve uniform slate detection
    # and also look for the warm, framed header over the real, high-contrast inventory grid.
    cool = float(((rp[:, :, 2] - rp[:, :, 0]) > 6 / 255).mean())
    header = f[:max(1, int(h * 0.09)), int(w * 0.68):]
    warm_header = float(((header[:, :, 0] - header[:, :, 2]) > 15 / 255).mean())
    menu_open = (panel_dark >= 0.82 and r_std <= 0.055 and (cool < 0.72 or r_std < 0.018))
    menu_open |= warm_header > 0.035 and cool < 0.60 and r_std > 0.055 and float((r_lum < 0.11).mean()) > 0.20

    # A centered stack of dark buttons separated by repeated horizontal gold rules
    # is the pause menu. The blue scenery to either side remains visible.
    pane = f[int(0.23*h):int(0.60*h), int(0.427*w):int(0.57*w)]
    red, green, blue = pane.transpose(2, 0, 1)
    gold_rows = ((red - blue > 16/255) & (red > 47/255) & (green - blue > 6/255)).mean(axis=1)
    bands = gold_rows > 0.74
    menu_open |= (float((red > blue).mean()) > 0.82 and float(red.mean()) < 0.40
                  and np.count_nonzero(bands[1:] & ~bands[:-1]) >= 4)

    # NPC dialog box: wide dark framed parchment/slate strip in lower-center above skill bar.
    dp = f[int(h * 0.62):int(h * 0.82), int(w * 0.24):int(w * 0.76)]
    d_lum = dp.mean(axis=2)
    d_sat = dp.max(axis=2) - dp.min(axis=2)
    dialog_dark = float(((d_lum >= 0.03) & (d_lum <= 0.16) & (d_sat <= 0.07)).mean())
    # Crisp bright text pixels inside dialog strip.
    dialog_txt = float(((d_lum >= 0.55) & (d_sat <= 0.22)).mean())
    dialog_open = (not menu_open) and dialog_dark >= 0.72 and (0.015 <= dialog_txt <= 0.22)
    return bool(menu_open), bool(dialog_open)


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

    f = crop.astype(np.float32) / 255.0
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = f.max(axis=2) - f.min(axis=2)

    # PoE2 minimap walls render as crisp blue-grey / pale-white thin lines over dark translucent background.
    wall_mask = (lum >= 0.36) & (lum <= 0.92) & (sat <= 0.30)
    wall_frac = float(wall_mask.mean())
    visible = 0.008 <= wall_frac <= 0.45

    cy, cx = mh * 0.5, mw * 0.5
    yy, xx = np.mgrid[0:mh, 0:mw]
    dx_grid = (xx - cx) / max(1.0, mw * 0.5)
    dy_grid = (yy - cy) / max(1.0, mh * 0.5)
    rad = np.hypot(dx_grid, dy_grid)
    in_ring = (rad >= 0.14) & (rad <= 0.92)

    def _marker_vec(mask: np.ndarray, min_px: int = 4) -> tuple[bool, float, float]:
        m = mask & in_ring
        cnt = int(m.sum())
        if cnt < min_px or cnt > int(mh * mw * 0.12):
            return False, 0.0, 0.0
        # Weight closer markers slightly less than crisp edge icons, average centroid direction.
        vx = float(dx_grid[m].mean())
        vy = float(dy_grid[m].mean())
        nx, ny = _norm_vec(vx, vy)
        return (math.hypot(nx, ny) > 0.5), nx, ny

    # Warm orange/amber doorway / zone exit icon on minimap.
    orange_mask = (r > 0.72) & (g > 0.34) & (g < 0.72) & (b < 0.25) & ((r - b) > 0.48)
    has_exit, exit_dx, exit_dy = _marker_vec(orange_mask, min_px=2)

    # Bright cyan/blue waypoint or town portal icon on minimap.
    blue_mask = (b > 0.68) & (g > 0.42) & (r < 0.30) & ((b - r) > 0.42)
    has_wp, wp_dx, wp_dy = _marker_vec(blue_mask, min_px=2)

    # Bright gold/yellow quest exclamation `!` / star icon on minimap.
    quest_mask = (r > 0.80) & (g > 0.72) & (b < 0.30) & ((r - b) > 0.52)
    has_q, q_dx, q_dy = _marker_vec(quest_mask, min_px=2)

    # 8-sector fog-of-war frontier explorer:
    # A good exploration heading has low wall density near the hero (passable!) and high dark fog
    # at outer radius (unexplored area!).
    bx, by = _norm_vec(float(explore_bias[0]), float(explore_bias[1]))
    avx, avy = _norm_vec(float(avoid_dir[0]), float(avoid_dir[1])) if avoid_dir is not None else (0.0, 0.0)
    near_ring = (rad >= 0.14) & (rad <= 0.50)
    far_ring = (rad > 0.48) & (rad <= 0.92)
    fog_mask = (lum <= 0.13) & (sat <= 0.10)

    best_score = -1e9
    best_dir = (bx, by) if math.hypot(bx, by) > 0.1 else _norm_vec(0.7, -0.7)
    scores: list[float] = []
    for sx, sy in _SECTOR_DIRS:
        # Cosine alignment inside a 60-degree cone around sector `(sx, sy)`.
        cos_a = (dx_grid * sx + dy_grid * sy) / np.maximum(rad, 1e-4)
        cone = cos_a >= 0.72
        near_cone = cone & near_ring
        far_cone = cone & far_ring
        near_wall = float(wall_mask[near_cone].mean()) if near_cone.any() else 0.5
        far_fog = float(fog_mask[far_cone].mean()) if far_cone.any() else 0.0
        far_wall = float(wall_mask[far_cone].mean()) if far_cone.any() else 0.5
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
            patch = arr[y0:y1, x0:x1].astype(np.float32) / 255.0
            pr, pg, pb = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            is_unique = float(((pr > 0.72) & (pg > 0.30) & (pg < 0.62) & (pb < 0.22)).mean()) >= 0.04
            is_rare = float(((pr > 0.78) & (pg > 0.72) & (pb < 0.35)).mean()) >= 0.05
            is_currency = float(
                ((pr > 0.68) & (pg > 0.56) & (pg < 0.80) & (pb > 0.34) & (pb < 0.62) & ((pr - pb) > 0.14)).mean()
            ) >= 0.06
            if not (is_unique or is_rare or is_currency):
                continue
            bonus = 0.25 if is_unique else (0.16 if is_currency else 0.12)
            tag = "Unique Loot" if is_unique else ("Currency" if is_currency else "Rare Loot")
            targets.append(UiWorldTarget("loot_high", cx, cy, min(1.0, sc + bonus), tag))

    # 2. Detect compact vertical golden quest `!` icon above NPCs in central playfield.
    wy0, wy1 = int(h * 0.14), int(h * 0.72)
    wx0, wx1 = int(w * 0.16), int(w * 0.80)
    play = arr[wy0:wy1, wx0:wx1].astype(np.float32) / 255.0
    pr, pg, pb = play[:, :, 0], play[:, :, 1], play[:, :, 2]
    gold_q = (pr > 0.88) & (pg > 0.76) & (pb < 0.24) & ((pr - pb) > 0.64)
    # Mask out detected loot nameplates so yellow Rare loot labels never collide with NPC `!` icons.
    for lt in targets:
        if lt.kind == "loot_high":
            lx0 = max(0, int((lt.cx - 0.08) * w) - wx0)
            lx1 = min(wx1 - wx0, int((lt.cx + 0.08) * w) - wx0)
            ly0 = max(0, int((lt.cy - 0.05) * h) - wy0)
            ly1 = min(wy1 - wy0, int((lt.cy + 0.05) * h) - wy0)
            if lx1 > lx0 and ly1 > ly0:
                gold_q[ly0:ly1, lx0:lx1] = False
    gq_cnt = int(gold_q.sum())
    min_gq = max(4, int((wy1 - wy0) * (wx1 - wx0) * 0.00012))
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
) -> UiFrameScan:
    """Run all lightweight pixel-only PoE2 UI & minimap analyzers on one frame."""
    raw_rgb = _ensure_rgb(frame_pil_or_rgb)
    if raw_rgb is None:
        return UiFrameScan()
    rgb = _downsample_rgb(raw_rgb, target_w=320, target_h=180)

    dead, res_pos = detect_death_screen(rgb)
    menu_open, dialog_open = (False, False) if dead else detect_menu_or_dialog(rgb)
    minimap = MinimapAnalysis() if (dead or menu_open or dialog_open) else analyze_minimap(
        rgb, explore_bias=explore_bias, avoid_dir=avoid_dir,
    )
    targets = [] if (dead or menu_open or dialog_open) else detect_world_interactables(rgb, det_boxes)
    if dead:
        targets = [UiWorldTarget("resurrect", res_pos[0], res_pos[1], 1.0, "Resurrect at Checkpoint")]
    # Never invoke synchronous OCR while a death overlay, menu panel, or NPC dialog needs immediate pause/release.
    zone_ocr = read_zone_header_ocr(raw_rgb) if (enable_ocr and not (dead or menu_open or dialog_open)) else None
    return UiFrameScan(
        death_screen=dead,
        resurrect_pos=res_pos,
        menu_open=menu_open,
        dialog_open=dialog_open,
        zone_ocr=zone_ocr,
        minimap=minimap,
        targets=targets,
    )
