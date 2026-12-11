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
    passive_point_ready: bool = False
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


def detect_death_screen(rgb: np.ndarray) -> tuple[bool, tuple[float, float]]:
    """Detect PoE2's dark desaturated death overlay + crimson banner & Resurrect button.

    Designed conservatively to avoid false positives in dark boss arenas: requires BOTH
    widespread low-saturation dim surroundings AND a bright crimson centered death banner
    band above the central Resurrect button region (`y in [0.32..0.46]`, `x in [0.32..0.68]`).
    """
    h, w = rgb.shape[:2]
    if h < 90 or w < 160:
        return False, (0.50, 0.62)
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]

    # Banner region: PoE2 renders bold red/crimson "YOU HAVE DIED" across center-upper third.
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
    h, w = rgb.shape[:2]
    if h < 90 or w < 160:
        return False, False
    f = rgb.astype(np.float32) / 255.0
    # Right-half solid dark inventory panel check (uniform low-variance slate panel across x in [0.58..0.96]).
    rp = f[int(h * 0.18):int(h * 0.78), int(w * 0.58):int(w * 0.96)]
    r_lum = rp.mean(axis=2)
    r_sat = rp.max(axis=2) - rp.min(axis=2)
    # Inventory / stash / vendor panels have large uniform dark-brown/slate grids with crisp golden/grey borders.
    panel_dark = float(((r_lum >= 0.04) & (r_lum <= 0.18) & (r_sat <= 0.08)).mean())
    r_std = float(r_lum.std())
    menu_open = panel_dark >= 0.82 and r_std <= 0.055

    # NPC dialog box: wide dark framed parchment/slate strip in lower-center above skill bar.
    dp = f[int(h * 0.62):int(h * 0.82), int(w * 0.24):int(w * 0.76)]
    d_lum = dp.mean(axis=2)
    d_sat = dp.max(axis=2) - dp.min(axis=2)
    dialog_dark = float(((d_lum >= 0.03) & (d_lum <= 0.16) & (d_sat <= 0.07)).mean())
    # Crisp bright text pixels inside dialog strip.
    dialog_txt = float(((d_lum >= 0.55) & (d_sat <= 0.22)).mean())
    dialog_open = (not menu_open) and dialog_dark >= 0.72 and (0.015 <= dialog_txt <= 0.22)
    return menu_open, dialog_open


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
    h, w = rgb.shape[:2]
    if h < 120 or w < 200:
        return MinimapAnalysis()

    y0, y1 = int(h * 0.04), int(h * 0.28)
    x0, x1 = int(w * 0.80), int(w * 0.99)
    crop = rgb[y0:y1, x0:x1]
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
    h, w = rgb.shape[:2]
    if h < 120 or w < 200:
        return []
    targets: list[UiWorldTarget] = []

    # 1. Inspect `FoloOmniModel` class-4 loot boxes for rarity color boost (ignore bottom UI strip).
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
            try:
                cx, cy = float(b["cx"]), float(b["cy"])
                bw, bh = float(b["w"]), float(b["h"])
                sc = float(b.get("score", 0.0))
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (cx, cy, bw, bh, sc)):
                continue
            if bw <= 0.0 or bh <= 0.0:
                continue
            if sc < 0.48 or cy >= 0.80 or cy <= 0.08 or cx <= 0.08 or cx >= 0.86:
                continue
            # Sample RGB patch around loot nameplate to identify Unique (orange) / Rare (yellow) / Currency.
            x0 = max(0, int((cx - 0.5 * bw) * w))
            y0 = max(0, int((cy - 0.5 * bh) * h))
            x1 = min(w, max(x0 + 2, int((cx + 0.5 * bw) * w)))
            y1 = min(h, max(y0 + 2, int((cy + 0.5 * bh) * h)))
            if x1 <= x0 or y1 <= y0:
                continue
            patch = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
            pr, pg, pb = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            is_unique = float(((pr > 0.72) & (pg > 0.30) & (pg < 0.62) & (pb < 0.22)).mean()) >= 0.04
            is_rare = float(((pr > 0.78) & (pg > 0.72) & (pb < 0.35)).mean()) >= 0.05
            bonus = 0.25 if is_unique else (0.12 if is_rare else 0.0)
            tag = "Unique Loot" if is_unique else ("Rare Loot" if is_rare else "Loot")
            targets.append(UiWorldTarget("loot_high", cx, cy, min(1.0, sc + bonus), tag))

    # 2. Detect compact vertical golden quest `!` icon above NPCs in central playfield.
    wy0, wy1 = int(h * 0.14), int(h * 0.72)
    wx0, wx1 = int(w * 0.16), int(w * 0.80)
    play = rgb[wy0:wy1, wx0:wx1].astype(np.float32) / 255.0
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


def read_zone_header_ocr(rgb: np.ndarray) -> str | None:
    """Optionally read PoE2's top-right zone name via `pytesseract` if installed; returns `None` otherwise."""
    try:
        import pytesseract  # type: ignore
    except Exception:
        return None
    h, w = rgb.shape[:2]
    if h < 120 or w < 240:
        return None
    crop = rgb[0:int(h * 0.06), int(w * 0.74):w]
    try:
        txt = str(pytesseract.image_to_string(Image.fromarray(crop), config="--psm 7")).strip()
        return txt if len(txt) >= 3 else None
    except Exception:
        return None


def scan_poe2_ui_frame(
    frame_pil_or_rgb: Image.Image | np.ndarray,
    *,
    det_boxes: list[dict[str, Any]] | None = None,
    explore_bias: tuple[float, float] = (0.7, -0.7),
    avoid_dir: tuple[float, float] | None = None,
    enable_ocr: bool = False,
) -> UiFrameScan:
    """Run all lightweight pixel-only PoE2 UI & minimap analyzers on one frame."""
    if isinstance(frame_pil_or_rgb, Image.Image):
        raw_rgb = np.asarray(frame_pil_or_rgb.convert("RGB"), dtype=np.uint8)
    else:
        raw_rgb = np.asarray(frame_pil_or_rgb, dtype=np.uint8)
    if raw_rgb.ndim != 3 or raw_rgb.shape[2] < 3:
        return UiFrameScan()
    raw_rgb = raw_rgb[:, :, :3]
    # Stride-downsample large HD captures to ~320x180 for < 2 ms CPU overhead while preserving OCR crop resolution.
    sh = max(1, raw_rgb.shape[0] // 180)
    sw = max(1, raw_rgb.shape[1] // 320)
    rgb = raw_rgb[::sh, ::sw]

    dead, res_pos = detect_death_screen(rgb)
    menu_open, dialog_open = (False, False) if dead else detect_menu_or_dialog(rgb)
    minimap = MinimapAnalysis() if (dead or menu_open) else analyze_minimap(
        rgb, explore_bias=explore_bias, avoid_dir=avoid_dir,
    )
    targets = [] if (dead or menu_open) else detect_world_interactables(rgb, det_boxes)
    if dead:
        targets = [UiWorldTarget("resurrect", res_pos[0], res_pos[1], 1.0, "Resurrect at Checkpoint")]
    zone_ocr = read_zone_header_ocr(raw_rgb) if (enable_ocr and not dead) else None
    return UiFrameScan(
        death_screen=dead,
        resurrect_pos=res_pos,
        menu_open=menu_open,
        dialog_open=dialog_open,
        zone_ocr=zone_ocr,
        minimap=minimap,
        targets=targets,
    )
