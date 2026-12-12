"""Read boss HP, loading plaques and zone cues on the 16:9 controller and keyboard HUDs.

Zone readings are observations, not proof that the player changed areas. The
quest observer confirms those transitions over a sequence of accepted frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZoneCue:
    """Deterministic single-frame PoE2 boss, loading, and zone-safety cue."""

    boss_hp: float | None = None
    loading: bool = False
    zone: str = "unknown"  # "town" | "combat" | "unknown"


# (by0, by1, bx0, bx1, cy0, cy1, ty0, ty1, dy0, dy1, lx0, lx1)
# On the compact keyboard HUD the red fill begins above the normal
# layout. Its lower rail can otherwise look like an empty standard bar.
_BOSS_SMALL = (0.022, 0.038, 0.310, 0.690, 0.000, 0.015, 0.007, 0.020, 0.044, 0.055, 0.319, 0.380)
_BOSS_MK = (0.032, 0.050, 0.295, 0.705, 0.002, 0.024, 0.019, 0.033, 0.052, 0.066, 0.296, 0.382)
_BOSS_CTL = (0.053, 0.071, 0.312, 0.688, 0.015, 0.045, 0.038, 0.051, 0.072, 0.089, 0.315, 0.395)
_MK_SLOTS = ((0.893, 0.935, 0.781, 0.808), (0.952, 0.995, 0.752, 0.778))
# A smaller UI scale on a 1440p display moves the attack icon up and right.
_MK_COMPACT = ((0.886, 0.914, 0.801, 0.819), (0.946, 0.976, 0.749, 0.767), (0.886, 0.914, 0.854, 0.872))
# Controller combat skill slots (excludes flasks at x=0.44..0.50 and grey A/swap icons).
_CTL_SLOTS = tuple(
    (0.912, 0.950, x0, x1)
    for x0, x1 in ((0.588, 0.613), (0.623, 0.648), (0.355, 0.380), (0.533, 0.558), (0.560, 0.585))
)


def _roi(rgb: np.ndarray, y0: float, y1: float, x0: float, x1: float, sy: int = 1, sx: int = 1) -> np.ndarray:
    h, w = rgb.shape[:2]
    r0, c0 = int(h * y0), int(w * x0)
    return rgb[r0 : max(r0 + 1, int(h * y1)) : sy, c0 : max(c0 + 1, int(w * x1)) : sx]


def _rgb16(
    rgb: np.ndarray, y0: float, y1: float, x0: float, x1: float, sy: int = 1, sx: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = _roi(rgb, y0, y1, x0, x1, sy, sx).astype(np.int16)
    return a[:, :, 0], a[:, :, 1], a[:, :, 2]


def _h_edge(rgb: np.ndarray, y0: float, y1: float, x0: float, x1: float, sx: int = 2) -> float:
    r, g, b = _rgb16(rgb, y0, y1, x0, x1, 1, sx)
    return 0.0 if r.shape[0] < 2 else float(np.abs(np.diff((r + g + b) // 3, axis=0)).mean(axis=1).max())


def _is_loading(rgb: np.ndarray, lred: float, hud_live: bool) -> bool:
    if lred >= 0.015:
        return False
    pr, pg, pb = _rgb16(rgb, 0.805, 0.855, 0.330, 0.670, 2, 4)
    if (
        float(((pr + pg + pb) < 114).mean()) <= 0.65
        or float(((pr > 105) & (pg > 80) & ((pr - pb) > 18)).mean()) <= 0.020
    ):
        return False
    if not hud_live:
        return True
    gr, gg, gb = _rgb16(rgb, 0.895, 0.995, 0.445, 0.555, 4, 4)
    return float(((gr > 45) & (gr < 175) & (gr > gg + 4) & (gg > gb + 8) & (gb < 100)).mean()) > 0.015


def _header_mode(
    mask: np.ndarray, split: int, end_lo: int, min_px: int, min_tr: int, up_need: int, lo_need: int
) -> str:
    row_ok = (mask.sum(axis=1) >= min_px) & (np.count_nonzero(mask[:, 1:] != mask[:, :-1], axis=1) >= min_tr)
    up = row_ok[:split]
    if int(np.count_nonzero(up)) < up_need or (int(np.count_nonzero(up[1:] & ~up[:-1])) + int(bool(up[0]))) < 2:
        return "unknown"
    return "combat" if int(np.count_nonzero(row_ok[split:end_lo])) >= lo_need else "town"


def _detect_zone_header(rgb: np.ndarray, layout: str, mblu: float) -> str:
    if layout == "ctl" and mblu < 0.02:
        return "unknown"  # Controller right-side menu covers the top-right corner.
    h, w = rgb.shape[:2]
    scale, sy, sx = h / 720.0, (2 if h >= 540 else 1), (2 if w >= 1000 else 1)
    right_open = False
    if layout == "mk":
        xr, xg, xb = _rgb16(rgb, 0.044, 0.062, 0.975, 0.988, 2, 2)
        if float(((xr > 95) & ((xr - xg) > 35) & ((xr - xb) > 35)).mean()) > 0.05:
            right_open = float(_roi(rgb, 0.15, 0.82, 0.621, 0.628, 8, 1).mean(axis=(0, 2)).min()) < 22.0
    x0, x1 = (0.470, 0.620) if right_open else (0.845, 0.995)
    z = _roi(rgb, 0.025, 0.156, x0, x1, sy, sx)
    zr, zg, zb = z[:, :, 0], z[:, :, 1], z[:, :, 2]
    mpx, mtr = max(3, round(7 * scale / sx)), max(3, round(6 * scale / sx))
    up_n, lo_n = max(3, round(8 * scale / sy)), max(2, round(5 * scale / sy))
    amber = (
        (zr > 72)
        & (zg > 42)
        & ((zr - np.uint8(32)) > zb)
        & ((zg - np.uint8(14)) > zb)
        & ((zr - np.uint8(10)) > zg)
        & ((zr - zg) < 75)
    )
    s_a = min(amber.shape[0], max(1, round(0.077 * h / sy)))
    e_a = min(amber.shape[0], max(s_a + 1, round(0.113 * h / sy)))
    mode = _header_mode(amber, s_a, e_a, mpx, mtr, up_n, lo_n)
    if mode != "unknown":
        return mode
    ivory = (
        (zr > 82)
        & (zg > 82)
        & (zb > 72)
        & (zr < 155)
        & (zb <= (zr + np.uint8(2)))
        & ((zr - np.uint8(22)) <= zb)
        & ((np.maximum(zr, zg) - np.minimum(zr, zg)) <= 12)
    )
    return _header_mode(
        ivory, min(ivory.shape[0], max(1, round(0.089 * h / sy))), ivory.shape[0], mpx, mtr * 2, up_n, lo_n
    )


def _detect_skill_mode(rgb: np.ndarray, layout: str) -> str:
    slots = {"mk": _MK_SLOTS, "small": _MK_COMPACT, "ctl": _CTL_SLOTS}.get(layout, ())
    sy, icons = (2 if rgb.shape[0] >= 540 else 1), 0
    for y0, y1, x0, x1 in slots:
        r, g, b = _rgb16(rgb, y0, y1, x0, x1, sy, sy)
        ok = ~((g > r + 25) & (g > b + 50) & (g > 130))
        n_ok = int(ok.sum())
        if n_ok < 8:
            continue
        lv = ((r + g + b) // 3)[ok]
        if float(lv.std()) >= 12.0 and int((lv >= 52).sum()) * 10 >= n_ok:
            icons += 1
            ch = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b))[ok]
            # The starter quarterstaff icon is white with a pale cyan background.
            # Town greyscale and the dark borders lack this hue.
            if layout == "small" and int(((b > r + 12) & (g > r + 10) & ok).sum()) * 4 >= n_ok:
                return "combat"
            if int((ch >= 35).sum()) * 10 >= n_ok:
                return "combat"
    return "town" if (slots and icons >= (2 if layout == "ctl" else 1)) else "unknown"


def _detect_boss_hp(rgb: np.ndarray, layout: str) -> float | None:
    # Check the classified layout first, then fall back to the other layout's
    # boss bar in case a bottom banner (e.g. "Out Of Flask Charges") spoofed it.
    specs = (_BOSS_CTL, _BOSS_SMALL, _BOSS_MK) if layout == "ctl" else (_BOSS_SMALL, _BOSS_MK, _BOSS_CTL)
    sy, sx, bx_s = (
        (2 if rgb.shape[0] >= 540 else 1),
        (4 if rgb.shape[1] >= 1000 else 1),
        (2 if rgb.shape[1] >= 1000 else 1),
    )
    for by0, by1, bx0, bx1, cy0, cy1, ty0, ty1, dy0, dy1, lx0, lx1 in specs:
        crown = (0.428, 0.572) if cy0 == 0 else (0.39, 0.61)
        cr_p = _roi(rgb, cy0, cy1, *crown, sy, sx)
        cr, cg, cb = cr_p[:, :, 0], cr_p[:, :, 1], cr_p[:, :, 2]
        if (
            int(
                np.count_nonzero(
                    (cr > 66) & (cg > 51) & ((cr - np.uint8(20)) > cb) & ((cg - np.uint8(10)) > cb)
                )
            )
            < 0.045 * cr.size
        ):
            continue
        if (
            _h_edge(rgb, ty0, ty1, lx0, lx1, sx) < 15.0
            or _h_edge(rgb, ty0, ty1, 0.42, 0.58, sx) < 18.0
            or _h_edge(rgb, dy0, dy1, lx0, lx1, sx) < 7.5
            or _h_edge(rgb, dy0, dy1, 0.42, 0.58, sx) < 10.0
        ):
            continue
        _, lg, lb = _rgb16(rgb, by0, by1, lx0, lx1, sy, sx)
        if float(lg.mean()) >= 32.0 or float(lb.mean()) >= 42.0:
            continue
        # On the compact bar the gold letters occupy the lower rows.
        # Read the strip just above them so the title cannot bridge an
        # empty stretch and hold the estimate near 61% life.
        if cy0 == 0 and rgb.shape[0] >= 540:
            r, g, b = _rgb16(rgb, 0.0225, 0.0265, bx0, bx1, 1, bx_s)
        else:
            r, g, b = _rgb16(rgb, by0, by1, bx0, bx1, sy, bx_s)
        col_ok = ((r > 62) & ((r - g) > 32) & ((r - b) > 25)).mean(axis=0) >= 0.35
        max_gap, end_c, gap = max(2, int(col_ok.size * 0.03)), 0, 0
        for ci, ok in enumerate(col_ok):
            end_c, gap = (ci + 1, 0) if ok else (end_c, gap + 1)
            if gap > max_gap:
                break
        return round(max(0.0, min(1.0, end_c / float(max(1, col_ok.size)))), 4)
    return None


def scan_zone(rgb_uint8: np.ndarray) -> ZoneCue:
    """Scan one RGB uint8 frame for PoE2 boss HP, loading screen, and zone class."""
    arr = np.asarray(rgb_uint8)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 120 or arr.shape[1] < 200 or arr.dtype != np.uint8:
        return ZoneCue()
    rgb = arr[:, :, :3]
    s4, sx = (4 if rgb.shape[0] >= 540 else 2), (4 if rgb.shape[1] >= 1000 else 1)
    lo = _roi(rgb, 0.82, 0.98, 0.03, 0.115, s4, s4)
    lr, lg, lb = lo[:, :, 0], lo[:, :, 1], lo[:, :, 2]
    lred = float(np.count_nonzero((lr > 88) & ((lr - np.uint8(40)) > lg) & ((lr - np.uint8(40)) > lb))) / max(
        1, lr.size
    )
    mo = _roi(rgb, 0.82, 0.98, 0.885, 0.97, s4, s4)
    mr, mb = mo[:, :, 0], mo[:, :, 2]
    mblu = float(np.count_nonzero((mb > 88) & ((mb - np.uint8(35)) > mr))) / max(1, mb.size)
    hud_live = (lred >= 0.03) or (mblu >= 0.06)
    if not hud_live:
        sy = 2 if rgb.shape[0] >= 540 else 1
        br, bg, bb = _rgb16(rgb, 0.898, 0.942, 0.200, 0.270, sy, sy)
        blum = (br + bg + bb) // 3
        bsat = np.maximum(np.maximum(br, bg), bb) - np.minimum(np.minimum(br, bg), bb)
        hud_live = (
            float((bsat < 38).mean()) >= 0.85
            and 26.0 < float(blum.mean()) < 90.0
            and float((np.abs(np.diff(blum, axis=1)) > 18).mean()) > 0.055
        )
    if _is_loading(rgb, lred, hud_live):
        return ZoneCue(boss_hp=None, loading=True, zone="unknown")
    if not hud_live:
        return ZoneCue()
    ctl_e = _h_edge(rgb, 0.880, 0.915, 0.330, 0.640, sx)
    mk_e = _h_edge(rgb, 0.870, 0.905, 0.725, 0.820, 2 if rgb.shape[1] >= 1000 else 1)
    layout = "ctl" if (ctl_e >= 16.0 and ctl_e > mk_e) else ("mk" if mk_e >= 22.0 else "other")
    if layout != "ctl" and _h_edge(rgb, 0.856, 0.888, 0.768, 0.864) > max(38.0, 1.3 * mk_e):
        layout = "small"
    sk = _detect_skill_mode(rgb, layout)
    hdr = _detect_zone_header(rgb, layout, mblu) if layout != "small" else "unknown"
    # A bright corner map can resemble text rows, especially by a checkpoint.
    # Require the skill bar for towns. Do not hide an ornate bar because a skill
    # is temporarily grey or because the player hasn't socketed a skill yet.
    boss_hp = _detect_boss_hp(rgb, layout)
    if boss_hp is not None:
        return ZoneCue(boss_hp=boss_hp, zone="combat")
    if sk == "town" and hdr != "combat":
        return ZoneCue(zone="town")
    if "combat" in (sk, hdr) and "town" not in (sk, hdr):
        return ZoneCue(zone="combat")
    return ZoneCue()
