"""Riverbank HUD cues from the two PoE2 HUD layouts.

Each scan reads only visible pixels. Confirmation runs on accepted frames in the
campaign loop. A tracker change or a disappearing boss bar never proves a kill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from live_poe2_capture import cv2
from live_poe2_labels import WorldPlate, find_plate
from live_poe2_vision_ui import checkpoint_map_open
from live_poe2_zone import scan_zone
from PIL import Image


def _norm_vec(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    return (dx / n, dy / n) if math.isfinite(n) and n >= 1e-6 else (0.0, 0.0)


def _crop(s: np.ndarray, y0: float, y1: float, x0: float, x1: float, step: int = 1) -> np.ndarray:
    h, w = s.shape[:2]
    r0, c0 = int(h * y0), int(w * x0)
    return s[r0 : max(r0 + 1, int(h * y1)) : step, c0 : max(c0 + 1, int(w * x1)) : step]


def _rgb16(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return p[:, :, 0].astype(np.int16), p[:, :, 1].astype(np.int16), p[:, :, 2].astype(np.int16)


def _view_u8(frame: Image.Image | np.ndarray) -> np.ndarray | None:
    """Return the original RGB pixels for thin labels without copying a uint8 frame."""
    raw = (
        np.asarray(frame.convert("RGB"), dtype=np.uint8)
        if isinstance(frame, Image.Image)
        else np.asarray(frame)
    )
    if raw.ndim != 3 or raw.shape[2] < 3:
        return None
    raw = raw[:, :, :3]
    if raw.dtype != np.uint8:
        raw = np.clip(raw * (255.0 if (raw.size and float(raw.max()) <= 1.5) else 1.0), 0.0, 255.0).astype(
            np.uint8
        )
    h, w = raw.shape[:2]
    return None if h < 120 or w < 200 else raw


def _compact(raw: np.ndarray) -> np.ndarray:
    h, w = raw.shape[:2]
    return raw[:: max(1, h // 360), :: max(1, w // 640)] if (w >= 1000 and h >= 560) else raw


def _bin24(mask: np.ndarray) -> tuple[float, ...]:
    bw = mask.shape[1] // 24
    return (
        (0.0,) * 24
        if (mask.shape[0] < 1 or bw < 1)
        else tuple(
            round(float(v), 4) for v in mask[:, : bw * 24].reshape(mask.shape[0], 24, bw).mean(axis=(0, 2))
        )
    )


def signature_cosine_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Cosine distance in `[0, 1]` between two equal-length non-negative ink signatures."""
    if not a or not b or len(a) != len(b):
        return 1.0
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    return 1.0 if (na < 1e-6 or nb < 1e-6) else max(0.0, min(1.0, 1.0 - float(np.dot(va, vb) / (na * nb))))


@dataclass(frozen=True)
class QuestScan:
    """Stateless single-frame scan of stop cues, quest tracker, boss bar, entrance & NPC beacon."""

    valid: bool = False
    stop_cue: str | None = None  # npc_dialog|skill_tree|side_panel|pause_menu|fade_black|non_game
    overlay_map: bool = False
    quest_shifted: bool = False
    quest_signature: tuple[float, ...] = ()
    quest_line1_sig: tuple[float, ...] = ()
    boss_hp: float | None = None
    enemy_present: bool = False
    entrance_dir: tuple[float, float] | None = None
    npc_beacon_xy: tuple[float, float] | None = None
    npc_beacon_interact_xy: tuple[float, float] | None = None
    npc_beacon_strong: bool = False
    plate: WorldPlate | None = None
    zone: str = "unknown"

    @property
    def quest_present(self) -> bool:
        return bool(self.quest_signature)

    @property
    def boss_present(self) -> bool:
        return self.boss_hp is not None


@dataclass(frozen=True)
class QuestEvent:
    """Confirmed safety or progression event emitted by `QuestObserver`."""

    kind: str
    frame_index: int
    tier: str = "reliable"
    timestamp_s: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuestState:
    """Stateful observer snapshot separating `reliable` vs `tentative` cues."""

    frame_index: int
    scan: QuestScan
    stop_cue: str | None
    stage: str
    reliable: tuple[str, ...] = ()
    tentative: tuple[str, ...] = ()
    boss_hp: float | None = None
    entrance_dir: tuple[float, float] | None = None
    npc_beacon_interact_xy: tuple[float, float] | None = None
    events: tuple[QuestEvent, ...] = ()
    plate: WorldPlate | None = None

    def telemetry(self) -> dict[str, Any]:
        """Fields shared by the replay HUD and live quest monitor."""
        return {
            "quest_stage": self.stage,
            "zone_cue": self.scan.zone,
            "quest_frame": self.frame_index,
            "quest_cues": list(self.reliable),
            "quest_events": [event.kind for event in self.events],
            "stop_cue": self.stop_cue,
            "boss_hp": self.boss_hp,
            "plate": self.plate.kind if self.plate else None,
        }


def _detect_stop_and_hud(s: np.ndarray) -> tuple[str | None, bool]:
    """Classify stop cues (fade, skill tree, non-game, side panel, pause menu, NPC dialog) & overlay map."""
    mid_lum = float(_crop(s, 0.12, 0.80, 0.15, 0.85, 4).mean())
    if checkpoint_map_open(s):
        return "checkpoint_map", False
    if mid_lum < 9.0:
        return "fade_black", False
    lo = _crop(s, 0.81, 0.97, 0.03, 0.12, 2)
    lr, lg, lb = lo[:, :, 0], lo[:, :, 1], lo[:, :, 2]
    red = (lr > 88) & ((lr - np.uint8(40)) > lg) & ((lr - np.uint8(40)) > lb)
    has_life = (
        int(np.count_nonzero(red)) >= 0.032 * red.size
        or int(np.count_nonzero(red[red.shape[0] // 2 :])) >= 0.065 * red[red.shape[0] // 2 :].size
    )
    ro = _crop(s, 0.81, 0.97, 0.88, 0.97, 2)
    rr, rb = ro[:, :, 0], ro[:, :, 2]
    has_mana = int(np.count_nonzero((rb > 88) & ((rb - np.uint8(35)) > rr))) >= 0.08 * rb.size
    if not has_life and not has_mana:
        tr, tg, tb = _rgb16(_crop(s, 0.0, 0.055, 0.02, 0.98, 2))
        tree = (
            float(((tr + tg + tb) < 192).mean()) >= 0.85
            and float(((tr > 56) & ((tr - tb) > 10) & ((tg - tb) > 5)).mean()) >= 0.015
            and mid_lum < 51.0
        )
        return ("skill_tree" if tree else "non_game"), False
    if has_life and not has_mana and float(ro.std()) >= 3.0:
        return "side_panel", False
    rp = _crop(s, 0.22, 0.64, 0.67, 0.98, 2)
    rpr, rpb = rp[:, :, 0], rp[:, :, 2]
    n_rp = rpr.size
    if (
        int(np.count_nonzero((rpr > 6) & ((rpr - np.uint8(6)) > rpb))) >= 0.08 * n_rp
        and int(np.count_nonzero((rpb > 4) & ((rpb - np.uint8(4)) > rpr))) <= 0.18 * n_rp
    ):
        rsum = rpr.astype(np.uint16)
        rsum += rp[:, :, 1]
        rsum += rpb
        if int(np.count_nonzero(rsum < 62)) >= 0.35 * n_rp:
            return "side_panel", False
    # The PC action picker above RMB leaves both orbs visible. Look for
    # the stacked Actions, Skills and Gem Skills headers on a dark panel.
    if float(_crop(s, 0.62, 0.84, 0.801, 0.828, 2).mean()) < 30:

        def header(top: float, bottom: float) -> bool:
            r, g, b = _rgb16(_crop(s, top, bottom, 0.834, 0.895))
            # The picker uses pale gold lettering. Orange torch glints on
            # wet ground can light up all three rows while running past.
            gold = (r > 77) & (g > 72) & (r - g < 32) & (r - b > 24) & (g - b > 10)
            return float(gold.mean()) > 0.028

        if header(0.614, 0.644) and header(0.695, 0.718) and header(0.784, 0.804):
            return "skill_picker", False
    pane = _crop(s, 0.23, 0.60, 0.427, 0.57)
    pr, pb = pane[:, :, 0], pane[:, :, 2]
    if int(np.count_nonzero(pr > pb)) > 0.78 * pr.size and float(pr.mean()) < 102.0:
        pg = pane[:, :, 1]
        grows = ((pr > 47) & ((pr - np.uint8(15)) > pb) & (pg > 6) & ((pg - np.uint8(6)) > pb)).mean(
            axis=1
        ) > 0.70
        if (
            int(np.count_nonzero(grows[1:] & ~grows[:-1])) >= 4
            # A level-up can light the entire center gold. Menu buttons also have
            # several dark, nearly uniform rows between their gold separators.
            and int(np.count_nonzero((pr < 55).mean(axis=1) >= 0.90)) >= 4
        ):
            return "pause_menu", False
    tr_p = _crop(s, 0.015, 0.14, 0.87, 0.995)
    tr_r, tr_g, tr_b = tr_p[:, :, 0], tr_p[:, :, 1], tr_p[:, :, 2]
    tr_sum = tr_r.astype(np.uint16)
    tr_sum += tr_g
    tr_sum += tr_b
    tr_hi = np.maximum(np.maximum(tr_r, tr_g), tr_b)
    tr_lo = np.minimum(np.minimum(tr_r, tr_g), tr_b)
    tr_neu = (tr_sum > 275) & ((tr_hi - tr_lo) < 36)
    overlay = (
        int(np.count_nonzero(tr_neu)) >= 0.032 * tr_neu.size
        and float((tr_neu.mean(axis=1) > 0.05).mean()) >= 0.16
    )
    if not overlay:
        tr_warm = (tr_r > 70) & (tr_g > 30) & ((tr_r - np.uint8(30)) > tr_b)
        overlay = (
            int(np.count_nonzero(tr_warm)) >= 0.025 * tr_warm.size
            and float((tr_warm.mean(axis=1) > 0.03).mean()) >= 0.18
        )
    if not overlay:
        box = _crop(s, 0.635, 0.775, 0.35, 0.65, 2)
        br, bg, bb = box[:, :, 0], box[:, :, 1], box[:, :, 2]
        bsum = br.astype(np.uint16)
        bsum += bg
        bsum += bb
        dark = bsum < 107
        if int(np.count_nonzero(dark)) >= 0.72 * dark.size:
            bsat = np.maximum(np.maximum(br, bg), bb) - np.minimum(np.minimum(br, bg), bb)
            if (
                int(np.count_nonzero(dark & (bsat < 18))) >= 0.72 * dark.size
                and 0.015 <= float(((bsum > 344) & (bsat < 64)).mean()) <= 0.22
            ):
                t_r, _, t_b = _rgb16(_crop(s, 0.625, 0.640, 0.35, 0.65))
                b_r, _, b_b = _rgb16(_crop(s, 0.775, 0.795, 0.35, 0.65))
                if (
                    float(((t_r > 41) & ((t_r - t_b) > 10)).mean(axis=1).max()) >= 0.08
                    and float(((b_r > 41) & ((b_r - b_b) > 10)).mean(axis=1).max()) >= 0.08
                ):
                    return "npc_dialog", False
    return None, overlay


def _regular_enemy_bar(s: np.ndarray) -> bool:
    """Narrow nameplate over a normal enemy. It never confirms an encounter with the Miller."""
    p = _crop(s, 0.022, 0.058, 0.405, 0.595)
    er, eg, eb = p[:, :, 0], p[:, :, 1], p[:, :, 2]
    return (
        int(np.count_nonzero((er > 72) & ((er - np.uint8(33)) > eg) & ((er - np.uint8(33)) > eb)))
        >= 0.055 * er.size
    )


def _detect_quest_tracker(s: np.ndarray) -> tuple[bool, tuple[float, ...], tuple[float, ...]]:
    """Anchor on gold quest header + divider rule and extract a 48-bin ink signature (24/line)."""
    h, w = s.shape[:2]
    y_top, win = int(h * 0.16), max(5, round(h * 0.025))
    hdr = s[y_top : int(h * 0.32), int(w * 0.84) : int(w * 0.968)]
    r, g, b = hdr[:, :, 0], hdr[:, :, 1], hdr[:, :, 2]
    rg = ((r > 82) & (g > 72) & ((r - np.uint8(12)) > b) & ((g - np.uint8(8)) > b)).mean(axis=1)
    if rg.size < win:
        return False, (), ()
    cs = np.cumsum(np.insert(rg, 0, 0.0))
    wm_v = (cs[win:] - cs[:-win]) / float(win)
    bi = int(wm_v.argmax())
    nz = np.where(rg[bi : min(rg.size, bi + win + 4)] > 0.02)[0]
    if float(wm_v[bi]) < 0.025 or nz.size == 0:
        return False, (), ()
    yd = y_top + bi + int(nz[-1]) + 1
    blk = s[yd + 1 : min(h, yd + int(h * 0.068)), int(w * 0.76) : int(w * 0.972)]
    if blk.size:
        br, bg, bb = blk[:, :, 0], blk[:, :, 1], blk[:, :, 2]
        bsum = br.astype(np.uint16)
        bsum += bg
        bsum += bb
        bsat = np.maximum(np.maximum(br, bg), bb) - np.minimum(np.minimum(br, bg), bb)
        wm = (bsum > 330) & (bsat < 58)
    else:
        wm = np.empty((0, 0), bool)
    rows = np.where(wm.mean(axis=1) > 0.03)[0] if wm.size else np.empty(0, int)
    r0, lh = (int(rows[0]), max(5, round(h * 0.022))) if rows.size else (0, 0)
    m1, m2 = (
        (wm[r0 : min(wm.shape[0], r0 + lh)], wm[min(wm.shape[0], r0 + lh) : min(wm.shape[0], r0 + 2 * lh)])
        if lh
        else (np.empty((0, 0), bool), np.empty((0, 0), bool))
    )
    if m1.size == 0 or float(m1.mean()) < 0.075:
        return False, (), ()
    p1, p2 = _bin24(m1), (_bin24(m2) if m2.shape[0] >= 3 else (0.0,) * 24)
    return (yd / float(h)) < 0.255, p1 + p2, p1


def _detect_minimap_entrance(s: np.ndarray, *, overlay_map: bool) -> tuple[float, float] | None:
    """Detect a dense, vertically isolated horizontal neutral-white entrance label inside corner minimap."""
    if overlay_map:
        return None
    crop = _crop(s, 0.02, 0.24, 0.81, 0.99)
    r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    mh, mw = r.shape
    if mh < 20 or mw < 20:
        return None
    rgb_sum = r.astype(np.uint16)
    rgb_sum += g
    rgb_sum += b
    neu = (
        (rgb_sum > 352)
        & ((np.maximum(r, b) - np.minimum(r, b)) < 13)
        & ((np.maximum(r, g) - np.minimum(r, g)) < 13)
    )
    if int(np.count_nonzero(neu)) < 0.0018 * neu.size:
        return None
    bh, max_gap, best_span, best_xy = (
        max(3, round(mh * 0.045)),
        max(4, round(mw * 0.13)),
        0.0,
        (0.5, 0.5),
    )
    cs = np.zeros((mh + 1, mw), dtype=np.int16)
    np.cumsum(neu, axis=0, out=cs[1:])
    band_cnt = cs[bh:] - cs[:-bh]
    row_has = (band_cnt > 0).sum(axis=1)
    for r0 in np.flatnonzero(row_has >= 4):
        r0 = int(r0)
        b_row = band_cnt[r0]
        if int(b_row.sum()) < 8:
            continue
        cols = np.flatnonzero(b_row)
        splits = np.flatnonzero(np.diff(cols) > max_gap) + 1
        segs = np.split(cols, splits) if splits.size else (cols,)
        for seg in segs:
            if seg.size < 4:
                continue
            c0, c1 = int(seg[0]), int(seg[-1])
            sw = c1 - c0 + 1
            span = sw / float(mw)
            if span < 0.21 or (seg.size / float(sw)) < 0.28:
                continue
            seg_sum = int(b_row[c0 : c1 + 1].sum())
            if seg_sum < 8:
                continue
            # A world-space Checkpoint label can pass directly behind the minimap.
            # Its bright lettering is on solid black, unlike the dim map text.
            text = g[r0 : r0 + bh, c0 : c1 + 1]
            if int(np.count_nonzero(text > 166)) >= 2 and int(np.count_nonzero(text < 34)) > 0.35 * text.size:
                continue
            area = bh * sw
            ab_h = r0 - max(0, r0 - bh)
            ab = (
                (int(cs[r0, c0 : c1 + 1].sum() - cs[r0 - ab_h, c0 : c1 + 1].sum()) / float(ab_h * sw))
                if ab_h > 0
                else 0.0
            )
            bl_end = min(mh, r0 + 2 * bh)
            bl_h = bl_end - (r0 + bh)
            bl = (
                (int(cs[bl_end, c0 : c1 + 1].sum() - cs[r0 + bh, c0 : c1 + 1].sum()) / float(bl_h * sw))
                if bl_h > 0
                else 0.0
            )
            if (seg_sum / float(area)) - 0.5 * (ab + bl) >= 0.08 and span > best_span:
                best_span, best_xy = span, (float(seg.mean()) / float(mw), (r0 + 0.5 * bh) / float(mh))
    return (
        None
        if best_span < 0.21
        else _norm_vec(best_xy[0] - (0.926 - 0.81) / 0.18, best_xy[1] - (0.132 - 0.02) / 0.22)
    )


def _detect_npc_beacon(s: np.ndarray) -> tuple[tuple[float, float] | None, tuple[float, float] | None, bool]:
    """Detect golden vertical `!` beacons; separate tall key-NPC `!` (strong) from compact chest/drop `!`."""
    h, w = s.shape[:2]
    py0, px0 = int(h * 0.08), int(w * 0.14)
    play = s[py0 : int(h * 0.66), px0 : int(w * 0.80)]
    min_px = max(6, int(w * h * 0.00004))
    r_hi = play[:, :, 0] > 199
    if cv2 is not None:
        pts = cv2.findNonZero(r_hi.view(np.uint8))
        if pts is None or pts.shape[0] < min_px:
            return None, None, False
        pts2 = pts.reshape(-1, 2)
        cx, cy = pts2[:, 0], pts2[:, 1]
    else:
        if int(np.count_nonzero(r_hi)) < min_px:
            return None, None, False
        cy, cx = np.nonzero(r_hi)
    px_c = play[cy, cx]
    keep = (
        (px_c[:, 1] > 165)
        & ((px_c[:, 0] - np.uint8(36)) > px_c[:, 2])
        & ((px_c[:, 1] - np.uint8(20)) > px_c[:, 2])
    )
    if int(np.count_nonzero(keep)) < min_px:
        return None, None, False
    cy, cx = cy[keep], cx[keep]
    peak_x = int(np.bincount(cx, minlength=play.shape[1]).argmax())
    rad = max(3, int(w * 0.024))
    x_lo = max(0, peak_x - rad)
    x_hi = min(play.shape[1] - 1, peak_x + rad)
    in_col = (cx >= x_lo) & (cx <= x_hi)
    ly = cy[in_col]
    lx = cx[in_col] - x_lo
    cw, ch, cym = (
        (int(lx.max() - lx.min()) + 1, int(ly.max() - ly.min()) + 1, int(ly.mean()))
        if ly.size >= min_px
        else (1, 0, 0)
    )
    by0, by1, bx0, bx1 = (
        max(0, cym - int(h * 0.14)),
        max(0, cym - max(2, ch // 2)),
        max(0, peak_x - max(2, int(w * 0.012))),
        min(play.shape[1], peak_x + max(2, int(w * 0.012)) + 1),
    )
    if (
        ch / max(1.0, float(cw)) < 1.85
        or cw > max(8, int(w * 0.025))
        or ch < max(6, int(h * 0.020))
        or by1 <= by0 + 2
    ):
        return None, None, False
    band = play[by0:by1]
    br_s = band[:, bx0:bx1, 0].astype(np.int16) - band[:, bx0:bx1, 2]
    sw = float(br_s.mean()) / 255.0
    flanks = [
        float((band[:, a0:a1, 0].astype(np.int16) - band[:, a0:a1, 2]).mean()) / 255.0
        for a0, a1 in (
            (max(0, bx0 - int(w * 0.05)), max(1, bx0 - int(w * 0.02))),
            (min(play.shape[1] - 1, bx1 + int(w * 0.02)), min(play.shape[1], bx1 + int(w * 0.05))),
        )
        if a1 > a0
    ]
    bc = sw - sum(flanks) / len(flanks) if flanks else 0.0
    if bc < 0.075:
        return None, None, False
    bot0 = min(h - 1, py0 + int(ly.max()) + 2)
    below = s[
        bot0 : min(h, bot0 + int(h * 0.085)),
        max(0, px0 + peak_x - int(w * 0.05)) : min(w, px0 + peak_x + int(w * 0.05)),
    ]
    bdark = float((below.sum(axis=2, dtype=np.int16) < 55).mean()) if below.size else 0.0
    cx_n, cy_n = (px0 + peak_x) / float(w), (py0 + cym) / float(h)
    return (
        (cx_n, cy_n),
        (cx_n, min(0.76, cy_n + 0.06)),
        ((ch / float(h)) >= 0.035 and bdark < 0.03 and bc >= 0.085),
    )


def scan_stop_cue(frame: Image.Image | np.ndarray) -> str | None:
    """Fast per-tick safety check returning active stop cue (`npc_dialog`, `skill_tree`, etc.) or `None`."""
    s = _view_u8(frame)
    if s is None:
        return None
    cue = _detect_stop_and_hud(_compact(s))[0]
    if cue in ("non_game", "fade_black", "skill_tree") and scan_zone(s).loading:
        return "loading"
    return cue


def scan_quest_frame(frame: Image.Image | np.ndarray, *, after_boss: bool | None = None) -> QuestScan:
    """Stateless compact single-frame scan of PoE2 stop cues, quest tracker, boss, entrance & NPC beacon."""
    raw = _view_u8(frame)
    if raw is None:
        return QuestScan(valid=False)
    s = _compact(raw)
    zone = scan_zone(raw)
    if zone.loading:
        return QuestScan(valid=True, stop_cue="loading")
    stop_cue, overlay = _detect_stop_and_hud(s)
    if stop_cue is not None and stop_cue != "npc_dialog":
        return QuestScan(valid=True, stop_cue=stop_cue, zone=zone.zone)
    boss_hp = zone.boss_hp
    enemy_p = boss_hp is None and _regular_enemy_bar(s)
    qt_sh, qt_sig, qt_l1 = _detect_quest_tracker(s)
    ent_dir = _detect_minimap_entrance(s, overlay_map=(overlay or qt_sh))
    b_xy, b_ixy, b_strong = _detect_npc_beacon(s)
    return QuestScan(
        True,
        stop_cue,
        overlay,
        qt_sh,
        qt_sig,
        qt_l1,
        boss_hp,
        enemy_p,
        ent_dir,
        b_xy,
        b_ixy,
        b_strong,
        find_plate(raw, after_boss=after_boss) if not stop_cue and boss_hp is None else None,
        zone.zone,
    )


class QuestObserver:
    """Stateful read-only observer separating confirmed `reliable` progression from `tentative` cues."""

    def __init__(
        self,
        *,
        confirm_frames: int = 2,
        quest_dist: float = 0.13,
        line1_dist: float = 0.055,
        boss_hp_delta: float = 0.10,
    ) -> None:
        self._confirm, self._q_dist, self._l1_dist, self._boss_delta = (
            max(1, int(confirm_frames)),
            float(quest_dist),
            float(line1_dist),
            float(boss_hp_delta),
        )
        self.reset()

    def reset(self) -> None:
        """Discard temporal evidence after a restart or zone change."""
        self._idx, self._stage, self._last_stop = -1, "non_gameplay", None
        self._q_seen, self._q_base, self._q_pend, self._boss_hp_rep = False, None, None, None
        self._boss_hits = self._boss_miss = self._ent_hits = self._bcn_hits = 0
        self._last_ent = self._last_npc = None
        self._last_plate: WorldPlate | None = None
        self._plate_time: float | None = None
        self._plate_hits = 0
        self._boss_active = self._boss_ever = self._ent_seen = self._bcn_active = False
        self._loading_hits = self._town_hits = self._combat_hits = 0
        self._await_area = self._town = self._gate_seen = False
        self._gate_time: float | None = None
        self._last_sample: float | None = None

    def interrupt(self) -> None:
        """Drop unconfirmed observations across a capture gap, keeping latched area and quest state."""
        self._loading_hits = self._town_hits = self._combat_hits = 0
        self._clear_gameplay_evidence()

    def _clear_gameplay_evidence(self) -> None:
        self._boss_hits = self._boss_miss = self._ent_hits = self._bcn_hits = 0
        self._last_ent = self._last_npc = self._q_pend = None
        self._last_plate, self._plate_time, self._plate_hits = None, None, 0

    def update(
        self,
        frame_or_scan: Image.Image | np.ndarray | QuestScan,
        *,
        timestamp_s: float | None = None,
        expect_combat: bool = False,
    ) -> QuestState:
        """Process one frame (or precomputed `QuestScan`); emit `reliable` events only after confirmation."""
        self._idx += 1
        scan = frame_or_scan if isinstance(frame_or_scan, QuestScan) else scan_quest_frame(frame_or_scan)
        fresh = timestamp_s is None or self._last_sample is None or 0 < timestamp_s - self._last_sample <= 0.7
        self._last_sample = timestamp_s
        if expect_combat:
            # A manual replay request can precede the loading screen or follow it.
            # Keep inputs paused in both cases until the combat HUD is confirmed.
            self._await_area, self._town = True, False
        if not fresh or not scan.valid:
            self.interrupt()
        elif scan.stop_cue is not None:
            self._clear_gameplay_evidence()
        if not scan.valid:
            stop = "town" if self._town else ("confirm_area" if self._await_area else None)
            return QuestState(self._idx, scan, stop, self._stage)
        ev, rel, tent = [], [], []

        def emit(kind: str, detail: dict[str, Any] | None = None) -> None:
            ev.append(QuestEvent(kind, self._idx, "reliable", timestamp_s, detail or {}))

        # Stop immediately for loading. Only a confirmed loading sequence can
        # link the gate to town. Fades, inventory and a lost boss bar cannot.
        loading = scan.stop_cue == "loading"
        self._loading_hits = self._loading_hits + 1 if loading else 0
        if self._loading_hits == self._confirm:
            if (
                self._gate_time is not None
                and timestamp_s is not None
                and not 0 <= timestamp_s - self._gate_time <= 12.0
            ):
                self._gate_seen = False
            self._await_area = True
            self._town = False
            self._stage = "loading"
            emit("loading_started")
        self._town_hits = (
            self._town_hits + 1
            if scan.zone == "town"
            and not expect_combat
            and not scan.stop_cue
            and not scan.boss_present
            and (self._await_area or not scan.quest_present)
            else 0
        )
        self._combat_hits = self._combat_hits + 1 if scan.zone == "combat" and not scan.stop_cue else 0
        if not self._town and self._town_hits >= max(3, self._confirm):
            self._town = True
            self._stage = "town_arrived"
            emit("town_arrived")
            if self._await_area and self._gate_seen and self._boss_ever:
                self._stage = "riverbank_completed"
                emit("riverbank_completed")
            self._await_area = False
        # A confirmed arrival stays paused through flickering tooltips and open menus.
        # Only another loading sequence (or an explicit reset) can start a new area.
        if self._await_area and self._combat_hits >= self._confirm:
            self._await_area = self._town = self._gate_seen = False
            self._boss_active = self._boss_ever = False
            self._ent_seen = False
            emit("combat_zone_entered")
        stop = scan.stop_cue
        if not stop and (self._town or self._await_area):
            stop = "town" if self._town else "confirm_area"
        if stop != self._last_stop:
            emit("stop_entered" if stop else "stop_cleared", {"cue": stop or self._last_stop})
            self._last_stop = stop
        if stop is not None:
            rel.append(f"stop:{stop}")
            if stop == "npc_dialog" and not (self._boss_active or self._town or self._await_area):
                self._stage = "npc_dialog"
            return QuestState(self._idx, scan, stop, self._stage, tuple(rel), (), events=tuple(ev))

        if scan.quest_present:
            rel.append("quest_tracker")
            if not self._q_seen:
                self._q_seen, self._q_base = True, (scan.quest_signature, scan.quest_line1_sig)
                emit("quest_appeared", {"shifted": scan.quest_shifted})
            elif self._q_base is not None:
                d, d1 = (
                    signature_cosine_distance(self._q_base[0], scan.quest_signature),
                    signature_cosine_distance(self._q_base[1], scan.quest_line1_sig),
                )
                if d >= self._q_dist and d1 >= self._l1_dist:
                    hits = (
                        (self._q_pend[2] + 1)
                        if (
                            self._q_pend
                            and signature_cosine_distance(self._q_pend[0], scan.quest_signature) < 0.08
                        )
                        else 1
                    )
                    if hits >= self._confirm:
                        self._q_base, self._q_pend = (scan.quest_signature, scan.quest_line1_sig), None
                        rel.append("quest_changed")
                        emit("quest_text_changed", {"dist": round(d, 3), "line1_dist": round(d1, 3)})
                    else:
                        self._q_pend = (scan.quest_signature, scan.quest_line1_sig, hits)
                        tent.append("quest_text_change")
                else:
                    self._q_pend = None

        else:
            self._q_pend = None

        if scan.boss_hp is not None:
            self._gate_seen = False
            self._boss_hits, self._boss_miss = self._boss_hits + 1, 0
            if self._boss_hits >= self._confirm:
                rel.append("boss_bar")
                if not self._boss_active:
                    self._boss_active, self._boss_ever, self._boss_hp_rep = True, True, scan.boss_hp
                    emit("boss_started", {"hp": round(scan.boss_hp, 3)})
                elif (
                    self._boss_hp_rep is not None and abs(scan.boss_hp - self._boss_hp_rep) >= self._boss_delta
                ):
                    prev, self._boss_hp_rep = self._boss_hp_rep, scan.boss_hp
                    emit("boss_hp_changed", {"from_hp": round(prev, 3), "to_hp": round(scan.boss_hp, 3)})
            else:
                tent.append("boss_bar")
        else:
            self._boss_hits, self._boss_miss = 0, (self._boss_miss + 1 if self._boss_active else 0)
            if self._boss_active and self._boss_miss >= self._confirm:
                self._boss_active = False
                emit("boss_bar_lost")

        if not self._last_ent or not scan.entrance_dir or math.dist(self._last_ent, scan.entrance_dir) > 0.7:
            self._ent_hits = 0
        self._last_ent = scan.entrance_dir
        self._ent_hits = self._ent_hits + 1 if scan.entrance_dir else 0
        ent_out = (
            scan.entrance_dir if (scan.entrance_dir is not None and self._ent_hits >= self._confirm) else None
        )
        if ent_out is not None:
            rel.append("minimap_entrance")
            if not self._ent_seen:
                self._ent_seen = True
                emit("minimap_entrance_spotted", {"dx": round(ent_out[0], 3), "dy": round(ent_out[1], 3)})
        elif scan.entrance_dir is not None:
            tent.append("minimap_entrance")
        strong_bcn = scan.npc_beacon_interact_xy is not None and scan.npc_beacon_strong
        if (
            not strong_bcn
            or self._last_npc is None
            or math.dist(self._last_npc, scan.npc_beacon_interact_xy) > 0.09
        ):
            self._bcn_hits = 0
        self._last_npc = scan.npc_beacon_interact_xy if strong_bcn else None
        self._bcn_hits = (self._bcn_hits + 1) if strong_bcn else 0
        bcn_out = scan.npc_beacon_interact_xy if (strong_bcn and self._bcn_hits >= self._confirm) else None
        if bcn_out is not None:
            rel.append("npc_beacon")
            if not self._bcn_active:
                self._bcn_active = True
                emit("npc_beacon_spotted", {"interact_xy": (round(bcn_out[0], 3), round(bcn_out[1], 3))})
        elif scan.npc_beacon_xy is not None:
            tent.append("npc_beacon" if strong_bcn else "interactable_beacon")
        elif self._bcn_active:
            self._bcn_active = False
            emit("npc_beacon_cleared")
        plate = scan.plate
        if (
            not plate
            or not self._last_plate
            or plate.kind != self._last_plate.kind
            or math.dist(plate.xy, self._last_plate.xy) > 0.135
            or (
                timestamp_s is not None
                and self._plate_time is not None
                and not 0 < timestamp_s - self._plate_time <= 0.35
            )
        ):
            self._plate_hits = 0
        self._last_plate, self._plate_time = plate, timestamp_s
        if plate is not None:
            self._plate_hits += 1
            if self._plate_hits >= self._confirm:
                rel.append(plate.kind + "_plate")
                if plate.kind == "encampment" and self._boss_ever and not self._boss_active:
                    self._gate_seen = True
                    self._gate_time = timestamp_s
                if self._plate_hits == self._confirm:
                    emit(plate.kind + "_spotted", {"xy": plate.xy})
            else:
                tent.append(plate.kind + "_plate")
                plate = None
        self._stage = (
            "boss_encounter"
            if self._boss_active
            else "boss_bar_lost"
            if self._boss_ever
            else "entrance_approach"
            if (self._q_seen and self._ent_seen)
            else "quest_active"
            if self._q_seen
            else "gameplay_intro"
        )
        return QuestState(
            self._idx,
            scan,
            scan.stop_cue,
            self._stage,
            tuple(rel),
            tuple(tent),
            scan.boss_hp if self._boss_active else None,
            ent_out,
            bcn_out,
            tuple(ev),
            plate,
        )


@dataclass
class StarterStop:
    """Hold the starter route at town until the operator changes campaign step."""

    returning: bool = False
    arrived: bool = False

    def observe(self, observer: QuestObserver, scan: QuestScan, now: float) -> QuestState:
        """Replaying from town requires fresh combat confirmation before inputs resume."""
        state = observer.update(scan, timestamp_s=now, expect_combat=self.returning)
        if state.stop_cue == "town":
            self.arrived = True
        if self.returning and any(event.kind == "combat_zone_entered" for event in state.events):
            self.returning = False
        return state

    def pause(self, step_id: str) -> tuple[str, str] | None:
        """Return the controller's stop reason independently of temporary HUD resets."""
        if self.returning:
            return "TRANSITION", "Waiting for the combat HUD · inputs paused"
        if self.arrived or step_id == "a1_town":
            return "TOWN", "Town reached · inputs paused until manual advance"
        return None
