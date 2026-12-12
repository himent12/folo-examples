"""Read the English Clearfell Encampment gate label using its small capitals.

The fast proposal pass only finds neutral ink. The second pass checks both
words separately, including the second tall initial and the blank gap. A
tooltip or loot label of the same size is not enough to authorize a click.
"""

from __future__ import annotations

import numpy as np

# Semantic Fontin small-caps glyph strokes (7px body; cC/cE = 9px tall initials).
_GLYPHS = {
    "L": "##   /##   /##   /##   /##   /##   /#####",
    "E": "#####/##   /##   /#### /##   /##   /#####",
    "F": "#####/##   /##   /#### /##   /##   /##   ",
    "A": "  ##   /  ###  / ## ## /##  ## /###### /##  ## /#    ##",
    "R": "##### /##  ##/##  ##/##### /####  /## ## /##  ##",
    "P": "#####/##  #/##  #/#####/##   /##   /##   ",
    "N": "##   ##/###  ##/#### ##/## ####/##  ###/##   ##/##   ##",
    "C": " #####/##   #/##    /##    /##    /##   #/ #####",
    "T": "#######/   ##  /   ##  /   ##  /   ##  /   ##  /   ##  ",
    "M": "###    ##/###   ###/###   ###/#### ####/## # ## #/## ### ##/##  #  ##",
    "cC": "  ##### / ##   ##/##      /##      /##      /##      /##      / ##   ##/  ##### ",
    "cE": "##### /##    /##    /##    /####  /##    /##    /##    /##### ",
}
_LAYOUT = (
    ("cC", 0),
    ("L", 9),
    ("E", 15),
    ("A", 20),
    ("R", 28),
    ("F", 35),
    ("E", 40),
    ("L", 46),
    ("L", 52),
    ("cE", 62),
    ("N", 69),
    ("C", 78),
    ("A", 84),
    ("M", 92),
    ("P", 103),
    ("M", 110),
    ("E", 121),
    ("N", 127),
    ("T", 135),
)
_TW, _GAP_X = 142, 59.5


def _unit(a: np.ndarray) -> np.ndarray:
    centered = a - a.mean()
    return (centered / max(float(np.linalg.norm(centered)), 1e-6)).ravel()


def _strokes():
    """Sketch a nine-row wordmark, allowing one pixel of horizontal blur."""
    raw = np.zeros((9, _TW), np.float32)
    spans = []
    for ch, x in _LAYOUT:
        rows = _GLYPHS[ch].split("/")
        y = 9 - len(rows)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                if v == "#":
                    raw[y + i, x + j] = 1.0
        spans.append((y, max(0, x - 1), min(_TW, x + len(rows[0]) + 1)))
    t = raw.copy()
    t[:, 1:-1] = 0.2 * raw[:, :-2] + 0.6 * raw[:, 1:-1] + 0.2 * raw[:, 2:]
    return t, [(y, x, stop, _unit(t[y:, x:stop])) for y, x, stop in spans]


_TEMPLATE, _SLOTS = _strokes()
_T_FLAT = _unit(_TEMPLATE)
_T_PROF = _unit(_TEMPLATE[2:].mean(axis=0))
_NON_CAP = np.ones(_TW, dtype=bool)
_NON_CAP[:9] = _NON_CAP[60:69] = False


def _q(a: np.ndarray, q: float) -> float:
    f = a.ravel()
    k = int(f.size * q)
    return float(np.partition(f, k)[k])


def _runs1d(mask: np.ndarray):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges[::2], edges[1::2]


def _sample(img: np.ndarray, y0f: float, x0f: float, nh: int, nw: int, scale: float) -> np.ndarray:
    h, w = img.shape
    if abs(scale - 1.0) <= 0.02 and 0 <= (yi := round(y0f)) <= h - nh and 0 <= (xi := round(x0f)) <= w - nw:
        return img[yi : yi + nh, xi : xi + nw]
    ys, xs = (
        np.clip(y0f + np.arange(nh, dtype=np.float32) * scale, 0.0, h - 1.001),
        np.clip(x0f + np.arange(nw, dtype=np.float32) * scale, 0.0, w - 1.001),
    )
    y0, x0 = ys.astype(np.int32), xs.astype(np.int32)
    dy, dx = (ys - y0)[:, None], (xs - x0)[None, :]
    return (1.0 - dy) * (
        (1.0 - dx) * img[y0[:, None], x0[None, :]] + dx * img[y0[:, None], x0[None, :] + 1]
    ) + dy * ((1.0 - dx) * img[y0[:, None] + 1, x0[None, :]] + dx * img[y0[:, None] + 1, x0[None, :] + 1])


def _ncc(p: np.ndarray, tu: np.ndarray) -> float:
    f = p.reshape(-1)
    s1 = float(f.sum())
    v = float(np.dot(f, f)) - s1 * s1 / float(f.size)
    return float(np.dot(f, tu) / (v**0.5)) if v > 1e-8 else 0.0


def _matches(patch: np.ndarray, occupied: np.ndarray) -> bool:
    """Reject mismatched strokes while tolerating a cursor across a few letters."""
    floor = _q(patch, 0.15)
    visible = _NON_CAP & (occupied[:3].max(axis=0) < 0.15)
    if (
        not visible.any()
        or float(patch[2:, 58:61].mean()) - floor > 0.15
        or float(patch[:2, 0:8].max()) < 0.35
        or float(patch[:2, 61:68].max()) < 0.35
        or float((patch[0, visible] - floor > 0.42).mean()) > 0.08
        or float(patch[0, visible].mean()) - floor > 0.18
    ):
        return False

    scores = []
    bad = 0
    for start, left, right, ref in _SLOTS:
        glyph = patch[start:, left:right]
        score = _ncc(glyph, ref)
        if (
            score < 0.24
            and float(glyph.mean()) - floor >= 0.12
            and float(occupied[start:, left:right].mean()) < 0.08
        ):
            bad += 1
        scores.append(score)
    if bad > 1:
        return False
    for word, cutoff in ((scores[:9], 0.62), (scores[9:], 0.60)):
        strongest = sorted(word)[-7:]
        if strongest[0] < 0.45 or sum(strongest) < 7 * cutoff:
            return False
    return True


def _align(grid: np.ndarray) -> tuple[int, int] | None:
    # The inter-word gap fixes the approximate horizontal position. Refine it
    # by column correlation, then search a small neighborhood for stroke fit.
    profile = grid[3:10].mean(axis=0)
    dx = max(range(6), key=lambda x: float(np.dot(profile[x : x + _TW], _T_PROF)))
    dy = max(range(3), key=lambda y: _ncc(grid[y : y + 9, dx : dx + _TW], _T_FLAT))
    score, dx = max(
        (_ncc(grid[dy : dy + 9, x : x + _TW], _T_FLAT), x) for x in range(max(0, dx - 1), min(6, dx + 2))
    )
    return (dx, dy) if score >= 0.48 else None


def _verify(rgb: np.ndarray, cx: int, cy: int, scale: float) -> tuple[float, float] | None:
    h, w = rgb.shape[:2]
    ry, rx = max(12, round(15 * scale)), max(72, round(106 * scale))
    y0, y1, x0, x1 = max(0, cy - ry), min(h, cy + ry), max(0, cx - rx), min(w, cx + rx)
    ch, cw = y1 - y0, x1 - x0
    if ch < round(15 * scale) or cw < round(130 * scale):
        return None
    crop, cy_l = rgb[y0:y1, x0:x1], cy - y0
    mc = crop[max(0, cy_l - round(6 * scale)) : min(ch, cy_l + round(8 * scale)) : 2, ::4]
    mhi, mlo = (
        np.maximum(np.maximum(mc[..., 0], mc[..., 1]), mc[..., 2]),
        np.minimum(np.minimum(mc[..., 0], mc[..., 1]), mc[..., 2]),
    )
    mneu = mc[..., 1][(mhi - mlo) <= np.maximum(28, (mhi >> 2) + 6)]
    if mc.shape[0] * mc.shape[1] < 16 or mneu.size < max(10, round(12 * scale * scale)):
        return None
    bg, fg = _q(mc[..., 1], 0.25), _q(mneu, 0.96)
    if fg - bg < 34.0 or bg > 0.62 * fg or bg > 125.0:
        return None
    thr, thr2 = bg + 0.36 * (fg - bg), max(0.0, bg + 0.36 * (fg - bg) - 26.0)
    row_s = ((crop[:, ::2, 1] > thr) & (crop[:, ::2, 2] > thr2)).sum(axis=1)
    rs, re = _runs1d(row_s >= max(6, round(11 * scale)))
    band = max(
        (
            (int(row_s[a:bi].sum()), int(a), int(bi))
            for a, bi in zip(rs, re)
            if 4.3 * scale <= bi - a <= 10.5 * scale
        ),
        default=None,
    )
    if band is None:
        return None
    _, top, end = band
    # Tooltips can put a convincing name on either line. There should be
    # only a narrow hover border above and below a single world plate.
    if any(a != top and b - a > 3.4 * scale for a, b in zip(rs, re)):
        return None
    c0_r = max(0, top - max(2, round(2.2 * scale)))
    gm = (crop[c0_r:end, :, 1] > thr) & (crop[c0_r:end, :, 2] > thr2)
    cap_band, bh = gm[: top - c0_r], end - top
    col_s = gm[top - c0_r :].sum(axis=0)
    gs, ge = _runs1d(col_s <= int(0.14 * bh))
    m_l, m_r = round(50 * scale), round(65 * scale)
    gaps = sorted(
        (
            (gb - ga, 0.5 * (ga + gb))
            for ga, gb in zip(gs, ge)
            if max(2.0, 2.3 * scale) <= gb - ga <= 11.5 * scale
            and ga >= round(38 * scale)
            and (cw - gb) >= round(48 * scale)
            and int(col_s[max(0, ga - m_l) : ga].sum()) > 0.14 * bh * min(ga, m_l)
            and int(col_s[gb : min(cw, gb + m_r)].sum()) > 0.14 * bh * min(cw - gb, m_r)
        ),
        reverse=True,
    )
    if not gaps or not cap_band.size:
        return None
    sy0, sy1 = max(0, top - round(6 * scale)), min(ch, end + round(7 * scale))
    ink = is_sat = luma = None
    yc, sh = 0.5 * (top + end) - sy0, sy1 - sy0
    for _, gx in gaps[:2]:
        xl0 = gx - _GAP_X * scale
        if xl0 < -3 * scale or xl0 + _TW * scale > cw + 6 * scale:
            continue
        c1a, c1b, c2a, c2b = (
            max(0, int(xl0 - 2 * scale)),
            min(cw, int(xl0 + 10 * scale)),
            max(0, int(xl0 + 59 * scale)),
            min(cw, int(xl0 + 70 * scale)),
        )
        if (
            not cap_band[:, c1a:c1b].any()
            or not cap_band[:, c2a:c2b].any()
            or int(cap_band[0, c1b:c2a].sum()) > round(4 * scale)
            or int(cap_band[0, c2b : min(cw, int(xl0 + _TW * scale))].sum()) > round(15 * scale)
        ):
            continue
        if ink is None:
            sc = crop[sy0:sy1]
            hi, lo = (
                np.maximum(np.maximum(sc[..., 0], sc[..., 1]), sc[..., 2]),
                np.minimum(np.minimum(sc[..., 0], sc[..., 1]), sc[..., 2]),
            )
            chroma, luma = hi - lo, (sc[..., 0] >> 2) + (sc[..., 1] >> 1) + (sc[..., 2] >> 2)
            ink = np.clip((luma.astype(np.float32) - bg) / max(32.0, fg - bg), 0.0, 1.0) * (
                chroma <= np.maximum(28, (hi >> 2) + 6)
            )
            is_sat = (chroma > np.maximum(40, (hi >> 1) - (hi >> 3) + 10)).astype(np.float32)
        grid = _sample(ink, yc - 6.0 * scale, xl0 - 2.0 * scale, 11, _TW + 5, scale)
        delta = _align(grid)
        if delta is None:
            continue
        dx, dy = delta
        patch = grid[dy : dy + 9, dx : dx + _TW]
        xl, yt = xl0 + (dx - 2) * scale, yc + (dy - 6) * scale
        if not _matches(patch, _sample(is_sat, yt, xl, 9, _TW, scale)):
            continue
        p_fl = _q(patch, 0.15)
        bx0, bx1, by0, by1 = (
            max(0, round(xl)),
            min(cw, round(xl + _TW * scale)),
            max(0, round(yt + 2 * scale)),
            min(sh, round(yt + 9 * scale)),
        )
        below = ink[
            min(sh - 1, by1 + max(1, round(scale))) : min(sh, by1 + max(3, round(6.0 * scale))), bx0:bx1
        ]
        tx, ty = (x0 + xl + 0.5 * _TW * scale) / w, (y0 + sy0 + yt + 5.0 * scale) / h
        if by1 <= by0 or bx1 <= bx0:
            continue
        if (
            float((luma[by0:by1, bx0:bx1] < min(115.0, bg + 0.42 * (fg - bg))).mean()) < 0.30
            or (below.size and int((below.mean(axis=1) - p_fl > 0.20).sum()) >= max(3, round(3.0 * scale)))
            or (ty > 0.80 and not (0.28 < tx < 0.72))
        ):
            continue
        return float(tx), float(ty)
    return None


def gate_center(rgb: np.ndarray) -> tuple[float, float] | None:
    """Return the center of a legible gate plate in native RGB, in normalized coordinates."""
    h, w = rgb.shape[:2]
    if h < 360 or w < h:
        return None
    scale = h / 720.0
    sy, sx, y0, x0 = max(1, round(3 * scale)), max(1, round(4 * scale)), int(0.03 * h), int(0.02 * w)
    sub = rgb[y0 : int(0.87 * h) : sy, x0 : int(0.98 * w) : sx]
    ys, xs = np.nonzero(sub[..., 1] > 66)
    if xs.size < 11:
        return None
    px = sub[ys, xs]
    hi, lo = (
        np.maximum(np.maximum(px[:, 0], px[:, 1]), px[:, 2]),
        np.minimum(np.minimum(px[:, 0], px[:, 1]), px[:, 2]),
    )
    neu = (hi - lo) <= np.maximum(28, (hi >> 2) + 8)
    xs, ys = xs[neu], ys[neu]
    if xs.size < 11:
        return None
    sp = np.flatnonzero((ys[1:] != ys[:-1]) | ((xs[1:] - xs[:-1]) > 22.0 * scale / sx)) + 1
    starts, ends = np.empty(sp.size + 1, dtype=np.intp), np.empty(sp.size + 1, dtype=np.intp)
    starts[0], starts[1:], ends[:-1], ends[-1] = 0, sp, sp, xs.size
    lens = ends - starts
    keep = lens >= max(6, round(15.0 * scale / sx))
    starts, ends, lens = starts[keep], ends[keep] - 1, lens[keep]
    span = xs[ends] - xs[starts] + 1
    widths = span * sx / scale
    hits = np.flatnonzero((widths >= 112.0) & (widths <= 215.0) & (lens <= span * 0.85))
    seen = []
    for i in hits[np.argsort(np.abs(widths[hits] - _TW))][:28]:
        cx, cy = x0 + int((xs[starts[i]] + xs[ends[i]]) * sx // 2), y0 + int(ys[starts[i]] * sy)
        if any(abs(cx - px0) < 28 * scale and abs(cy - py0) < 5 * scale for px0, py0 in seen):
            continue
        seen.append((cx, cy))
        if (xy := _verify(rgb, cx, cy, scale)) is not None:
            return xy
        if len(seen) >= 10:
            break
    return None
