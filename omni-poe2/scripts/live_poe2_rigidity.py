"""Avoid repeated strikes on the Riverbank's fallen enemies and static scenery.

Use only the current and previous scans. Compare movement inside the target
against a ring of nearby terrain, allowing for camera motion and torch light.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from live_poe2_capture import cv2

Vec = tuple[float, float]
# (minimum, preferred, maximum) seconds. Keep the usual fast-scan samples,
# but allow two different baselines on a 4 Hz stream with some jitter.
_NEAR = (0.06, 0.14, 0.30)
_OLDER = (0.20, 0.28, 0.60)
_SHIFTS: tuple[Vec, ...] = ((0.0, 0.0), (-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5))
_RX_IN, _RY_IN, _RX_OUT, _RY_OUT = 7, 10, 15, 17
_SL_IN = (slice(_RY_OUT - _RY_IN, _RY_OUT + _RY_IN), slice(_RX_OUT - _RX_IN, _RX_OUT + _RX_IN))
_MASK_IN = np.zeros((2 * _RY_OUT, 2 * _RX_OUT), dtype=bool)
_MASK_IN[_SL_IN] = True
_MASK_RG = ~_MASK_IN


def _dist(a: Vec, b: Vec, aspect: float) -> float:
    return math.hypot((a[0] - b[0]) * aspect, a[1] - b[1])


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a - a.mean(), b - b.mean()
    return float((aa * bb).sum() / (math.sqrt(float((aa * aa).sum() * (bb * bb).sum())) + 1e-6))


def _patch_rigidity(
    g_prev: np.ndarray, g_cur: np.ndarray, xy: Vec, shift_px: Vec
) -> tuple[float, float, float, float, float] | None:
    """Return illumination-invariant inner-vs-ring rigidity `(ncc_in, ncc_ring, dncc, gncc, in_res)`."""
    h, w = g_cur.shape
    cx, cy = round(xy[0] * w), round(xy[1] * h)
    x0, x1, y0, y1 = cx - _RX_OUT, cx + _RX_OUT, cy - _RY_OUT, cy + _RY_OUT
    if x0 < 2 or x1 > w - 2 or y0 < 2 or y1 > h - 2:
        return None
    pc = g_cur[y0:y1, x0:x1].astype(np.float32)
    pc_rg, pc_rg_m = pc[_MASK_RG], float(pc[_MASK_RG].mean())
    best_err, best_pp, (dx, dy) = 1e18, None, shift_px
    ph, pw = 2 * _RY_OUT, 2 * _RX_OUT
    by0, bx0 = float(y0) - float(dy), float(x0) - float(dx)
    for ox, oy in _SHIFTS:
        sx0, sy0 = bx0 - ox, by0 - oy
        if sx0 < 1.0 or sx0 + pw - 1.0 >= w - 2.0 or sy0 < 1.0 or sy0 + ph - 1.0 >= h - 2.0:
            continue
        ix0, iy0 = math.floor(sx0), math.floor(sy0)
        wx, wy = float(sx0 - ix0), float(sy0 - iy0)
        w00 = np.float32((1.0 - wx) * (1.0 - wy))
        w01 = np.float32(wx * (1.0 - wy))
        w10 = np.float32((1.0 - wx) * wy)
        w11 = np.float32(wx * wy)
        cand = (
            g_prev[iy0 : iy0 + ph, ix0 : ix0 + pw] * w00
            + g_prev[iy0 : iy0 + ph, ix0 + 1 : ix0 + pw + 1] * w01
            + g_prev[iy0 + 1 : iy0 + ph + 1, ix0 : ix0 + pw] * w10
            + g_prev[iy0 + 1 : iy0 + ph + 1, ix0 + 1 : ix0 + pw + 1] * w11
        )
        cr = cand[_MASK_RG]
        err = float(np.abs(pc_rg - cr * (pc_rg_m / max(5.0, float(cr.mean())))).mean())
        if err < best_err:
            best_err, best_pp = err, cand
    if best_pp is None:
        return None
    in_c, in_p = pc[_MASK_IN], best_pp[_MASK_IN]
    ncc_in, ncc_rg = _ncc(in_c, in_p), _ncc(pc_rg, best_pp[_MASK_RG])
    ic, ip = pc[_SL_IN], best_pp[_SL_IN] * np.float32(float(in_c.mean()) / max(5.0, float(in_p.mean())))
    if cv2 is not None:
        ip_c = np.ascontiguousarray(ip, dtype=np.float32)
        hi_nb = cv2.dilate(ip_c, None, borderType=cv2.BORDER_REPLICATE)
        lo_nb = cv2.erode(ip_c, None, borderType=cv2.BORDER_REPLICATE)
        in_res = float(np.maximum(0.0, np.maximum(ic - hi_nb, lo_nb - ic)).mean())
    else:
        pad, (ih, iw) = np.pad(ip, 1, mode="edge"), ic.shape
        nb = [pad[r : r + ih, c : c + iw] for r in range(3) for c in range(3)]
        in_res = float(
            np.maximum(0.0, np.maximum(ic - np.maximum.reduce(nb), np.minimum.reduce(nb) - ic)).mean()
        )
    gxc, gyc, gxp, gyp = (
        ic[:, 2:] - ic[:, :-2],
        ic[2:, :] - ic[:-2, :],
        ip[:, 2:] - ip[:, :-2],
        ip[2:, :] - ip[:-2, :],
    )
    gncc = float(
        ((gxc * gxp).sum() + (gyc * gyp).sum())
        / (
            math.sqrt(
                float((gxc * gxc).sum() + (gyc * gyc).sum()) * float((gxp * gxp).sum() + (gyp * gyp).sum())
            )
            + 1e-6
        )
    )
    return ncc_in, ncc_rg, ncc_rg - ncc_in, gncc, in_res


@dataclass(frozen=True)
class SceneHistory:
    """A bounded, immutable scan history. A discarded scan cannot move the committed map."""

    frames: tuple[tuple[float, np.ndarray, float, float], ...] = ()
    kills: tuple[tuple[Vec, float], ...] = ()
    live: tuple[tuple[Vec, float], ...] = ()
    still: tuple[tuple[Vec, float], ...] = ()

    def step(
        self,
        gray: np.ndarray,
        now: float,
        shift: Vec,
        aspect: float,
        kill: Vec | None,
        observed: tuple[Vec, ...],
    ) -> SceneHistory:
        """Move prior evidence by the already measured camera translation."""
        h, w = gray.shape
        dx, dy = shift
        frames = tuple(
            (t, g, x + dx * w, y + dy * h) for t, g, x, y in self.frames[-9:] if 0 < now - t <= _OLDER[2]
        )
        kills = [
            ((x + dx, y + dy), t)
            for (x, y), t in self.kills
            if 0 < now - t < 15 and -0.15 <= x + dx <= 1.15 and -0.15 <= y + dy <= 1.15
        ]
        live = [((x + dx, y + dy), t) for (x, y), t in self.live if 0 < now - t < 0.55]
        if kill:
            kills = [(xy, t) for xy, t in kills if _dist(kill, xy, aspect) > 0.04]
            kills.append((kill, now))
            live = [(xy, t) for xy, t in live if _dist(kill, xy, aspect) > 0.095]
        for pos in observed:
            live = [(xy, t) for xy, t in live if _dist(pos, xy, aspect) > 0.04]
            live.append((pos, now))
        # Keep a small camera-relative history of failed close inspections.
        # A new health bar or outline at that location invalidates it at once.
        still = []
        for (x, y), stamp in self.still:
            new = (x + dx, y + dy)
            if (
                0 < now - stamp <= 6
                and 0 <= new[0] <= 1
                and 0 <= new[1] <= 1
                and all(_dist(new, pos, aspect) > 0.10 for pos in observed)
            ):
                still.append((new, stamp))
        return SceneHistory(
            frames + ((now, gray, 0.0, 0.0),), tuple(kills[-8:]), tuple(live[-8:]), tuple(still)
        )

    def inspected(self, xy: Vec) -> SceneHistory:
        """Remember a rigid patch on this scan. Only distinct scans can confirm it."""
        return replace(self, still=self.still[-15:] + ((xy, self.frames[-1][0]),))

    def grave_age(self, xy: Vec, aspect: float, radius: float = 0.095) -> float:
        """Age of the newest nearby kill in seconds, or infinity at a live or unmarked spot."""
        if not self.kills or not self.frames or any(_dist(xy, p, aspect) < 0.075 for p, _ in self.live):
            return math.inf
        now = self.frames[-1][0]
        for pos, stamp in reversed(self.kills):
            if _dist(xy, pos, aspect) < radius:
                return now - stamp
        return math.inf

    def stationary(self, xy: Vec, aspect: float) -> bool:
        """Require two distinct, recent measurements at the same point on the ground."""
        newest = None
        for pos, stamp in reversed(self.still):
            if _dist(xy, pos, aspect) < 0.072:
                if newest is not None and 0.06 <= newest - stamp <= 0.60:
                    return True
                newest = stamp
        return False

    def _lag(self, lo: float, mid: float, hi: float, skip: int = -1) -> int:
        """Choose the closest valid prior scan at this lag, without counting it twice."""
        now = self.frames[-1][0]
        offsets = (
            (abs(now - t - mid), i)
            for i, (t, _, _, _) in enumerate(self.frames[:-1])
            if i != skip and lo <= now - t <= hi
        )
        return min(offsets, default=(0, -1))[1]

    def _baseline(
        self,
        xy: Vec,
        lo: float,
        mid: float,
        hi: float,
        skip: int = -1,
    ) -> tuple[int, tuple[float, float, float, float, float] | None]:
        index = self._lag(lo, mid, hi, skip)
        if index < 0:
            return -1, None
        _, prev, dx, dy = self.frames[index]
        return index, _patch_rigidity(prev, self.frames[-1][1], xy, (dx, dy))

    def static_contact(self, xy: Vec, aspect: float) -> bool:
        """Veto a first swing when a raised prop moves slightly differently from the floor.

        Match its texture within two pixels of the ground prediction at two lags.
        Never use this weaker check to suppress movement toward an idle opponent.
        """
        if len(self.frames) < 3 or any(_dist(xy, p, aspect) < 0.075 for p, _ in self.live):
            return False
        near = self._lag(*_NEAR)
        older = self._lag(*_OLDER, near)
        if near < 0 or older < 0:
            return False
        gray = self.frames[-1][1]
        h, w = gray.shape
        x, y = round(xy[0] * w), round(xy[1] * h)
        if not (6 <= x <= w - 6 and 11 <= y <= h - 11):
            return False
        patch = gray[y - 11 : y + 11, x - 6 : x + 6].astype(np.float32)
        patch -= patch.mean()
        energy = float((patch * patch).sum())
        if energy < 6**2 * patch.size:
            return False
        for index, cutoff in ((near, 0.84), (older, 0.77)):
            _, prev, dx, dy = self.frames[index]
            u, v = x - round(dx), y - round(dy)
            if not (8 <= u <= w - 8 and 13 <= v <= h - 13):
                return False
            region = prev[v - 13 : v + 13, u - 8 : u + 8].astype(np.float32)
            windows = np.lib.stride_tricks.sliding_window_view(region, patch.shape)
            centered = windows - windows.mean(axis=(-2, -1), keepdims=True)
            dot = np.einsum("ijkl,kl->ij", centered, patch)
            norms = np.sqrt(energy * np.einsum("ijkl,ijkl->ij", centered, centered))
            if not np.any((norms > 0) & (dot >= cutoff * norms)):
                return False
        return True

    def inspect_approach(
        self,
        boxes: list[tuple[float, float, Vec]],
        aspect: float,
        motion: tuple[Vec, ...],
    ) -> SceneHistory:
        """Check up to three proposals before the approaching hero can cover the ground."""
        if len(self.frames) < 3 or not boxes:
            return self
        checked: list[Vec] = []
        history = self
        for _, dist, xy in sorted(boxes, reverse=True):
            if len(checked) == 3:
                break
            if any(_dist(xy, p, aspect) < 0.055 for p in checked):
                continue
            checked.append(xy)
            if any(_dist(xy, p, aspect) < 0.075 for p, _ in self.live):
                continue
            index, near = self._baseline(xy, *_NEAR)
            if near is None:
                continue
            ncc, _, delta, grad, error = near
            # Genuine motion away from the hero can overturn a static classification.
            # In melee, the hero's own animation can hide the original patch.
            if dist >= 0.16 and ncc < 0.60 and delta > 0.12 and grad < 0.50:
                history = replace(
                    history, still=tuple((p, t) for p, t in history.still if _dist(xy, p, aspect) > 0.085)
                )
                continue
            if ncc < 0.84 or grad < 0.80 or error > 1.15 or delta > 0.05:
                continue
            if any(_dist(xy, p, aspect) < 0.065 for p in motion):
                continue
            _, older = self._baseline(xy, *_OLDER, index)
            if (
                older is not None
                and older[0] >= 0.80
                and older[3] >= 0.72
                and older[2] <= 0.04
                and older[4] <= 1.50
            ):
                history = history.inspected(xy)
        return history

    def rigid(self, xy: Vec, aspect: float, *, stale: bool, inspected: bool = False) -> bool:
        """Test a model-only target. Never override a bar, outline, or recent live cue."""
        if not self.frames:
            return False
        if any(_dist(xy, p, aspect) < 0.075 for p, _ in self.live):
            return False
        grave_age = self.grave_age(xy, aspect)
        if grave_age < 3.5:
            return True

        index, near = self._baseline(xy, *_NEAR)
        if near is None:
            return False
        ncc, _, delta, grad, error = near
        if math.isfinite(grave_age) and ncc >= 0.70 and grad >= 0.62 and delta <= 0.08:
            return True
        if ncc < 0.74 or grad < 0.70 or error > 1.4 or delta > 0.06:
            return False
        # Requiring two baselines lets a living but briefly still enemy move.
        _, older = self._baseline(xy, *_OLDER, index)
        if older is None:
            if inspected and ncc >= 0.92 and grad >= 0.90 and error <= 0.9 and delta <= 0.03:
                return True
            return stale and ncc >= 0.85 and grad >= 0.80 and error <= 1.2 and delta <= 0.05
        return older[2] <= 0.05 and older[3] >= 0.45
