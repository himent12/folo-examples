"""Revisit short stretches of a discovered route using only corner-map walls."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile, ZipFile

import numpy as np
from live_poe2_capture import correlate_peak, correlate_spectra, cv2, unit_spectrum

if TYPE_CHECKING:
    from live_poe2_path import MapRoute


_SIDE = 183
_FFT_FULL = (192, 192)
_FFT_COARSE = (96, 96)
_COARSE_MIN_PEAK = 0.18
_COARSE_TOP_K = 12


@dataclass(frozen=True)
class Fix:
    """Position on the recorded map, in pixels, and index along the simplified path."""

    xy: tuple[float, float]
    index: int
    confidence: float
    missed: int = 0


_K3 = np.ones((3, 3), dtype=np.uint8)


def _spread(mask: np.ndarray) -> np.ndarray:
    """One-pixel dilation without wrapping around the minimap edges."""
    if cv2 is not None:
        return cv2.dilate(mask.view(np.uint8), _K3, borderType=cv2.BORDER_CONSTANT, borderValue=0).view(bool)
    across = mask.copy()
    across[:, 1:] |= mask[:, :-1]
    across[:, :-1] |= mask[:, 1:]
    out = across.copy()
    out[1:] |= across[:-1]
    out[:-1] |= across[1:]
    return out


def _downsample2(mask: np.ndarray) -> np.ndarray:
    """2x2 area-binned downsampling of a 183x183 wall mask to 92x92 float32."""
    padded = np.zeros((184, 184), dtype=np.float32)
    padded[:_SIDE, :_SIDE] = mask
    return padded.reshape(92, 2, 92, 2).sum(axis=(1, 3))


def _unit_fft(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray | None:
    """Windowed unit-normalized 2D spectrum for phase correlation."""
    return unit_spectrum(arr, shape)


def _correlate_fft(
    cur_spec: np.ndarray, ref_fft: np.ndarray, shape: tuple[int, int]
) -> tuple[tuple[float, float], float]:
    """Phase-correlation shift and peak from pre-normalized spectra."""
    return correlate_spectra(cur_spec, ref_fft, shape)


def _overlap_f1(
    walls: np.ndarray,
    walls_dil: np.ndarray,
    ref_walls: np.ndarray,
    ref_dil: np.ndarray,
    dx: float,
    dy: float,
) -> float:
    """1px-dilated wall overlap F1 in the shared crop region for shift (dx, dy)."""
    ix, iy = round(dx), round(dy)
    if abs(ix) >= _SIDE - 10 or abs(iy) >= _SIDE - 10:
        return 0.0
    sx0, sx1 = max(0, -ix), min(_SIDE, _SIDE - ix)
    sy0, sy1 = max(0, -iy), min(_SIDE, _SIDE - iy)
    rx0, rx1 = sx0 + ix, sx1 + ix
    ry0, ry1 = sy0 + iy, sy1 + iy
    wa = walls[sy0:sy1, sx0:sx1]
    wb = ref_walls[ry0:ry1, rx0:rx1]
    na = int(np.count_nonzero(wa))
    nb = int(np.count_nonzero(wb))
    if na < 20 or nb < 20:
        return 0.0
    prec = int(np.count_nonzero(wa & ref_dil[ry0:ry1, rx0:rx1])) / na
    rec = int(np.count_nonzero(wb & walls_dil[sy0:sy1, sx0:sx1])) / nb
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0


def _segment_clear(walls: np.ndarray, dx: float, dy: float) -> bool:
    """Return True when the short chord from the pin to (dx, dy) does not cross a wall."""
    steps = max(2, math.ceil(math.hypot(dx, dy) * 2.0))
    t = np.linspace(0.0, 1.0, steps + 1)
    xs = np.rint(91.0 + dx * t).astype(int)
    ys = np.rint(91.0 + dy * t).astype(int)
    inside = (xs >= 0) & (xs < _SIDE) & (ys >= 0) & (ys < _SIDE)
    return not bool(walls[ys[inside], xs[inside]].any())


class MapTrail:
    """Match a previously walked path in either direction, without storing gameplay pixels.

    A reminder of the route is useful on a fully explored map where there is
    no fog boundary. Never treat a coordinate from a different layout as
    current. Each localization must agree with spatial wall overlap and
    either multiple wall observations or a recent strong fix plus travel.
    """

    @classmethod
    def load(cls, path: Path, *, reverse: bool = False) -> MapTrail:
        """Open a local NumPy archive of wall landmarks. Only numeric arrays are accepted."""
        try:
            with ZipFile(path) as archive:
                limit = 4096 * (_SIDE * _SIDE + 16) + 1024
                if sum(member.file_size for member in archive.infolist()) > limit:
                    raise ValueError("trail is too large")
                with archive.open("path.npy") as points, archive.open("masks.npy") as walls:
                    xy = np.lib.format.read_array(points, allow_pickle=False)
                    masks = np.lib.format.read_array(walls, allow_pickle=False)
            if xy.ndim != 2 or xy.dtype.kind not in "fiu" or masks.dtype != np.bool_:
                raise ValueError("expected numeric positions and boolean wall masks")
            return cls(xy, masks, reverse=reverse)
        except (BadZipFile, EOFError, KeyError, OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"cannot read map trail {path}: {exc}") from exc

    @classmethod
    def record(cls, path: Path, routes: Iterable[MapRoute]) -> None:
        """Save just the relative path and wall masks. Avoid overwriting a recording."""
        xy, masks = cls._landmarks(routes)
        if len(xy) < 2:
            raise ValueError("no movement in map trail")
        with path.open("xb") as sink:
            np.savez_compressed(sink, path=xy, masks=masks)

    @classmethod
    def from_routes(cls, routes: Iterable[MapRoute], *, reverse: bool = False) -> MapTrail:
        """Build a guide from consecutive corner-map samples in one area."""
        return cls(*cls._landmarks(routes), reverse=reverse)

    @staticmethod
    def _landmarks(routes: Iterable[MapRoute]) -> tuple[np.ndarray, np.ndarray]:
        """Build a return route from consecutive plan_route samples in the same area.

        Only wall masks and displacements are kept. Start a fresh series after
        losing the pin, zoning or missing a displacement, since joining the two
        sides of an unobserved gap could create a shortcut through a wall.
        """
        position = np.zeros(2)
        points: list[np.ndarray] = []
        walls: list[np.ndarray] = []
        last = None
        for sample in routes:
            if last is not None:
                if sample.shift is None or not math.hypot(*sample.shift) <= 17:
                    raise ValueError("lost the route between consecutive map samples")
                position += sample.shift
            if not points or math.hypot(*(position - points[-1])) >= 4:
                if len(points) >= 4096:
                    raise ValueError("trail exceeds 4096 landmarks")
                points.append(position.copy())
                walls.append(sample.walls)
            last = sample
        if not points:
            raise ValueError("no trail samples")
        if last is not None and len(points) < 4096 and math.hypot(*(position - points[-1])) >= 1:
            points.append(position)
            walls.append(last.walls)
        xy, masks = np.array(points), np.asarray(walls, dtype=bool)
        if (
            masks.shape[1:] != (_SIDE, _SIDE)
            or np.max(np.linalg.norm(np.diff(xy, axis=0), axis=1), initial=0) > 17
        ):
            raise ValueError("inconsistent or discontinuous trail")
        return xy, masks

    def __init__(self, points: np.ndarray, walls: np.ndarray, *, reverse: bool = False):
        points = np.asarray(points, dtype=np.float64)
        walls = np.asarray(walls, dtype=bool)
        n = len(points)
        if not 2 <= n <= 4096 or points.shape != (n, 2) or walls.shape != (n, _SIDE, _SIDE):
            raise ValueError("expected ordered points and one canonical wall mask per point")
        if not np.isfinite(points).all() or np.max(np.linalg.norm(np.diff(points, axis=0), axis=1)) > 17:
            raise ValueError("discontinuous trail")
        # Collapse loops only at actual revisits. Close parallel paths on
        # opposite sides of a ridge have a wall between them and stay separate.
        keep = [0]
        i = 0
        while i < n - 1:
            d = points[i + 1 :] - points[i]
            near = np.flatnonzero((d * d).sum(1) < 6.8**2)
            jump = 0
            for cand in near[::-1]:
                if cand == 0 or _segment_clear(walls[i], float(d[cand, 0]), float(d[cand, 1])):
                    jump = int(cand)
                    break
            i += 1 + jump
            keep.append(i)
        if reverse:
            keep.reverse()
        self.points = points[keep].copy()
        self.distance = np.cumsum(np.r_[0, np.linalg.norm(np.diff(self.points, axis=0), axis=1)])
        # Retain dense references (~19px spacing, up to 72) plus sharp-turn corners
        # so long paths and 90-degree turns retain multi-reference overlap.
        n_steps = min(72, max(4, math.ceil(self.distance[-1] / 19)))
        steps = np.linspace(0, self.distance[-1], n_steps)
        key_list = np.unique(np.searchsorted(self.distance, steps)).tolist()
        if len(self.points) >= 3:
            diffs = np.diff(self.points, axis=0)
            norms = np.linalg.norm(diffs, axis=1)
            for idx in range(1, len(self.points) - 1):
                if norms[idx - 1] > 1e-6 and norms[idx] > 1e-6:
                    cos_a = float(np.dot(diffs[idx - 1], diffs[idx]) / (norms[idx - 1] * norms[idx]))
                    if cos_a < 0.57 and all(
                        abs(self.distance[idx] - self.distance[k]) >= 8.0 for k in key_list
                    ):
                        key_list.append(idx)
                        if len(key_list) >= 80:
                            break
        keys = np.array(sorted(set(key_list)), dtype=int)
        self.keys = keys
        self.walls = walls[np.array(keep)[keys]].copy()
        self.refs = self.points[keys]

        self._ref_fft = [_unit_fft(w, _FFT_FULL) for w in self.walls]
        self._ref_fft_c = [_unit_fft(_downsample2(w), _FFT_COARSE) for w in self.walls]
        self._ref_dil = [_spread(w) for w in self.walls]

    def _select_index(self, xy: np.ndarray, previous: Fix | None) -> int:
        """Select nearest point index, preserving branch continuity across close parallel corridors."""
        d2 = ((self.points - xy) ** 2).sum(1)
        best_global = int(np.argmin(d2))
        if previous is None:
            return best_global
        prev_dist = self.distance[previous.index]
        path_delta = np.abs(self.distance - prev_dist)
        window = np.flatnonzero(path_delta <= 32.0)
        if not window.size:
            return best_global
        local_dists = np.sqrt(d2[window])
        local_idx = int(window[int(np.argmin(local_dists + 0.12 * path_delta[window]))])
        local_d = math.sqrt(float(d2[local_idx]))
        global_d = math.sqrt(float(d2[best_global]))
        if local_d <= 14.0 and local_d <= global_d + 4.5:
            return local_idx
        return best_global

    def _eval_slots(
        self,
        slots: list[int],
        cur_spec: np.ndarray,
        walls: np.ndarray,
        walls_dil: np.ndarray | None,
        *,
        min_peak: float,
        min_f1: float,
        prediction: np.ndarray | None = None,
        tight_gate: float = 4.0,
        early_peak: float = 0.17,
        early_f1: float = 0.52,
    ) -> tuple[list[tuple[float, np.ndarray, float]], list[tuple[float, np.ndarray, float]], np.ndarray | None]:
        """Evaluate candidate reference slots with spatial overlap verification."""
        tight: list[tuple[float, np.ndarray, float]] = []
        verified: list[tuple[float, np.ndarray, float]] = []
        for slot in slots:
            rf = self._ref_fft[slot]
            if rf is None:
                continue
            (dx, dy), peak = _correlate_fft(cur_spec, rf, _FFT_FULL)
            if peak < min_peak or math.hypot(dx, dy) > 60.0:
                continue
            if walls_dil is None:
                walls_dil = _spread(walls)
            f1 = _overlap_f1(walls, walls_dil, self.walls[slot], self._ref_dil[slot], dx, dy)
            if f1 < min_f1:
                continue
            pos = self.refs[slot] + (dx, dy)
            verified.append((peak, pos, f1))
            if prediction is not None and math.hypot(*(pos - prediction)) <= tight_gate:
                tight.append((peak, pos, f1))
                if peak >= early_peak and f1 >= early_f1:
                    break
        return tight, verified, walls_dil

    def locate(
        self,
        walls: np.ndarray,
        previous: Fix | None,
        shift: tuple[float, float] | None,
        *,
        cur_fft: np.ndarray | None = None,
    ) -> Fix | None:
        """Match local references with spatial verification, stale-shift recovery, and coarse-to-fine cold search."""
        if walls.shape != (_SIDE, _SIDE) or int(np.count_nonzero(walls)) < 75:
            return None

        prediction = None
        if previous is not None and shift is not None and math.hypot(*shift) < 18.0:
            prediction = np.array(previous.xy, dtype=np.float64) + shift

        cur_spec: np.ndarray | None = cur_fft
        walls_dil: np.ndarray | None = None

        if previous is not None:
            # Query refs nearest to both prediction and previous.xy so a stale shift
            # never hides the true local references.
            seen: set[int] = set()
            local_slots: list[int] = []
            anchors = (
                [prediction, np.array(previous.xy, dtype=np.float64)]
                if prediction is not None
                else [np.array(previous.xy, dtype=np.float64)]
            )
            for anchor in anchors:
                for slot in np.argsort(((self.refs - anchor) ** 2).sum(1))[:4]:
                    s = int(slot)
                    if s not in seen:
                        seen.add(s)
                        local_slots.append(s)
                    if len(local_slots) >= 5:
                        break
                if len(local_slots) >= 5:
                    break

            if cur_spec is None:
                cur_spec = _unit_fft(walls, _FFT_FULL)
                if cur_spec is None:
                    return None

            tight_gate = 4.0 + 2.5 * previous.missed
            tight, verified, walls_dil = self._eval_slots(
                local_slots,
                cur_spec,
                walls,
                walls_dil,
                min_peak=0.115,
                min_f1=0.46,
                prediction=prediction,
                tight_gate=tight_gate,
            )
            if tight:
                tight.sort(key=lambda v: v[0], reverse=True)
                best, xy, _ = tight[0]
                index = self._select_index(xy, previous)
                if math.hypot(*(self.points[index] - xy)) <= 42.0:
                    return Fix(tuple(map(float, xy)), index, best)

            # Stale/corrupted shift recovery: accept a verified local consensus near
            # previous.xy without poisoning dead-reckoning or falling back to a full scan.
            max_travel = 22.0 + 6.0 * previous.missed
            near_prev = [c for c in verified if math.hypot(*(c[1] - previous.xy)) <= max_travel]
            if near_prev:
                near_prev.sort(key=lambda v: v[0], reverse=True)
                best, xy, best_f1 = near_prev[0]
                competing = any(
                    pk >= 0.90 * best and math.hypot(*(pos - xy)) >= 10.0 for pk, pos, _ in near_prev
                )
                support = [pos for _, pos, _ in near_prev if math.hypot(*(pos - xy)) < 4.0]
                if not competing and (
                    (len(support) >= 2 and best >= 0.145 and best_f1 >= 0.48)
                    or (best >= 0.22 and best_f1 >= 0.56)
                ):
                    med_xy = np.median(np.stack(support), axis=0) if len(support) >= 2 else xy
                    index = self._select_index(med_xy, previous)
                    if math.hypot(*(self.points[index] - med_xy)) <= 42.0:
                        return Fix(tuple(map(float, med_xy)), index, best)

            if prediction is not None and previous.missed < 2:
                dr_index = self._select_index(prediction, previous)
                if math.hypot(*(self.points[dr_index] - prediction)) <= 42.0:
                    return Fix(tuple(map(float, prediction)), dr_index, 0.0, previous.missed + 1)
                return None

            if prediction is not None:
                return None

        # Cold-start search: coarse 96x96 screening + 192x192 refinement on top-K refs.
        n_refs = len(self.refs)
        if n_refs > _COARSE_TOP_K:
            cur_c = _unit_fft(_downsample2(walls), _FFT_COARSE)
            if cur_c is None:
                return None
            coarse_peaks = np.zeros(n_refs, dtype=np.float32)
            for slot, rfc in enumerate(self._ref_fft_c):
                if rfc is not None:
                    coarse_peaks[slot] = correlate_peak(cur_c, rfc, _FFT_COARSE)
            if float(coarse_peaks.max()) < _COARSE_MIN_PEAK:
                return None
            order = np.argsort(-coarse_peaks)[:_COARSE_TOP_K].tolist()
        else:
            order = list(range(n_refs))

        if cur_spec is None:
            cur_spec = _unit_fft(walls, _FFT_FULL)
            if cur_spec is None:
                return None

        _, candidates, _ = self._eval_slots(
            order,
            cur_spec,
            walls,
            walls_dil,
            min_peak=0.115,
            min_f1=0.48,
        )
        if not candidates:
            return None
        candidates.sort(key=lambda v: v[0], reverse=True)
        best, xy, _ = candidates[0]
        if best < 0.145:
            return None
        # Reject geometrically ambiguous cold matches (e.g. identical parallel corridors).
        if any(pk >= 0.90 * best and math.hypot(*(pos - xy)) >= 10.0 for pk, pos, _ in candidates):
            return None
        support = [pos for _, pos, _ in candidates if math.hypot(*(pos - xy)) < 4.0]
        if len(support) < 2:
            return None
        med_xy = np.median(np.stack(support), axis=0)
        index = self._select_index(med_xy, None)
        if math.hypot(*(self.points[index] - med_xy)) <= 42.0:
            return Fix(tuple(map(float, med_xy)), index, best)
        return None

    def arrived(self, fix: Fix) -> bool:
        """Require both proximity and progress along the trace."""
        return (
            self.distance[-1] - self.distance[fix.index] <= 12 and math.hypot(*(self.points[-1] - fix.xy)) < 7
        )

    def aim(self, fix: Fix, lookahead: int = 23) -> tuple[int, int]:
        """Return a point a short walk ahead, never a straight-line key command."""
        step = self.distance[fix.index] + lookahead
        i = min(len(self.points) - 1, int(np.searchsorted(self.distance, step)))
        displacement = self.points[i] - fix.xy
        return round(float(displacement[0])), round(float(displacement[1]))

    def footsteps(self, fix: Fix) -> np.ndarray | None:
        """Mark a narrow passage at locations we have already traversed.

        The checkpoint name and the pin can overlay an actual open path.
        Mark only a thin tube around nearby verified steps. Never connect
        the pin to the trail by clearing unseen ground in between.
        """
        if fix.missed or fix.confidence < 0.16:
            return None
        i = fix.index
        near = self.points[max(i - 2, 0) : i + 8] - fix.xy
        if np.hypot(*(self.points[i] - fix.xy)) > 7.0:
            return None
        # Sample the walk at subpixel intervals. Long gaps aren't reliable.
        delta = np.diff(near, axis=0)
        short = (delta * delta).sum(1) < 8.5**2
        samples = near[:-1][short, None] + delta[short, None] * np.linspace(0, 1, 10)[None, :, None]
        x, y = np.rint(samples.reshape(-1, 2)).astype(int).T + 91
        inside = (x >= 0) & (x < _SIDE) & (y >= 0) & (y < _SIDE)
        walked = np.zeros((_SIDE, _SIDE), dtype=bool)
        walked[y[inside], x[inside]] = True
        return walked
