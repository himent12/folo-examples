"""Find a traversable route on the game's corner map using its player pin and wall outlines."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from live_poe2_capture import (
    correlate_spectra,
    cv2,
    phase_correlate_numpy,
    unit_spectrum,
)
from live_poe2_trail import Fix, MapTrail
from PIL import Image

_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = np.ones((5, 5), dtype=np.uint8)
_FFT_MAP = (192, 192)

Vec = tuple[float, float]
# Canonical square, 3 pixels per planning cell. The pin is centered on cell (30, 30).
_SIDE = 183
_CENTER = 91
_C = _CENTER // 3
_SIZE = _SIDE // 3
_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
_EDGES = tuple((dx * _SIZE + dy, dx * _SIZE, dy, 1.414 if dx and dy else 1.0) for dx, dy in _DIRS)
_OFFSETS = tuple((x, y, math.hypot(x, y)) for x in range(-_C, _C + 1) for y in range(-_C, _C + 1))


@dataclass(frozen=True)
class MapRoute:
    """A local path, recent trail in map pixels relative to the pin, and the last observed walls."""

    heading: Vec | None
    goal: Vec | None
    walls: np.ndarray
    trail: tuple[Vec, ...]
    shift: Vec | None
    clearance: tuple[int, ...]
    # Last confirmed edge, in map pixels relative to the current pin.
    frontier: Vec | None = None
    fix: Fix | None = None
    _walls_fft_cache: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False, compare=False)


def clearance_in(route: MapRoute, heading: Vec) -> int:
    """Return free cells along a keyboard direction."""
    return route.clearance[round(math.atan2(heading[1], heading[0]) * 4 / math.pi) % 8]


def open_detour(route: MapRoute, blocked: Vec, tried: list[Vec]) -> Vec | None:
    """Choose a different open corridor, even if the only way out is backwards."""
    choices = []
    for (dx, dy), distance in zip(_DIRS, route.clearance):
        length = math.hypot(dx, dy)
        v = dx / length, dy / length
        forward = v[0] * blocked[0] + v[1] * blocked[1]
        if distance >= 2 and forward < 0.9 and v not in tried:
            choices.append((min(distance, 10) + 3 * forward, v))
    return max(choices)[1] if choices else None


def _crop(rgb: np.ndarray) -> tuple[np.ndarray, bool] | None:
    """Locate the small orange cross. Full-resolution pixels are essential for the thin walls."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    h, w = rgb.shape[:2]
    if h < 360 or w < h:
        return None
    side = round(h * _SIDE / 720)
    y = round(h * 0.132)
    # The older, inset HUD has a wider right margin. Never treat quest text as a pin.
    for inset, margin in ((False, 0.132), (True, 0.176)):
        x = w - round(h * margin)
        a = rgb[y - side // 2 : y - side // 2 + side, x - side // 2 : x - side // 2 + side, :3]
        if a.shape[:2] != (side, side):
            continue
        if side != _SIDE:
            a = np.asarray(Image.fromarray(a).resize((_SIDE, _SIDE), Image.Resampling.BILINEAR))
        r, g, b = a[86:97, 86:97].astype(np.int16).transpose(2, 0, 1)
        pin = (r >= 86) & (r - b >= 37) & (g - b >= 5) & (r > g)
        if 3 <= int(pin.sum()) <= 52 and pin[3:8, 3:8].any():
            return a, inset
        # A world label can shade the pin without hiding its compact cross.
        # Only accept that dimmer shape beside a bright, black-backed plate.
        faint = (r >= 38) & (r - b >= 32) & (g - b >= 3) & (r > g)
        if 5 <= int(faint.sum()) <= 18 and faint[3:8, 3:8].sum() >= 5:
            band = a[77:106, 60:123, 1]
            text = (band > 118).sum(axis=1) >= 9
            if np.count_nonzero(text & ((band < 32).sum(axis=1) >= 20)) >= 3:
                return a, inset
    return None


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


def _spread2(mask: np.ndarray) -> np.ndarray:
    """Two-pixel square dilation (`_spread(_spread(mask))`) without edge wrap."""
    if cv2 is not None:
        return cv2.dilate(mask.view(np.uint8), _K5, borderType=cv2.BORDER_CONSTANT, borderValue=0).view(bool)
    return _spread(_spread(mask))


def _neighbors(mask: np.ndarray) -> np.ndarray:
    """Count marked cells in a 3x3 neighborhood, including the cell itself."""
    if cv2 is not None:
        return cv2.boxFilter(
            mask.view(np.uint8), cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
    padded = np.pad(mask.astype(np.uint8), 1)
    return sum(padded[y : y + mask.shape[0], x : x + mask.shape[1]] for y in range(3) for x in range(3))


def _cells(pixels: np.ndarray) -> np.ndarray:
    if cv2 is not None and pixels.shape == (_SIDE, _SIDE):
        return (
            cv2.boxFilter(
                pixels.view(np.uint8), cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
            )[1::3, 1::3]
            > 0
        )
    return pixels.reshape(_SIZE, 3, _SIZE, 3).any(axis=(1, 3))


def _distances(grid: np.ndarray) -> tuple[int, ...]:
    """Line of sight along the eight actual movement commands."""
    result = []
    for dx, dy in _DIRS:
        for n in range(1, 30):
            x, y = _C + n * dx, _C + n * dy
            if grid[y, x] or (dx and dy and (grid[y - dy, x] or grid[y, x - dx])):
                break
        result.append(n - 1)
    return tuple(result)


def _trail_cells(trail: tuple[Vec, ...]) -> np.ndarray:
    """Mark cells along previously walked trail (excluding the hero's immediate footprint)."""
    visited = np.zeros((_SIZE, _SIZE), dtype=bool)
    for tx, ty in trail:
        if math.hypot(tx, ty) < 15.0:
            continue
        cx = _C + round(tx / 3.0)
        cy = _C + round(ty / 3.0)
        if 0 <= cx < _SIZE and 0 <= cy < _SIZE:
            visited[cy, cx] = True
    if visited.any():
        visited = _spread(visited)
        visited[_C - 3 : _C + 4, _C - 3 : _C + 4] = False
    return visited


def _path(
    grid: np.ndarray, trail: tuple[Vec, ...], heading: Vec, avoid: Vec | None, destination: Vec | None = None
) -> tuple[Vec | None, Vec | None]:
    """Dijkstra over connected floor cells with wall clearance and a penalty for returning to the trail."""
    # Flatten in x-major order to preserve the previous heap tie-break (cost, x, y).
    near = _spread(grid)
    weights = 1.0 + 1.35 * near + 0.5 * _spread2(grid)
    if trail:
        weights += 1.1 * _trail_cells(trail)
    weights_t = np.ascontiguousarray(weights.T, dtype=np.float64)
    if avoid:
        for dx, dy in _DIRS:
            if (dx * avoid[0] + dy * avoid[1]) / math.hypot(dx, dy) > 0.90:
                for n in range(1, 4):
                    weights_t[_C + n * dx, _C + n * dy] += 5.0
    costs = memoryview(weights_t.ravel())
    blocked = np.ascontiguousarray(grid.T).tobytes()
    masked = np.ascontiguousarray(near.T).tobytes()
    start = _C * _SIZE + _C
    dist = [math.inf] * len(costs)
    dist[start] = 0.0
    parent = [-1] * len(costs)
    queue = [(0.0, start)]
    best, goal = -math.inf, None
    hx, hy = heading
    gx = gy = 0.0
    if destination and math.hypot(*destination) >= 7:
        length = math.hypot(*destination)
        gx, gy = destination[0] / length, destination[1] / length
    candidates = []
    cardinals = (_SIZE, 1, -_SIZE, -1)
    diagonals = (
        (_SIZE + 1, _SIZE, 1),
        (-_SIZE + 1, -_SIZE, 1),
        (-_SIZE - 1, -_SIZE, -1),
        (_SIZE - 1, _SIZE, -1),
    )
    heappop = heapq.heappop
    heappush = heapq.heappush
    offsets = _OFFSETS
    while queue:
        cost, i = heappop(queue)
        if cost > dist[i]:
            continue
        vx, vy, radius = offsets[i]
        if radius >= 5 and not masked[i]:
            progress = (vx * hx + vy * hy) / radius
            continuity = (vx * gx + vy * gy) / radius
            score = min(radius, 26) + 5 * progress + 7 * continuity - 0.35 * (cost - radius)
            candidates.append((score, i))
        if radius >= 26 or cost >= 49:
            continue
        for step in cardinals:
            j = i + step
            if blocked[j]:
                continue
            candidate = cost + costs[j]
            if candidate < dist[j]:
                parent[j] = i
                dist[j] = candidate
                heappush(queue, (candidate, j))
        for step, dx, dy in diagonals:
            j = i + step
            if blocked[j] or blocked[i + dx] or blocked[i + dy]:
                continue
            candidate = cost + costs[j] * 1.414
            if candidate < dist[j]:
                parent[j] = i
                dist[j] = candidate
                heappush(queue, (candidate, j))

    # The trail penalty is nonnegative. Visit the best possibilities first and
    # stop as soon as even an unvisited cell cannot improve the current goal.
    if not trail and candidates:
        goal = max(candidates, key=lambda x: x[0])[1]
    else:
        for score, i in sorted(candidates, key=lambda x: -x[0]):
            if score <= best:
                break
            vx, vy, _ = _OFFSETS[i]
            closest = min(math.hypot(vx - tx / 3, vy - ty / 3) for tx, ty in trail)
            score -= 2.2 * max(0, 11 - closest)
            if score > best:
                goal, best = i, score
    if goal is None:
        # A passage can have clear line of sight but no full-width landing
        # cell. Take a short step along its axis and rescan from there.
        clearance = _distances(grid)
        options = []
        for (dx, dy), free in zip(_DIRS, clearance):
            if free < 4 or (avoid and dx * avoid[0] + dy * avoid[1] > 0.9 * math.hypot(dx, dy)):
                continue
            length = math.hypot(dx, dy)
            score = min(12, free) + 2 * (dx * hx + dy * hy) / length
            options.append((score, (dx / length, dy / length), (dx * (free - 1), dy * (free - 1))))
        if not options:
            return None, None
        _, direction, end = max(options)
        return direction, end
    route = [divmod(goal, _SIZE)]
    i = goal
    while i != start:
        i = parent[i]
        route.append(divmod(i, _SIZE))
    # Aim a few cells ahead. Reject a shortcut across a corner, even on diagonal WASD.
    dx, dy = route[-2][0] - _C, route[-2][1] - _C
    clearance = _distances(grid)
    for x, y in route[-7:-1]:
        vx, vy = x - _C, y - _C
        direction = round(math.atan2(vy, vx) * 4 / math.pi) % 8
        if clearance[direction] >= max(abs(vx), abs(vy)) + 1:
            dx, dy = _DIRS[direction]
            break
    norm = math.hypot(dx, dy)
    return (dx / norm, dy / norm), (route[0][0] - _C, route[0][1] - _C)


def _icon_halo(
    r: np.ndarray, g: np.ndarray, b: np.ndarray, *, br: np.ndarray | None = None
) -> np.ndarray | None:
    """Find cyan fringes of bright map icons near clustered blue-white ink."""
    br_d = br if br is not None else (b - r)
    core = (b >= 185) & (g >= 140) & (br_d >= 15)
    if not core.any():
        return None
    cluster = core & (_neighbors(core) >= 3)
    if not cluster.any():
        return None
    # Checkpoint and waypoint outlines are the same color as a fog edge.
    # Expand only from a bright cluster, leaving isolated glints alone.
    return _spread(_spread2(_spread2(cluster)))


def _frontier_mask(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    halo: np.ndarray | None = None,
    *,
    br: np.ndarray | None = None,
    gr: np.ndarray | None = None,
    bg: np.ndarray | None = None,
) -> tuple[np.ndarray, Vec | None]:
    """Locate coherent cyan fog-of-war arcs anywhere in the map crop, including narrow mouths and corners."""
    br_d = br if br is not None else (b - r)
    gr_d = gr if gr is not None else (g - r)
    bg_d = bg if bg is not None else (b - g)
    raw = (br_d > 35) & (gr_d > 18) & (bg_d > 7) & (b > 85) & (b < 185)
    if halo is not None:
        raw &= ~halo
    mask = np.zeros(raw.shape, dtype=bool)
    n_raw = int(np.count_nonzero(raw))
    if not 12 <= n_raw <= 2500:
        return mask, None
    ys, xs = np.nonzero(raw)
    pts = set(zip(xs.tolist(), ys.tolist()))
    kept: list[tuple[int, float, float]] = []
    while pts:
        seed = pts.pop()
        comp = [seed]
        # Appended neighbors are visited in turn, without recursion.
        for cx, cy in comp:
            for dx, dy in _DIRS:
                nb = (cx + dx, cy + dy)
                if nb in pts:
                    pts.remove(nb)
                    comp.append(nb)
        if not 12 <= len(comp) <= 800:
            continue
        rx = [p[0] - _CENTER for p in comp]
        ry = [p[1] - _CENTER for p in comp]
        if max(max(rx) - min(rx), max(ry) - min(ry)) < 6:
            continue
        radii = [math.hypot(px, py) for px, py in zip(rx, ry)]
        if sum(radii) / len(comp) < 18:
            continue
        for px, py in comp:
            mask[py, px] = True
        kept.append((len(comp), sum(rx) / len(comp), sum(ry) / len(comp)))
    if not kept:
        return mask, None
    # Single-direction fallback vector only when one dominant direction exists.
    ux = sum(n * mx / max(1.0, math.hypot(mx, my)) for n, mx, my in kept)
    uy = sum(n * my / max(1.0, math.hypot(mx, my)) for n, mx, my in kept)
    total = sum(n for n, _, _ in kept)
    dx, dy = ux / total, uy / total
    if math.hypot(dx, dy) < 0.60:
        return mask, None
    # Preserve the actual range so the edge can be tracked just beyond the
    # edge of the map as the player moves away during a fight.
    _, mx, my = max(kept, key=lambda item: item[0])
    return mask, (mx, my)


# Keep inferred terrain separate from the observations used to register two maps.
_PIN_Y, _PIN_X = np.mgrid[-9:10, -9:10]
_PIN_D2 = _PIN_X**2 + _PIN_Y**2
_PIN = np.s_[_CENTER - 9 : _CENTER + 10, _CENTER - 9 : _CENTER + 10]


def _crossing(
    walls: np.ndarray,
    solid: np.ndarray,
    terrain: np.ndarray,
    cyan: np.ndarray,
    rgb: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray | None:
    """Identify a narrow bridge by parallel rails, a visible deck and fog beyond it."""
    # On a bridge the grey deck is passable and the water shining through
    # it produces wall-colored flecks. Look for long rails before inferring
    # any rock behind the pin. Work in forward-facing coordinates.
    for turns in range(4):
        if int(np.count_nonzero(np.rot90(cyan, turns)[:82, 46:137])) < 8:
            continue
        view = np.rot90(walls, turns)[54:94, 63:120]
        support = (view[:, :-1] | view[:, 1:]).cumsum(axis=0, dtype=np.int16)
        lines = support[14:] - support[:-14]
        y, x = np.nonzero(lines >= 12)
        if not 2 <= x.size <= 160:
            continue
        gap = x - x[:, None]
        i, j = np.nonzero((y[:, None] == y) & (gap >= 7) & (gap <= 12))
        if not i.size:
            continue
        # Prefer sustained paired segments that are already near the player.
        y, left, right = y[i], x[i], x[j]
        votes = lines[y, left] + lines[y, right]
        best = (votes - 0.015 * (left + right - 55) ** 2 - 0.03 * abs(y - 18)).argmax()
        start = int(y[best]) + 55
        lo, hi = int(left[best]) + 63, int(right[best]) + 63
        cx = (lo + hi + 1) // 2
        if abs(cx - _CENTER) > max(4, _CENTER - start - 8):
            continue
        beyond = np.s_[max(0, start - 39) : start + 2, cx - 17 : cx + 18]
        edge = np.rot90(cyan, turns)[beyond]
        if edge.sum() < 8:
            continue
        r, g, b = (np.rot90(z, turns) for z in rgb)
        patch = np.s_[start : start + 14, cx - 1 : cx + 2]
        red = r[patch].astype(np.int16, copy=False)
        blue = b[patch].astype(np.int16, copy=False)
        if ((red >= 21) & (red <= 83) & (blue - red <= 27) & (blue - red >= -6)).mean() < 0.56:
            continue
        lane = np.s_[start : min(start + 23, 96), lo + 1 : hi + 1]
        body = np.rot90(solid, turns)[lane]
        # Preserve a closed end and saturated wall strokes. Suppress only
        # weak, interrupted reflections inside the rails.
        rl = r[lane].astype(np.int16, copy=False)
        gl = g[lane].astype(np.int16, copy=False)
        bl = b[lane].astype(np.int16, copy=False)
        strong = (rl > 55) & (bl - gl >= 21) & (abs(gl - rl) <= 3)
        rails = body.mean(axis=0, keepdims=True) >= 0.65
        body &= strong | rails | body.all(axis=1, keepdims=True)
        np.rot90(terrain, turns)[start - 3 : min(start + 23, 96), lo + 1 : hi + 1] = 0
        target = np.zeros_like(cyan)
        np.rot90(target, turns)[beyond] = edge
        return target
    return None


def _bridge_pin(solid: np.ndarray, terrain: np.ndarray) -> None:
    """Close a wall hidden by the player marker only when the rock side is clear."""
    local = solid[_PIN]
    ends = local & (_PIN_D2 <= 81) & (_PIN_D2 >= 8)
    if not (ends & (_PIN_D2 <= 32)).any():
        return
    x, y = _PIN_X[ends], _PIN_Y[ends]
    if not 2 <= len(x) <= 88:
        return  # Too much clutter to infer a single wall.
    # Pair nearby ends facing across the marker. Use the normal to their
    # chord to compare texture on both sides, beyond the orange cross.
    norm = np.hypot(x, y)
    cosine = (x[:, None] * x + y[:, None] * y) / (norm[:, None] * norm)
    cost = np.where(cosine < -0.36, norm[:, None] + norm + 2 * cosine, np.inf)
    a, b = np.unravel_index(cost.argmin(), cost.shape)
    if cost[a, b] > 12:
        return
    dx, dy = x[a] - x[b], y[a] - y[b]
    proj = (_PIN_X * dy - _PIN_Y * dx) / math.hypot(dx, dy)
    votes = terrain[_PIN]
    hi = votes[(proj >= 2.5) & (_PIN_D2 <= 72)].mean()
    lo = votes[(proj <= -2.5) & (_PIN_D2 <= 72)].mean()
    if abs(hi - lo) < 2.5 or max(hi, lo) < 3.6:
        return  # An open passage can also have walls on opposite sides.
    local |= (_PIN_D2 <= 42) & (proj * (1 if hi > lo else -1) > 1.65)


def _corridor(
    walls: np.ndarray,
    edge: np.ndarray,
    avoid: Vec | None,
    heading: Vec = (0.0, 0.0),
    terrain: np.ndarray | None = None,
    walked: np.ndarray | None = None,
) -> tuple[Vec, Vec] | None:
    """Trace the center of a narrow corridor on the original pixel lattice."""
    # A cell that straddles a corner may lose almost its full 3-pixel width on
    # both sides. Expand coherent wall segments onto the two-pixel lattice.
    # Inflating a lone tip in every direction can seal a diagonal bottleneck.
    blocked = (walls | (_neighbors(walls) >= 2))[1:-1:2, 1:-1:2].copy()
    targets = _spread(edge)[1:-1:2, 1:-1:2]
    wide = _spread2(walls)
    w5 = _spread2(wide)
    costs = 1.0 + 3.25 * wide[1:-1:2, 1:-1:2] + 0.55 * w5[1:-1:2, 1:-1:2]
    if terrain is not None:
        # A broken outline should not make a route across a ridge cheaper
        # than the darker floor. Keep uncertain texture traversable.
        costs += np.minimum(6, terrain[1:-1:2, 1:-1:2])
    if walked is not None:
        steps_taken = _spread(walked)[1:-1:2, 1:-1:2]
        blocked &= ~steps_taken
        costs[steps_taken] = 1.0
    size = len(costs)
    c = size // 2
    blocked[c, c] = False
    ty, tx = np.nonzero(targets & ~blocked)
    if tx.size == 0:
        return None
    # Corner-safe diagonal steps require both adjacent cardinals to be open, so
    # reachability on this lattice is exact 4-connectivity from the center.
    if cv2 is not None:
        _, cc = cv2.connectedComponents((~blocked).view(np.uint8), connectivity=4)
        if not np.any(cc[ty, tx] == cc[c, c]):
            return None
    if avoid is not None:
        for dx, dy in _DIRS:
            if (dx * avoid[0] + dy * avoid[1]) / math.hypot(dx, dy) > 0.9:
                for n_i in range(1, 5):
                    costs[c + n_i * dy, c + n_i * dx] += 6.0
    # Admissible 1D octile lower-bound tables avoid allocating an (N x N) heuristic grid.
    tx_min, tx_max = int(tx.min()), int(tx.max())
    ty_min, ty_max = int(ty.min()), int(ty.max())
    xd_l = [0] + [tx_min - k if k < tx_min else (k - tx_max if k > tx_max else 0) for k in range(size)] + [0]
    yd_l = [0] + [ty_min - k if k < ty_min else (k - ty_max if k > ty_max else 0) for k in range(size)] + [0]
    # Padding with a blocked cell on each side keeps bounds checks out of the heap loop.
    n = size + 2
    blocked_b = np.pad(blocked, 1, constant_values=True).tobytes()
    costs_mv = memoryview(np.pad(costs, 1).ravel())
    targets_b = np.pad(targets, 1, constant_values=False).tobytes()
    steps = [(y * n + x, x, y * n, 1.414 if x and y else 1.0) for x, y in _DIRS]
    cardinals = ((1, 1, 0), (n, 0, 1), (-1, -1, 0), (-n, 0, -1))
    diagonals = (
        (n + 1, 1, n, 1, 1),
        (n - 1, -1, n, -1, 1),
        (-n - 1, -1, -n, -1, -1),
        (-n + 1, 1, -n, 1, -1),
    )
    start = (c + 1) * (n + 1)
    parent = [-1] * len(blocked_b)
    dist = [math.inf] * len(blocked_b)
    dist[start] = 0.0
    hx0 = xd_l[c + 1]
    hy0 = yd_l[c + 1]
    h_start = (hx0 + 0.414 * hy0) if hx0 >= hy0 else (hy0 + 0.414 * hx0)
    queue = [(h_start, start)]
    expanded = 0
    goal, best = None, math.inf
    heappop = heapq.heappop
    heappush = heapq.heappush
    hx_dir, hy_dir = heading
    c1 = c + 1
    while queue:
        bound, i = heappop(queue)
        if bound >= best:
            break
        cost = dist[i]
        iy, ix = divmod(i, n)
        hxi = xd_l[ix]
        hyi = yd_l[iy]
        hi = (hxi + 0.414 * hyi) if hxi >= hyi else (hyi + 0.414 * hxi)
        if bound > cost + hi:
            continue
        if targets_b[i] and i != start:
            # Prefer continuing along the same corridor when several
            # comparably close openings are visible on opposite sides.
            x, y = ix - c1, iy - c1
            alignment = (hx_dir * x + hy_dir * y) / math.hypot(x, y)
            score = cost + 3 * max(0.0, 1 - alignment)
            if score < best:
                goal, best = i, score
            continue
        expanded += 1
        # Bound work when the frontier is completely sealed off. The
        # coarse planner can still find a detour or backtrack.
        if expanded > 2300:
            break
        for step, sx, sy in cardinals:
            j = i + step
            if blocked_b[j]:
                continue
            cand = cost + costs_mv[j]
            if cand < dist[j]:
                parent[j] = i
                dist[j] = cand
                hxj = xd_l[ix + sx]
                hyj = yd_l[iy + sy]
                hj = (hxj + 0.414 * hyj) if hxj >= hyj else (hyj + 0.414 * hxj)
                heappush(queue, (cand + hj, j))
        for step, dx_s, dy_s, sx, sy in diagonals:
            j = i + step
            if blocked_b[j] or blocked_b[i + dx_s] or blocked_b[i + dy_s]:
                continue
            cand = cost + 1.414 * costs_mv[j]
            if cand < dist[j]:
                parent[j] = i
                dist[j] = cand
                hxj = xd_l[ix + sx]
                hyj = yd_l[iy + sy]
                hj = (hxj + 0.414 * hyj) if hxj >= hyj else (hyj + 0.414 * hxj)
                heappush(queue, (cand + hj, j))
    if goal is None:
        return None
    i = goal
    route = []
    while i != start:
        route.append((i % n - c1, i // n - c1))
        i = parent[i]
    # Prefer an unobstructed keyboard direction toward the local centerline.
    dx, dy = route[-1]
    for x, y in route[-8:]:
        idx = round(math.atan2(y, x) * 4 / math.pi) % 8
        step, sx, sy, _ = steps[idx]
        if not any(
            blocked_b[i + step] or (sx and sy and (blocked_b[i + sx] or blocked_b[i + sy]))
            for i in (start + step * k for k in range(max(abs(x), abs(y))))
        ):
            dx, dy = _DIRS[idx]
            break
    norm = math.hypot(dx, dy)
    return (dx / norm, dy / norm), (round(route[0][0] * 2 / 3), round(route[0][1] * 2 / 3))


def _passage(
    pixels: np.ndarray,
    solid: np.ndarray,
    heading: Vec,
    trail: tuple[Vec, ...],
    previous: Vec | None,
    avoid: Vec | None,
) -> tuple[Vec, Vec] | None:
    """Find a traversable crossing of the crop boundary when fog is already cleared."""
    # Look along each side slightly inside the noisy outermost pixels. Both walls
    # must cross the strip. Never assume an empty corner is an exit.
    portals = []
    for side in range(4):
        wall = np.rot90(solid, side)
        band = wall[:, 172:176]
        idx = np.flatnonzero(band.any(1))
        if idx.size < 2:
            continue
        for j in np.flatnonzero(np.diff(idx) >= 7):
            lo, hi = int(idx[j]), int(idx[j + 1])
            if hi - lo > 63:
                continue
            # Textured grey rock is solid. Look for the darker blue floor.
            cy = (lo + hi) // 2
            patch = np.rot90(pixels, side)[cy - 2 : cy + 3, 161:176]
            r, _, b = patch.mean(axis=(0, 1))
            if r > 64 or b - r < 0:
                continue
            x, y = 82, cy - _CENTER
            for _ in range(side):
                x, y = -y, x
            norm = math.hypot(x, y)
            progress = (x * heading[0] + y * heading[1]) / norm
            alignment = 0.0
            if previous and math.hypot(*previous) > 25:
                alignment = (x * previous[0] + y * previous[1]) / (norm * math.hypot(*previous))
            # Exits in the direction we came from are common after respawn.
            near = min((math.hypot(x - tx, y - ty) for tx, ty in trail), default=norm)
            score = (
                2.6 * progress
                + 4.0 * alignment
                + min(hi - lo, 11) / 11
                - max(0, hi - lo - 35) / 25
                - min(5, (max(0, 62 - near)) / 10)
            )
            if score < 0.14:
                continue
            portals.append((score, (x, y)))
    # During brief occlusions the last crossing can still be followed, but
    # only while it projects near the edge and remains reachable on this scan.
    if previous and max(map(abs, previous)) >= 65:
        x, y = map(round, previous)
        if max(abs(x), abs(y)) <= 87:
            portals.append((3.5, (x, y)))
    if not portals:
        return None
    _, (x, y) = max(portals)
    edge = np.zeros_like(solid)
    edge[_CENTER + y - 2 : _CENTER + y + 3, _CENTER + x - 2 : _CENTER + x + 3] = True
    return _corridor(solid, edge, avoid, heading)


def plan_route(
    rgb: np.ndarray,
    previous: MapRoute | None,
    heading: Vec,
    avoid: Vec | None,
    *,
    remembered: MapRoute | None = None,
    guide: MapTrail | None = None,
) -> MapRoute | None:
    """Plan from the orange pin, ignoring the quest tracker, uncovered scenery and the pin itself."""
    crop = _crop(rgb)
    if crop is None:
        return None
    pixels, inset = crop
    cyan = preferred = None
    r8 = g8 = b8 = br8 = bg8 = gr8 = rb8 = agr8 = None
    if inset:
        r, g, b = pixels.astype(np.int16).transpose(2, 0, 1)
        walls = (b >= 62) & (b - r >= 5) & (b - g >= 4) & (abs(g - r) <= 12) & (r > 41) & (r < 180)
        rgb_ch = (r, g, b)
    else:
        if cv2 is not None and pixels.dtype == np.uint8:
            r8, g8, b8 = cv2.split(pixels)
            br8 = cv2.subtract(b8, r8)
            bg8 = cv2.subtract(b8, g8)
            gr8 = cv2.subtract(g8, r8)
            rb8 = cv2.subtract(r8, b8)
            agr8 = cv2.absdiff(g8, r8)
            walls = (b8 >= 60) & (br8 >= 11) & (bg8 >= 10) & (agr8 <= 7) & (r8 > 38) & (r8 < 165)
            halo = _icon_halo(r8, g8, b8, br=br8)
            cyan, preferred = _frontier_mask(r8, g8, b8, halo, br=br8, gr=gr8, bg=bg8)
            if halo is not None:
                walls &= ~(halo & ((br8 >= 18) | (gr8 >= 5) | (b8 >= 145)))
            rgb_ch = (r8, g8, b8)
        else:
            r, g, b = pixels.astype(np.int16).transpose(2, 0, 1)
            walls = (b >= 60) & (b - r >= 11) & (b - g >= 10) & (abs(g - r) <= 7) & (r > 38) & (r < 165)
            halo = _icon_halo(r, g, b)
            cyan, preferred = _frontier_mask(r, g, b, halo)
            if halo is not None:
                walls &= ~(halo & ((b - r >= 18) | (g - r >= 5) | (b >= 145)))
            rgb_ch = (r, g, b)
        if cyan.any():
            # Antialiasing around the cyan arc looks like thin blue walls.
            # A one-pixel fringe can otherwise close the whole 3x3 cell.
            walls &= ~_spread2(cyan)
        else:
            cyan = None
    if inset:
        walls[87:96, 87:96] = False
    else:
        walls[89:94, 89:94] = False
    if not 75 <= int(np.count_nonzero(walls)) <= 3300:
        return None
    solid = walls if inset else walls & (_neighbors(walls) >= 3)
    terrain = crossing = None
    if not inset:
        if r8 is not None:
            stone = ((r8 >= 24) & (br8 <= 10)) | ((r8 >= 17) & (gr8 <= 4) & (br8 <= 3))
        else:
            stone = ((rgb_ch[0] >= 24) & (rgb_ch[2] <= rgb_ch[0] + 10)) | (
                (rgb_ch[0] >= 17) & (rgb_ch[1] <= rgb_ch[0] + 4) & (rgb_ch[2] <= rgb_ch[0] + 3)
            )
        stone[89:94, 89:94] = False
        terrain = _neighbors(stone)
        if cyan is not None:
            crossing = _crossing(walls, solid, terrain, cyan, rgb_ch)
        if crossing is None:
            _bridge_pin(solid, terrain)
    grid = _cells(solid)
    # On the textured map the pin can hide a section of the thin blue wall.
    # The neutral grey rock fill continues behind it. Require a patch of several
    # adjacent rock cells so isolated highlights on dark floor stay passable.
    if not inset:
        # Remove isolated water glints. The cool blue floor between
        # narrow walls is distinct from the more neutral rock behind the pin.
        grid &= _neighbors(grid) >= 2
        if r8 is not None:
            rock = (r8 >= 22) & (r8 < 155) & (br8 <= 2) & (rb8 <= 8) & (agr8 <= 8)
        else:
            r0, g0, b0 = rgb_ch
            rock = (r0 >= 22) & (r0 < 155) & (b0 - r0 <= 2) & (r0 - b0 <= 8) & (abs(g0 - r0) <= 8)
        if cv2 is not None and rock.shape == (_SIDE, _SIDE):
            dense = (
                cv2.boxFilter(
                    rock.view(np.uint8), cv2.CV_8U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
                )[1::3, 1::3]
                >= 5
            )
        else:
            dense = rock.reshape(_SIZE, 3, _SIZE, 3).sum(axis=(1, 3)) >= 5
        grid |= dense & (_neighbors(dense) >= 7)
        if cyan is not None:
            grid &= ~_cells(cyan)
    grid[_C, _C] = False
    shift = destination = None
    trail: tuple[Vec, ...] = ()
    walls_fft = unit_spectrum(walls, _FFT_MAP)
    fft_cache = (walls, walls_fft) if walls_fft is not None else None
    if previous is not None:
        prev_cache = previous._walls_fft_cache
        prev_fft = prev_cache[1] if (prev_cache is not None and prev_cache[0] is previous.walls) else None
        if prev_fft is not None and walls_fft is not None and previous.walls.shape == walls.shape:
            (dx, dy), confidence = correlate_spectra(prev_fft, walls_fft, _FFT_MAP)
        else:
            (dx, dy), confidence = phase_correlate_numpy(previous.walls, walls)
        if confidence > 0.08 and math.hypot(dx, dy) < 38:
            shift = -dx, -dy
            if previous.frontier and cyan is None:
                # Keep a known exit while it scrolls out of view. Drop it
                # when it should be visible again or the map no longer aligns.
                fx, fy = previous.frontier
                if 78 <= max(abs(fx + dx), abs(fy + dy)) <= 185:
                    preferred = fx + dx, fy + dy
            if previous.goal:
                destination = previous.goal[0] + dx / 3, previous.goal[1] + dy / 3
            trail = tuple((x + dx, y + dy) for x, y in previous.trail if math.hypot(x + dx, y + dy) < 128)
            if all(math.hypot(*point) > 6 for point in trail[-8:]):
                trail = (*trail[-63:], (0.0, 0.0))
    elif remembered is not None and remembered.frontier and cyan is None:
        # On resume, reuse only an offscreen frontier if the newly observed
        # walls match. Never revive a steering command, movement or a trail.
        rem_cache = remembered._walls_fft_cache
        rem_fft = rem_cache[1] if (rem_cache is not None and rem_cache[0] is remembered.walls) else None
        if rem_fft is not None and walls_fft is not None and remembered.walls.shape == walls.shape:
            (dx, dy), confidence = correlate_spectra(rem_fft, walls_fft, _FFT_MAP)
        else:
            (dx, dy), confidence = phase_correlate_numpy(remembered.walls, walls)
        fx, fy = remembered.frontier
        extent = max(abs(fx + dx), abs(fy + dy))
        if confidence > 0.30 and math.hypot(dx, dy) < 8 and 78 <= extent <= 185:
            preferred = fx + dx, fy + dy
    if guide is not None:
        fix = guide.locate(walls, previous.fix if previous else None, shift, cur_fft=walls_fft)
        if fix is not None and not guide.arrived(fix):
            walked = guide.footsteps(fix)
            if walked is not None:
                grid &= ~_cells(walked)
            for ahead in (23, 14, 8):
                dx, dy = guide.aim(fix, ahead)
                if math.hypot(dx, dy) < 5:
                    continue
                goal_mask = np.zeros_like(walls)
                x, y = _CENTER + dx, _CENTER + dy
                if not (2 <= x < walls.shape[1] - 2 and 2 <= y < walls.shape[0] - 2):
                    continue
                goal_mask[y - 2 : y + 3, x - 2 : x + 3] = True
                # Inset maps expose the same registered walls, without the rock texture.
                if terrain is not None:
                    _crossing(walls, solid, terrain, goal_mask, rgb_ch)
                choice = _corridor(solid, goal_mask, avoid, heading, terrain, walked)
                if choice is not None:
                    return MapRoute(*choice, walls, trail, shift, _distances(grid), preferred, fix, fft_cache)
        return MapRoute(None, None, walls, trail, shift, _distances(grid), preferred, fix, fft_cache)
    target = crossing if crossing is not None else cyan
    choice = _corridor(solid, target, avoid, heading, terrain) if target is not None else None
    if choice is None and crossing is not None:
        choice = _corridor(solid, cyan, avoid, heading, terrain)
    if choice is not None:
        # When several unrelated arcs are visible, remember the one we can
        # actually reach. The largest one may be across an impassable ridge.
        gx, gy = choice[1]
        if preferred is None or math.hypot(preferred[0] - 3 * gx, preferred[1] - 3 * gy) > 12:
            preferred = (3.0 * gx, 3.0 * gy)
    # Walking toward an edge we just left is valid after a fight.
    unexplored = preferred is not None and cyan is None
    if not inset and preferred is None and cyan is None:
        projected = (3 * destination[0], 3 * destination[1]) if destination else None
        choice = _passage(pixels, solid, heading, trail, projected, avoid)
    direction, goal = choice or _path(
        grid, () if unexplored else trail, heading, avoid, preferred or destination
    )
    return MapRoute(direction, goal, walls, trail, shift, _distances(grid), preferred, None, fft_cache)
