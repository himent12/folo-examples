"""Find a traversable route on the game's corner map using its player pin and wall outlines."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np
from PIL import Image

from live_poe2_capture import phase_correlate_numpy

Vec = tuple[float, float]
# Canonical square, 3 pixels per planning cell. The pin is centered on cell (30, 30).
_SIDE = 183
_CENTER = 91
_C = _CENTER // 3
_SIZE = _SIDE // 3
_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@dataclass(frozen=True)
class MapRoute:
    """A local path, recent trail in map pixels relative to the pin, and the last observed walls."""

    heading: Vec | None
    goal: Vec | None
    walls: np.ndarray
    trail: tuple[Vec, ...]
    shift: Vec | None
    clearance: tuple[int, ...]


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
        a = rgb[y - side // 2:y - side // 2 + side, x - side // 2:x - side // 2 + side, :3]
        if a.shape[:2] != (side, side):
            continue
        if side != _SIDE:
            a = np.asarray(Image.fromarray(a).resize((_SIDE, _SIDE), Image.Resampling.BILINEAR))
        r, g, b = a[86:97, 86:97].astype(np.int16).transpose(2, 0, 1)
        pin = (r >= 86) & (r - b >= 37) & (g - b >= 5) & (r > g)
        if 3 <= int(pin.sum()) <= 52 and pin[3:8, 3:8].any():
            return a, inset
    return None


def _spread(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    return np.logical_or.reduce([padded[y:y + _SIZE, x:x + _SIZE] for y in range(3) for x in range(3)])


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


def _path(grid: np.ndarray, trail: tuple[Vec, ...], heading: Vec, avoid: Vec | None,
          destination: Vec | None = None) -> tuple[Vec | None, Vec | None]:
    """Dijkstra over connected floor cells with wall clearance and a penalty for returning to the trail."""
    near = _spread(grid)
    costs = (1.0 + 1.35 * near + 0.5 * _spread(near)).tolist()
    blocked = grid.tolist()
    start = (_C, _C)
    dist = {start: 0.0}
    parent = {}
    queue = [(0.0, *start)]
    best, goal = -math.inf, None
    # Favor forward travel, but allow every direction around a wall, including a reversal.
    hx, hy = heading
    # A collision rules out the next few steps, not every destination on that
    # side of the map. Let the path turn back toward its goal after sidestepping.
    if avoid:
        for dx, dy in _DIRS:
            if (dx * avoid[0] + dy * avoid[1]) / math.hypot(dx, dy) > 0.90:
                for n in range(1, 4):
                    costs[_C + n * dy][_C + n * dx] += 5
    if destination and math.hypot(*destination) >= 7:
        length = math.hypot(*destination)
        gx, gy = destination[0] / length, destination[1] / length
    else:
        gx = gy = 0.0
    while queue:
        cost, x, y = heapq.heappop(queue)
        if cost > dist[(x, y)]:
            continue
        vx, vy = x - _C, y - _C
        radius = math.hypot(vx, vy)
        if radius >= 5 and not near[y, x]:
            progress = (vx * hx + vy * hy) / radius
            continuity = (vx * gx + vy * gy) / radius
            score = min(radius, 26) + 5 * progress + 7 * continuity - 0.35 * (cost - radius)
            if score > best:
                revisit = max((max(0, 11 - math.hypot(vx - tx / 3, vy - ty / 3)) for tx, ty in trail), default=0)
                score -= 2.2 * revisit
                if score > best:
                    goal, best = (x, y), score
        if radius >= 26 or cost >= 49:
            continue
        for dx, dy in _DIRS:
            nx, ny = x + dx, y + dy
            if blocked[ny][nx] or (dx and dy and (blocked[ny][x] or blocked[y][nx])):
                continue
            candidate = cost + costs[ny][nx] * (1.414 if dx and dy else 1.0)
            if candidate < dist.get((nx, ny), math.inf):
                parent[(nx, ny)] = (x, y)
                dist[(nx, ny)] = candidate
                heapq.heappush(queue, (candidate, nx, ny))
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
    route = [goal]
    while route[-1] != start:
        route.append(parent[route[-1]])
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
    return (dx / norm, dy / norm), (goal[0] - _C, goal[1] - _C)


def _frontier(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> Vec | None:
    """Locate a coherent cyan arc between mapped floor and the unexplored area."""
    y, x = np.nonzero((b - r > 35) & (g - r > 18) & (b - g > 7) & (b > 85) & (b < 185))
    if not 24 <= x.size <= 800:
        return None
    x, y = x - _CENTER, y - _CENTER
    radius = np.hypot(x, y)
    in_view = (radius >= 28) & (radius < 90)
    x, y, radius = x[in_view], y[in_view], radius[in_view]
    if x.size < 24 or max(np.ptp(x), np.ptp(y)) < 14:
        return None
    # Ignore scattered glints and competing openings on opposite sides.
    dx, dy = float(np.mean(x / radius)), float(np.mean(y / radius))
    if math.hypot(dx, dy) < 0.60 or float(np.std(radius)) > 12:
        return None
    return 26 * dx, 26 * dy


def plan_route(rgb: np.ndarray, previous: MapRoute | None, heading: Vec, avoid: Vec | None) -> MapRoute | None:
    """Plan from the orange pin, ignoring the quest tracker, uncovered scenery and the pin itself."""
    crop = _crop(rgb)
    if crop is None:
        return None
    pixels, inset = crop
    r, g, b = pixels.astype(np.int16).transpose(2, 0, 1)
    if inset:
        walls = (b >= 62) & (b - r >= 5) & (b - g >= 4) & (abs(g - r) <= 12) & (r > 41) & (r < 180)
    else:
        walls = (b >= 60) & (b - r >= 11) & (b - g >= 10) & (abs(g - r) <= 7) & (r > 38) & (r < 165)
    walls[87:96, 87:96] = False
    if not 75 <= int(walls.sum()) <= 3300:
        return None
    grid = walls.reshape(_SIZE, 3, _SIZE, 3).any(axis=(1, 3))
    # On the textured map the pin can hide a section of the thin blue wall.
    # The neutral grey rock fill continues behind it. Require a patch of several
    # adjacent rock cells so isolated highlights on dark floor stay passable.
    if not inset:
        rock = (r >= 22) & (r < 155) & (abs(b - r) <= 8) & (abs(g - r) <= 8)
        dense = rock.reshape(_SIZE, 3, _SIZE, 3).sum(axis=(1, 3)) >= 5
        padded = np.pad(dense.astype(np.uint8), 1)
        neighbors = sum(padded[y:y + _SIZE, x:x + _SIZE] for y in range(3) for x in range(3))
        # Patch continuous rock only. Sparse texture between two parallel
        # edges must not seal the last cell of a single-file passage.
        grid |= neighbors >= 7
    grid[_C, _C] = False
    shift = destination = None
    trail: tuple[Vec, ...] = ()
    if previous is not None:
        (dx, dy), confidence = phase_correlate_numpy(previous.walls, walls)
        if confidence > 0.08 and math.hypot(dx, dy) < 38:
            shift = -dx, -dy
            if previous.goal:
                destination = previous.goal[0] + dx / 3, previous.goal[1] + dy / 3
            trail = tuple((x + dx, y + dy) for x, y in previous.trail if math.hypot(x + dx, y + dy) < 108)
            if not trail or math.hypot(*trail[-1]) > 6:
                trail = (*trail[-31:], (0.0, 0.0))
    # The map remembers the previous trip after the HUD is disarmed or a
    # checkpoint reloads. Prefer its unexplored edge to a stale initial bias.
    if not inset:
        destination = _frontier(r, g, b) or destination
    direction, goal = _path(grid, trail, heading, avoid, destination)
    return MapRoute(direction, goal, walls, trail, shift, _distances(grid))
