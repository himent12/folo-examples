"""Steer toward a visible Riverbank checkpoint when the Monk runs out of life charges."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from live_poe2_path import MapRoute, clearance_in

Vec = tuple[float, float]


def checkpoint_foot(rgb: np.ndarray) -> Vec | None:
    """Locate a glowing rune shaft below a neutral, dark-backed checkpoint plate at 640×360."""
    r, g, b = rgb[41:285, 28:612].astype(np.int16).transpose(2, 0, 1)
    cyan = (b > 155) & (b - g > 15) & (g > 96) & (g - r > 27)
    ys, xs = np.nonzero(cyan)
    # Dense lightning effects do not provide a reliable bearing.
    if not 22 <= len(ys) <= 900:
        return None
    # Search only under narrow vertical concentrations of cyan. Group
    # neighboring columns, allowing the obelisk to lean with perspective.
    counts = np.bincount(xs, minlength=r.shape[1])
    strength = np.convolve(counts, np.ones(17, dtype=int), mode="same")
    for _ in range(4):
        col = int(strength.argmax())
        if strength[col] < 22:
            break
        strength[max(0, col - 16) : col + 17] = 0
        narrow = np.abs(xs - col) <= 9
        yy, xx = ys[narrow], xs[narrow]
        if np.unique(yy).size < 16:
            continue
        for group in np.split(np.arange(len(yy)), np.flatnonzero(np.diff(yy) > 7) + 1):
            if len(group) < 21:
                continue
            y = int(yy[group[-1]])
            if not 21 <= y - yy[group[0]] <= 65 or y < 44:
                continue
            x = int(np.median(xx[group]))
            if not 29 <= x < r.shape[1] - 29:
                continue
            region = np.s_[y - 43 : y - 26, x - 27 : x + 28]
            rr, gg, bb = r[region], g[region], b[region]
            ink = (rr > 90) & (gg > 90) & (bb > 90) & (np.abs(rr - bb) < 55)
            dark = (rr < 25) & (gg < 26) & (bb < 55)
            plate = ink.sum(1) >= 4
            if not 2 <= plate.sum() <= 7 or not 15 <= ink[plate].any(0).sum() <= 36:
                continue
            # A flash can produce letters, but never a dark horizontal
            # margin immediately above or below the white line of text.
            margins = np.flatnonzero(dark.sum(1) >= 27)
            if not len(margins) or min(abs(margins - int(ink.sum(1).argmax()))) > 5:
                continue
            return float(x + 28) / 640, float(y + 45) / 360
    return None


@dataclass
class CheckpointRetreat:
    """One short approach per empty-flask episode. No clicks and no assumed refill."""

    started: float = -math.inf
    latest: float = -math.inf
    previous: Vec | None = None
    done: bool = False
    direction: Vec | None = None

    def update(
        self, now: float, stamp: float, foot: Vec | None, route: MapRoute, away: Vec | None
    ) -> Vec | None:
        if self.done or not 0 <= now - stamp <= 0.25:
            return None
        if stamp == self.latest:
            return self.direction
        dt = stamp - self.latest
        self.latest = stamp
        if foot is None:
            self.previous = None
            self.direction = None
            return None
        old, self.previous = self.previous, foot
        if old is None or not 0 < dt <= 0.38 or math.dist(foot, old) > 0.18:
            self.direction = None
            return None
        x, y = (foot[0] - 0.5) * 16 / 9, foot[1] - 0.49
        distance = math.hypot(x, y)
        if distance < 0.060 or (self.started > -math.inf and now - self.started > 2.6):
            self.done = True
            self.direction = None
            return None
        direction = x / distance, y / distance
        if (away and direction[0] * away[0] + direction[1] * away[1] < -0.25) or clearance_in(
            route, direction
        ) < 3:
            self.direction = None
            return None
        if self.started == -math.inf:
            self.started = now
        self.direction = direction
        return direction
