"""Causal virtual tripod. All coordinates are fractions of the original wide frame."""

from collections import deque
from dataclasses import dataclass
from math import exp, hypot
from statistics import median


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def overlap(a, b):
    """Intersection over union in normalized model coordinates."""
    w = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    h = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    area = sum((c["x2"] - c["x1"]) * (c["y2"] - c["y1"]) for c in (a, b))
    return w * h / max(1e-9, area - w * h)


class BallTrack:
    """Rank candidates by recent motion and discount recurring stationary distractors."""

    def __init__(self, consensus=False, aspect=16 / 9):
        self.consensus = consensus
        self.aspect = aspect
        self.history = deque(maxlen=60 if consensus else 18)
        self.last = None
        self.gap = 0

    def update(self, candidates):
        ranked = []
        snapshot = []
        for score, x, y in candidates:
            if score < (0.2 if self.consensus else 0.45):
                continue
            if not self.consensus or score > 0.33:
                snapshot.append((x, y))
            if self.consensus:
                # Require strong evidence to start, but retain a weaker candidate
                # near the last accepted position through a pass or occlusion.
                repeats = sum(
                    any(abs(x - u) < 0.005 and abs(y - v) < 0.008 for u, v in past) for past in self.history
                )
                distance = hypot(x - self.last[0], (y - self.last[1]) / self.aspect) if self.last else 1.0
                continuity = max(0.0, 1 - distance / (0.1 + 0.04 * self.gap))
                rank = score + 0.45 * continuity - min(0.65, 0.08 * max(0, repeats - 3))
            else:
                repeats = sum(any(hypot(px - x, py - y) < 0.006 for px, py in past) for past in self.history)
                distance = hypot(x - self.last[0], y - self.last[1]) if self.last else 1.0
                continuity = max(0.0, 1 - distance / (0.09 + 0.04 * self.gap))
                rank = score + 0.13 * continuity - min(0.45, 0.055 * max(0, repeats - 2))
            ranked.append((rank, x, y))
        self.history.append(snapshot)
        if ranked:
            rank, x, y = max(ranked)
            if rank >= (0.75 if self.consensus else 0.66):
                self.last = (x, y)
                self.gap = 0
                return self.last
        self.gap += 1
        if self.gap >= (5 if self.consensus else 3):
            self.last = None
        return None


BALL_NAMES = ("ball", "sports ball", "basketball")


def points(boxes, roi, threshold, track=None):
    left, top, right, bottom = roi
    players, balls = [], []
    kept = []
    for b in sorted(boxes, key=lambda item: -item["score"]):
        name = b["name"].lower()
        if name in BALL_NAMES and track is not None:
            if not b.get("tile"):
                continue
        elif b["score"] < threshold:
            continue
        x = left + (right - left) * (b["x1"] + b["x2"]) / 2
        y = top + (bottom - top) * (b["y1"] + b["y2"]) / 2
        if name in ("player", "person", "athlete"):
            if any(overlap(other, b) > 0.4 for other in kept):
                continue
            kept.append(b)
            players.append((x, y))
        elif name in BALL_NAMES:
            balls.append((b["score"], x, y))
    if track is not None:
        return players, track.update(balls)
    return players, max(balls)[1:] if balls else None


def group(players):
    """Ignore one isolated trailer at each end when enough players are visible."""
    xs = sorted(x for x, _ in players)
    ys = [y for _, y in players]
    core = xs[1:-1] if len(xs) >= 6 else xs
    return (0.55 * median(xs) + 0.45 * (core[0] + core[-1]) / 2, median(ys), core[-1] - core[0])


@dataclass
class Axis:
    pos: float
    velocity: float = 0.0

    def move(self, target, dt, rate, speed, acceleration):
        # Critically damped spring with bounded speed and acceleration.
        force = rate**2 * (target - self.pos) - 2 * rate * self.velocity
        self.velocity = clamp(self.velocity + dt * clamp(force, -acceleration, acceleration), -speed, speed)
        self.pos += dt * self.velocity


class Director:
    def __init__(self, aspect=16 / 9):
        self.aspect = aspect / (16 / 9)
        self.max_width = min(1.0, 1.0 / self.aspect)
        self.axes = [Axis(0.5), Axis(0.5), Axis(self.max_width)]
        self.goal = (0.5, 0.5, self.max_width)
        self.lost = 0.0
        self.last = None
        self.velocity = 0.0
        self.started = False
        self.last_ball = None
        self.ball_age = 10.0
        self.state = "WIDE"

    def observe(self, players, ball, future, interval):
        self.ball_age += interval
        if ball is not None:
            self.last_ball = ball
            self.ball_age = 0.0
        if len(players) < 3 and ball is None:
            self.lost += interval
            self.state = "HOLD" if self.last is not None else "WIDE"
            if self.lost >= 0.55:
                self.goal = (0.5, 0.5, self.max_width)
                self.velocity = 0.0
                self.last = None
                self.state = "WIDE"
            return
        x, y, span = group(players) if len(players) >= 3 else (*ball, 0.0)
        if self.last is not None:
            v = clamp((x - self.last) / (interval + self.lost), -0.28, 0.28)
            self.velocity += (v - self.velocity) * (1 - exp(-(interval + self.lost) / 0.28))
        self.last = x
        self.lost = 0.0
        lead = self.velocity * 0.39
        if len(future) >= 3 and len(players) >= 3:
            fx, _, _ = group(future)
            lead += 0.55 * clamp(fx - x, -0.045, 0.045)
        x += lead
        width = clamp(span + 0.19 + abs(self.velocity) * 0.45, 0.375, 0.76)
        if self.last_ball and self.ball_age < 0.8:
            bx, by = self.last_ball
            # Leave space for a pass and cover the sidelines during restarts.
            delta = bx - x
            gain = 1.0 - 0.5 * self.ball_age
            x += gain * clamp(delta * 0.24, -0.09, 0.09)
            room = abs(bx - x) + 0.075
            width = min(self.max_width, max(width, min(0.86, 2 * room)))
            x += gain * clamp(bx - x, -0.12, 0.12) * clamp((room - width * 0.5) * 10, 0.0, 1.0)
            y += clamp((by - y) * 0.15, -0.04, 0.04)
        width = min(self.max_width, width)
        height = min(1.0, width * self.aspect)
        self.goal = (clamp(x, width / 2, 1 - width / 2), clamp(y - 0.012, height / 2, 1 - height / 2), width)
        self.state = "BALL" if ball else "PLAY"
        if not self.started:
            self.axes = [Axis(a) for a in self.goal]
            self.started = True

    def tick(self, dt):
        self.started = True
        x, y, width = self.axes
        gx, gy, gw = self.goal
        while dt > 0:
            h = min(dt, 1 / 60)
            x.move(gx, h, 5.4, 0.32, 0.65)
            y.move(gy, h, 3.0, 0.13, 0.34)
            width.move(gw, h, 4.0 if gw > width.pos else 2.6, 0.27, 0.55)
            # Keep the spring at the boundary so it can reverse immediately.
            for axis, extent in ((x, width.pos), (y, width.pos * self.aspect)):
                edge = min(0.5, extent / 2)
                if axis.pos < edge:
                    axis.pos, axis.velocity = edge, max(0.0, axis.velocity)
                if axis.pos > 1 - edge:
                    axis.pos, axis.velocity = 1 - edge, min(0.0, axis.velocity)
            dt -= h
        w = clamp(width.pos, min(0.375, self.max_width), self.max_width)
        height = min(1.0, w * self.aspect)
        left = clamp(x.pos - w / 2, 0.0, 1.0 - w)
        top = clamp(y.pos - height / 2, 0.0, 1.0 - height)
        return left, top, left + w, top + height
