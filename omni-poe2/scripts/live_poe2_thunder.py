"""Contextual Falling Thunder for the Riverbank starter Monk on the PC hotbar."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from live_poe2_encounter import Encounter, Target

Vec = tuple[float, float]


def thunder_equipped(frame: np.ndarray) -> bool:
    """Recognize the white diagonal bolt on a blue right-button icon on a standard 16:9 HUD."""
    h, w = frame.shape[:2]
    if h < 450 or abs(w / h - 16 / 9) > 0.03:
        return False
    # Match the *shape*, including the dark corners and return stroke. A blue
    # tile alone (or the mana globe directly to the right) is not enough.
    tile = frame[
        round(h * 637 / 720) : round(h * 665 / 720), round(w * 1092 / 1280) : round(w * 1120 / 1280), :3
    ]
    r, g, b = tile.astype(np.int16).transpose(2, 0, 1)
    if float(((b > 145) & (b - r > 47) & (b - g > 12)).mean()) < 0.32:
        return False
    height, width = r.shape

    def zone(y0: int, y1: int, x0: int, x1: int) -> float:
        return float(
            r[
                round(height * y0 / 7) : round(height * y1 / 7), round(width * x0 / 7) : round(width * x1 / 7)
            ].mean()
        )

    stroke = zone(1, 3, 3, 5), zone(2, 4, 2, 3), zone(5, 7, 0, 2)
    dark = zone(0, 1, 0, 2), zone(0, 4, 6, 7), zone(3, 5, 4, 6)
    return min(stroke) > 75 and min(stroke) - max(dark) > 38


def pack_in_cone(target: Target, pack: tuple[Target, ...], hero: Vec, aspect: float) -> bool:
    """Count a second body in front of the Monk, ignoring duplicate evidence on one body."""
    ax, ay = (target.xy[0] - hero[0]) * aspect, target.xy[1] - hero[1]
    radius = math.hypot(ax, ay)
    if radius < 0.035:
        return False
    for other in pack:
        bx, by = (other.xy[0] - hero[0]) * aspect, other.xy[1] - hero[1]
        dist = math.hypot(bx, by)
        if (
            0.045 <= dist <= 0.235
            and math.hypot(ax - bx, ay - by) > 0.078
            and ax * bx + ay * by >= 0.66 * radius * dist
        ):
            return True
    return False


def approaching_pack(seen: Encounter, hero: Vec) -> Vec | None:
    """Find a pair of strong, distinct FOLO detections closing from the same direction."""
    target = seen.target
    if target is None or target.source != "FOLO" or target.score < 0.86 or seen.rigid:
        return None
    ax, ay = (target.xy[0] - hero[0]) * seen.aspect, target.xy[1] - hero[1]
    da = math.hypot(ax, ay)
    if not 0.085 <= da <= 0.235:
        return None
    nearest = math.inf
    aim = None
    for other in seen.pack:
        if other.source != "FOLO" or other.score < 0.86:
            continue
        bx, by = (other.xy[0] - hero[0]) * seen.aspect, other.xy[1] - hero[1]
        db = math.hypot(bx, by)
        if (
            0.06 < db <= 0.235
            and min(da, db) < 0.185
            and db < nearest
            and math.hypot(bx - ax, by - ay) >= 0.085
            and ax * bx + ay * by > 0.66 * da * db
        ):
            nearest = db
            aim = (target.xy[0] + other.xy[0]) / 2, (target.xy[1] + other.xy[1]) / 2
    return aim


@dataclass
class Thunder:
    """One short input per cast, followed by a stationary windup that survival can interrupt."""

    started: float = -math.inf
    aim: Vec | None = None
    group: Vec | None = None
    group_time: float = -math.inf

    def cancel(self) -> None:
        """Stop a pending cast without bypassing its cooldown."""
        self.aim = self.group = None

    def advance(
        self,
        seen: Encounter | None,
        now: float,
        hero: Vec,
        mana: float,
        *,
        boss: bool,
        striking: bool,
        safe_window: bool = True,
        approaching: bool = False,
    ) -> tuple[Vec, bool] | None:
        """Return a fixed aim and whether to hold the right button, or yield to normal combat."""
        age = now - self.started
        if (
            seen is None
            or seen.thunder_frames < 2
            or not 0 <= now - seen.time <= 0.22
            or now - seen.last_kill < 0.28
        ):
            self.cancel()
            return None
        # The hit arrives about 0.9 s after the press. A shorter hold here
        # queues the primary attack before the lightning actually lands.
        if seen.boss_flash or seen.dodge_prompt:
            self.cancel()
            return None
        if self.aim and 0 <= age < 0.90:
            return self.aim, age < 0.115
        self.aim = None
        target = seen.target
        if (
            not safe_window
            or target is None
            or age < (3.85 if boss or seen.boss_active else 1.65)
            or not 0.32 <= mana <= 1.0
            or seen.seen != seen.time
        ):
            self.cancel()
            return None
        if boss or seen.boss_active:
            if not seen.on_miller(target) or seen.rigid:
                return None
            if target.source == "FOLO":
                # Require the current attackable pack and a localized
                # body. A model proposal or nameplate alone cannot cast.
                body = seen.miller_xy
                if not body or not (striking or approaching) or target not in seen.pack:
                    return None
                x, y = body
                if target.score < 0.76 or math.hypot((x - hero[0]) * seen.aspect, y - hero[1] + 0.026) > 0.238:
                    return None
                self.started = now
                self.aim = x, y + 0.018
                self.group = None
                return self.aim, True
        elif target.source == "FOLO" and (striking or approaching):
            # A red bar appears only after the first hit. Two observations
            # of a tight, advancing group let us begin the cast before contact.
            group = approaching_pack(seen, hero)
            if group is None or now - seen.last_kill < 0.90:
                self.group = None
                return None
            if self.group is not None and seen.time == self.group_time:
                return None
            dt = seen.time - self.group_time

            def distance(point: Vec) -> float:
                return math.hypot((point[0] - hero[0]) * seen.aspect, point[1] - hero[1])

            stable = (
                self.group is not None
                and 0.035 <= dt <= 0.21
                and math.dist(group, self.group) < 0.085
                and distance(group) + 0.006 < distance(self.group)
            )
            self.group, self.group_time = group, seen.time
            if not stable:
                return None
            self.aim = group
            self.started = now
            self.group = None
            return self.aim, True
        elif not pack_in_cone(target, seen.pack, hero, seen.aspect):
            return None
        if not striking or target.source not in ("target outline", "health bar"):
            return None
        self.started = now
        self.aim = target.xy
        self.group = None
        return self.aim, True
