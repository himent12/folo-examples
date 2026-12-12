"""Starter Monk life-flask calibration and wall-aware emergency movement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from live_poe2_checkpoint import CheckpointRetreat
from live_poe2_control import ControllerConfig, TapStatus
from live_poe2_miller import flank
from live_poe2_path import MapRoute, clearance_in
from live_poe2_steps import _finite
from live_poe2_volley import sidestep

if TYPE_CHECKING:
    from live_poe2_encounter import Encounter

Vec = tuple[float, float]


@dataclass
class FlaskPlan:
    """Remember life at the last accepted key-down. Offline runs simulate successful taps."""

    last_hp: float = 1.0
    confirmed_at: float = -math.inf
    simulated_at: float = -math.inf

    def reset(self, now: float) -> None:
        """A pause can precede acknowledgement. Discard every pre-pause life sample."""
        self.confirmed_at = now
        self.last_hp = 1.0
        self.simulated_at = -math.inf

    def request(self, hp: float, scene: Encounter | None, now: float, status: TapStatus | None) -> bool:
        """Use the dispatcher's actual cooldown in live play and simulate it in offline replays."""
        if status is None:
            ready = now - self.simulated_at >= ControllerConfig.flask_cooldown_s
        else:
            ready = status.flask_ready
            if status.last_flask and status.last_flask[0] > self.confirmed_at:
                self.confirmed_at, self.last_hp = status.last_flask
        if hp >= 0.80:
            self.last_hp = 1.0
        fill = scene.flask if scene else None
        if not ready or (fill is not None and fill < 0.10):
            return False
        threshold = 0.72 if fill is None else (0.54 if fill < 0.39 else 0.64)
        if scene and scene.boss_active and fill is not None and fill >= 0.39:
            threshold = 0.76
        if 0.0 < hp < threshold and hp <= self.last_hp - 0.14:
            if status is None:
                self.last_hp, self.simulated_at = hp, now
            return True
        return False


def life_flask_fill(frame: np.ndarray) -> float | None:
    """Measure the first red bottle on the keyboard HUD, or return None for unknown layouts.

    Match the glass shoulder, dark bezel and blue second bottle before reading
    the liquid. Empty glass and a hidden HUD must lead to different decisions.
    """
    # Empty glass and the first usable dose are visually distinct. Below
    # one dose the liquid disappears, even with charges left in the tooltip.
    if frame.ndim != 3 or frame.shape[2] < 3:
        return None
    h, w = frame.shape[:2]
    if h < 540 or abs(w / h - 16 / 9) > 0.03 or frame.dtype != np.uint8:
        return None
    scale = h / 720

    def roi(x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
        return frame[round(y0 * scale) : round(y1 * scale), round(x0 * scale) : round(x1 * scale), :3]

    shoulder = roi(168, 172, 669, 675).mean()
    bezel = roi(160, 164, 669, 675).mean()
    if shoulder < max(bezel + 15, bezel * 1.35):
        return None
    # Normalize each channel against the adjacent shadow and silver hotkey
    # highlight. This also handles dim HUDs and a red damage vignette.
    dark = roi(157, 164, 674, 702).mean(axis=(0, 1), dtype=np.float32)
    key = roi(168, 180, 706, 718).reshape(-1, 3)
    k = round(0.95 * (len(key) - 1))
    span = np.partition(key, k, axis=0)[k] - dark
    if span.min() < 8:
        return None
    mana = (roi(202, 210, 685, 701) - dark) / span
    if (mana[:, :, 2] - mana[:, :, 0]).mean() < 0.22:
        return None

    def red_rows(y0: int, y1: int) -> np.ndarray:
        r, g, b = ((roi(170, 174, y0, y1) - dark) / span).transpose(2, 0, 1)
        return (r - np.maximum(g, b)).mean(axis=1) > 0.16

    body = red_rows(669, 704)
    if not body[-max(2, round(4 * scale)) :].any():
        return 0.0
    # Only count the neck and the two rows concealed by the leather tie
    # when the liquid reaches the top of the body.
    filled = int(body.sum())
    if body[: max(1, round(3 * scale))].all():
        neck = red_rows(663, 667)
        if neck.any():
            filled += int(neck.sum()) + round(669 * scale) - round(667 * scale)
    return filled / (round(704 * scale) - round(663 * scale))


def has_active_threat(tel: dict) -> bool:
    """Pause non-combat campaign actions for danger visible in the latest model result."""
    risk = _finite(tel.get("cur_threat_risk"), 0.0)
    if risk >= 0.35 or _finite(tel.get("hp_pct"), 1.0) < 0.72:
        return True
    raw_boxes = tel.get("cur_boxes")
    if isinstance(raw_boxes, (list, tuple)):
        for b in raw_boxes:
            if not isinstance(b, dict):
                continue
            cid = b.get("class_id")
            if isinstance(cid, bool) or cid not in (1, 2, 3):
                continue
            if _finite(b.get("score"), 0.0) >= 0.34:
                return True
    return False


def pack_roll_requested(tel: dict) -> bool:
    """Use a valid encounter critic's roll vote only on a policy tick."""
    return (
        tel.get("recommendation_valid") is True
        and tel.get("chosen_action_id") == 5
        and tel.get("mode") in ("reflex", "fast_actor", "hybrid")
        and "+encounter_q" in str(tel.get("rl_mode", ""))
    )


def _pack_exit(scene: Encounter, route: MapRoute) -> Vec | None:
    """Confirm three distinct enemies at arm's length and find an open lane between them."""
    actors: list[Vec] = []
    # Use a single source for counting. The two ends of a large outline and
    # the health bar may all belong to the same model box.
    for target in sorted(scene.pack, key=lambda t: -t.score):
        if target.source != "FOLO" or target.score < 0.58:
            continue
        x = (target.xy[0] - 0.5) * scene.aspect
        y = target.xy[1] - 0.45
        if not 0.025 < math.hypot(x, y) < 0.20:
            continue
        if all(math.hypot(x - a, y - b) >= 0.058 for a, b in actors):
            actors.append((x, y))
    if len(actors) < 3:
        return None

    # Test the whole roll segment, since a clear landing can still point
    # directly through an enemy. Favor wider gaps and open terrain.
    best, direction = -math.inf, None
    for i, free in enumerate(route.clearance):
        if free < 6:
            continue
        x, y = math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)
        gap = min(math.hypot(a, b) if a * x + b * y <= 0 else abs(a * y - b * x) for a, b in actors)
        if gap < 0.025:
            continue
        pressure = sum((a * x + b * y) / math.hypot(a, b) for a, b in actors) / len(actors)
        score = 5.0 * gap - pressure + 0.02 * min(14, free)
        if score > best:
            best, direction = score, (x, y)
    return direction


def _escape(route: MapRoute, away: Vec) -> Vec | None:
    # Favor open space along recently traversed ground. A corner or the
    # shoreline can make walking directly away from the enemy impossible.
    back = next(((x, y) for x, y in reversed(route.trail) if math.hypot(x, y) >= 12), None)
    choices = []
    for i, free in enumerate(route.clearance):
        if free < 3:
            continue
        theta = i * math.pi / 4
        x, y = math.cos(theta), math.sin(theta)
        alignment = x * away[0] + y * away[1]
        if alignment < -0.4:
            continue
        familiar = (x * back[0] + y * back[1]) / math.hypot(*back) if back else 0.0
        value = 3.2 * alignment + 1.4 * familiar + min(free, 12) / 4
        choices.append((value, (x, y)))
    return max(choices)[1] if choices else None


@dataclass(frozen=True)
class Withdrawal:
    """A short break from combat, or a request for manual recovery in safe space."""

    direction: Vec | None
    roll: bool = False
    volley: bool = False
    boss: bool = False
    checkpoint: bool = False
    crowd: bool = False


class Survival:
    """Bounded movement after burst damage, with hysteresis for an exhausted flask."""

    def __init__(self) -> None:
        self._hp: float | None = None
        self._hurt = self._last_threat = self._until = self._last_roll = -math.inf
        self._away: Vec | None = None
        self._empty_since: float | None = None
        self._sidestep: Vec | None = None
        self._cross_until = self._last_flash = -math.inf
        self._roll_due = math.inf
        self._boss_dodge = False
        self._leaving_pack = False
        self._airborne = False
        self._prompt_since: float | None = None
        self._warning_origin: Vec | None = None
        self._retreat = CheckpointRetreat()

    def _evade_quill(
        self,
        source: Vec,
        route: MapRoute,
        heading: Vec,
        now: float,
        tap_status: TapStatus | None,
        *,
        airborne: bool,
        others: tuple[Vec, ...] = (),
    ) -> Withdrawal | None:
        direction = sidestep(source, route.clearance, heading, airborne=airborne, others=others)
        if direction is None:
            return None
        self._sidestep = direction
        self._boss_dodge = self._leaving_pack = False
        self._airborne = airborne
        self._cross_until = now + 0.48
        if tap_status is None:
            self._last_roll = now
        return Withdrawal(direction, roll=True, volley=True)

    def can_wind_up(self, now: float) -> bool:
        """Avoid starting a slow attack immediately after a hit or during a delayed slam."""
        return now - self._hurt >= 0.43 and now >= self._cross_until

    def update(
        self,
        now: float,
        hp: float,
        scene: Encounter,
        route: MapRoute,
        heading: Vec,
        *,
        roll_vote: bool = False,
        tap_status: TapStatus | None = None,
    ) -> Withdrawal | None:
        """Never use a stale threat or an unknown flask as proof of exhaustion."""
        if tap_status is not None:
            # Only a confirmed key-down consumes the roll in live play.
            self._last_roll = tap_status.last_dodge
        hit = self._hp is not None and self._hp - hp >= 0.075
        self._hp = hp
        if hit:
            self._hurt = now
        target = scene.target
        away = None
        if target and now - scene.seen <= 0.25 and target.source in ("FOLO", "target outline", "health bar"):
            dx = (0.50 - target.xy[0]) * scene.aspect
            dy = 0.46 - target.xy[1]
            d = math.hypot(dx, dy)
            if 0.01 < d < 0.38:
                away = dx / d, dy / d
                self._last_threat = now
        if scene.flask is not None and scene.flask < 0.10:
            if self._empty_since is None:
                self._empty_since = now
        else:
            if self._empty_since is not None:
                self._retreat = CheckpointRetreat()
            self._empty_since = None
        # A just-used last flask takes time to restore life. Look for a
        # sustained empty bottle before treating its effect as exhausted.
        depleted = scene.flask is not None and self._empty_since is not None and now - self._empty_since >= 1.15
        critical = 0 < hp < (0.55 if depleted else 0.40)
        if not scene.dodge_prompt:
            self._prompt_since = None
        elif scene.boss_active and 0 <= now - scene.time < 0.19:
            if self._prompt_since is None:
                self._prompt_since = now
            # The tutorial freezes the arena with the Miller overlapping
            # the Monk. A bearing derived from the two bodies is unreliable.
            # Choose the widest open side and issue only one roll per prompt.
            free = max(route.clearance)
            if free >= 4 and self._last_roll < self._prompt_since and now - self._last_roll > 0.7:
                i = route.clearance.index(free)
                self._sidestep = (math.cos(i * math.pi / 4), math.sin(i * math.pi / 4))
                self._boss_dodge = True
                self._warning_origin = None
                self._roll_due = math.inf
                self._last_flash = self._last_roll = now
                self._cross_until = now + 0.60
                return Withdrawal(self._sidestep, roll=True, boss=True)
        # A glowing ring is an early warning. The Miller can turn to track a
        # roll for about a second before the charge or slam lands. Start on a
        # tangent and spend the single roll nearer commitment, even if a
        # minion or a health change would otherwise interrupt the manoeuvre.
        if (
            scene.boss_active
            and scene.boss_flash
            and 0 <= now - scene.time < 0.19
            and now - self._last_flash > 1.78
            and not scene.dodge_prompt
        ):
            warning = scene.boss_flash
            direction = sidestep(warning, route.clearance, heading, boss=True)
            if direction is not None:
                self._sidestep = direction
                self._boss_dodge = True
                self._warning_origin = warning[0], warning[1] + 0.055
                self._last_flash = scene.time
                # The opening rush from the barricade is faster than the
                # close tracking slam. All timing is in capture seconds.
                far = math.hypot((warning[0] - 0.5) * scene.aspect, warning[1] - 0.405) > 0.44
                self._roll_due = scene.time + (0.55 if far else 1.02)
                self._cross_until = scene.time + (1.36 if far else 1.73)
        if self._boss_dodge and self._sidestep:
            if scene.boss_active and now < self._cross_until and 0 <= now - scene.time <= 0.25:
                # Continue in the same direction through the roll. Recompute
                # the tangent if the boss turns or the shoreline closes in.
                if self._warning_origin is not None and (
                    (now - self._last_flash >= 0.32 and now - self._last_roll > 0.40)
                    or clearance_in(route, self._sidestep) < 3
                ):
                    side = flank(scene.miller_xy, self._warning_origin, self._sidestep, route, heading)
                    if side is not None:
                        self._sidestep = side
                if clearance_in(route, self._sidestep) >= 3:
                    roll = self._roll_due <= now <= self._roll_due + 0.25 and now - self._last_roll >= 1.20
                    if roll and tap_status is None:
                        self._last_roll = now
                        self._roll_due = math.inf
                    return Withdrawal(self._sidestep, roll, boss=True)
            self._boss_dodge = False
            self._sidestep = None
            self._roll_due = math.inf
        # An incoming quill can outlive its source and arrive between consecutive
        # strikes. Keep moving across its path even if the first hit lowered life.
        rays = scene.quills if not scene.boss_active else None
        can_roll = now - self._last_roll >= 1.20
        if rays and rays.incoming and can_roll and 0 <= now - scene.time < 0.15:
            dodge = self._evade_quill(
                rays.incoming, route, heading, now, tap_status, airborne=True, others=rays.others
            )
            if dodge is not None:
                return dodge
        if self._airborne and self._sidestep and not self._leaving_pack and now < self._cross_until:
            if not scene.boss_active and clearance_in(route, self._sidestep) >= 3:
                return Withdrawal(self._sidestep, volley=True)
            self._sidestep = None
        if self._empty_since is not None and scene.flask is not None and 0 < hp < 0.55:
            retreat = self._retreat.update(now, scene.time, scene.checkpoint, route, away)
            if retreat is not None:
                roll = now - self._last_roll > 1.25 and clearance_in(route, retreat) >= 6
                if roll:
                    self._last_roll = now
                self._sidestep = None
                return Withdrawal(retreat, roll, checkpoint=True)
            if self._retreat.done and depleted:
                return Withdrawal(None)
            if (
                scene.checkpoint is not None
                and not away
                and now - self._empty_since < 0.18
                and not self._retreat.done
                and scene.boss_active
            ):
                # Wait for a second reading before choosing a direction.
                # Avoid charging a distant boss on the first frame after a pause.
                return Withdrawal((0.0, 0.0), checkpoint=True)
        if not critical:
            self._away = None
            self._until = -math.inf
            # A blocked flight path can still leave a good escape from a
            # different windup. Give checkpoint recovery the first choice.
            charge = scene.windup
            if charge and can_roll and 0 <= now - scene.time < 0.19 and charge.ready(now):
                dodge = self._evade_quill(charge.xy, route, heading, now, tap_status, airborne=False)
                if dodge is not None:
                    return dodge
            if self._sidestep and now < self._cross_until and clearance_in(route, self._sidestep) >= 3:
                return Withdrawal(self._sidestep, volley=not self._leaving_pack, crowd=self._leaving_pack)
            self._sidestep = None
            # A learned roll vote alone is insufficient. An isolated large
            # target can have the same score as a genuine encirclement.
            if (
                roll_vote
                and 0 <= now - scene.time < 0.19
                and now - self._last_roll > 1.25
                and not scene.windup
                and not scene.boss_flash
                and not scene.dodge_prompt
            ):
                direction = _pack_exit(scene, route)
                if direction is not None:
                    self._leaving_pack = True
                    self._sidestep = direction
                    self._cross_until = now + 0.36
                    self._last_roll = now
                    return Withdrawal(direction, roll=True, crowd=True)
            return None

        self._sidestep = None

        if now >= self._until and (away or now - self._hurt < 0.38) and now - self._last_roll > 1.25:
            self._away = away or (-heading[0], -heading[1])
            self._until = now + 0.64
        if self._away and now < self._until:
            v = _escape(route, self._away)
            if v:
                roll = now - self._last_roll > 1.25
                if roll:
                    self._last_roll = now
                return Withdrawal(v, roll)
        if depleted and now - max(self._last_threat, self._hurt) > 0.45:
            return Withdrawal(None)
        return None
