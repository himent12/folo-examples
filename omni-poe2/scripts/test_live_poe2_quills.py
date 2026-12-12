"""Causal warnings from synthetic Riverbank projectile, impact and lighting sequences."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace

import numpy as np
from live_poe2_control import TapStatus
from live_poe2_encounter import Encounter, observe
from live_poe2_path import MapRoute
from live_poe2_quills import Quills, scan_quills
from live_poe2_survival import Survival
from live_poe2_volley import Windup, sidestep

HERO_X, HERO_Y = 320, 164
WORK_H, WORK_W = 360, 640


def dark_beach(seed: int = 7, shape: tuple[int, int] = (WORK_H, WORK_W)) -> np.ndarray:
    """Dark blue-grey Riverbank ground."""
    rng = np.random.default_rng(seed)
    base = rng.integers(8, 28, (*shape, 1), dtype=np.uint8)
    return np.clip(base + np.array([0, 4, 12], dtype=np.uint8), 0, 255).astype(np.uint8)


def draw_quill_streak(
    frame: np.ndarray,
    tail_xy: tuple[float, float],
    head_xy: tuple[float, float],
    *,
    thickness: int = 2,
    head_rgb: tuple[int, int, int] = (235, 138, 32),
    tail_rgb: tuple[int, int, int] = (170, 62, 18),
) -> None:
    """Draw a synthetic fiery quill streak with thermal gradient from tail to head."""
    h, w = frame.shape[:2]
    x0, y0 = tail_xy
    x1, y1 = head_xy
    steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
    for k in range(steps + 1):
        u = k / steps
        x = round(x0 + u * (x1 - x0))
        y = round(y0 + u * (y1 - y0))
        col = tuple(round(tail_rgb[c] + u * (head_rgb[c] - tail_rgb[c])) for c in range(3))
        for dy in range(-thickness // 2, thickness // 2 + 1):
            for dx in range(-thickness // 2, thickness // 2 + 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    frame[yy, xx] = col


def draw_blob(
    frame: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int],
) -> None:
    """Draw a filled circular patch."""
    h, w = frame.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius
    frame[mask] = rgb


class QuillRaySyntheticTests(unittest.TestCase):
    def test_single_frame_incoming_rays_near_outer_edges(self) -> None:
        # Test top border (y~0.06), far left (x~0.11), far right (x~0.88), bottom center gap (y~0.80)
        cases = [
            ("top_edge", (315, 16), (318, 60)),
            ("far_left", (55, 162), (105, 163)),
            ("far_right", (580, 166), (528, 165)),
            ("bottom_gap", (305, 310), (312, 265)),
            ("upper_left", (120, 64), (168, 92)),
        ]
        bg = dark_beach(1)
        for name, tail, head in cases:
            with self.subTest(edge=name):
                st0 = scan_quills(bg, 0.0, None, (0.0, 0.0))
                self.assertIsNone(st0.incoming)
                fr = bg.copy()
                draw_quill_streak(fr, tail, head, thickness=3)
                st1 = scan_quills(fr, 0.12, st0, (0.0, 0.0))
                self.assertIsNotNone(st1.incoming, f"missed {name}")
                step = sidestep(st1.incoming, (10,) * 8, (1.0, 0.0))
                self.assertIsNotNone(step, f"sidestep failed for {name}")

    def test_two_frame_tracking_from_muzzle_spark_and_short_edge_streak(self) -> None:
        bg = dark_beach(2)
        # Frame 0: dark background
        st = scan_quills(bg, 0.0, None, (0.0, 0.0))
        # Frame 1: compact launch spark near top-right (too round to trigger single_ray)
        f1 = bg.copy()
        draw_blob(f1, 410, 56, 5.5, (195, 92, 22))
        st = scan_quills(f1, 0.08, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)
        # Frame 2 (7.7 Hz dt=0.13s): short 22px streak advancing toward hero along same ray
        f2 = bg.copy()
        draw_quill_streak(f2, (402, 66), (386, 86), thickness=3)
        st = scan_quills(f2, 0.21, st, (0.0, 0.0))
        self.assertIsNotNone(st.incoming)

    def test_rejects_stationary_torch_even_when_camera_pans(self) -> None:
        bg = dark_beach(3)
        st = None
        # Camera pans right (+12 px/frame on screen) while torch stays fixed in world
        for k in range(5):
            fr = bg.copy()
            tx = 220 + k * 12
            ty = 140
            # Diffuse torch glow + flickering narrow core
            draw_blob(fr, tx, ty, 16, (160, 82, 20))
            draw_quill_streak(fr, (tx - 15, ty - 4), (tx + 15, ty + 4), thickness=3)
            shift = (12 / WORK_W, 0.0) if k > 0 else (0.0, 0.0)
            st = scan_quills(fr, k * 0.10, st, shift)
            self.assertIsNone(st.incoming, f"false alarm on static torch frame {k}")

    def test_rejects_stationary_loot_beam_and_level_up_flash(self) -> None:
        bg = dark_beach(4)
        st = scan_quills(bg, 0.0, None, (0.0, 0.0))
        # 1) Stationary golden loot beam offset to lower-right
        loot = bg.copy()
        loot[210:275, 430:436] = (210, 175, 78)  # pale gold vertical beam
        st = scan_quills(loot, 0.11, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)
        # 2) Level-up golden pillar + broad glow centered above hero
        lvl = bg.copy()
        lvl[25:165, 314:326] = (235, 198, 95)
        draw_blob(lvl, 320, 145, 36, (190, 152, 68))
        st = scan_quills(lvl, 0.22, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)

    def test_rejects_falling_thunder_blue_lightning_and_fading_embers(self) -> None:
        bg = dark_beach(5)
        st = scan_quills(bg, 0.0, None, (0.0, 0.0))
        # Frame 1: Falling Thunder lightning (blue plasma + orange streaks shooting lower-left)
        f1 = bg.copy()
        draw_quill_streak(f1, (295, 185), (245, 225), thickness=3)
        draw_blob(f1, 265, 205, 14, (80, 110, 240))  # blue-purple lightning halo
        st = scan_quills(f1, 0.10, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)
        # Frame 2: Blue disappears, leaving fading orange scorch ember along same bearing
        f2 = bg.copy()
        draw_quill_streak(f2, (255, 218), (288, 191), thickness=2)
        st = scan_quills(f2, 0.20, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)

    def test_rejects_outgoing_and_tangential_streaks_and_burning_hero(self) -> None:
        bg = dark_beach(6)
        st = scan_quills(bg, 0.0, None, (0.0, 0.0))
        # 1) Outgoing streak (hot tip pointing AWAY from hero, and moving away across 2 frames)
        out1 = bg.copy()
        draw_quill_streak(out1, (345, 138), (380, 102), thickness=3)  # head is FAR from hero
        st = scan_quills(out1, 0.10, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)
        out2 = bg.copy()
        draw_quill_streak(out2, (368, 115), (410, 72), thickness=3)  # moved farther away
        st = scan_quills(out2, 0.20, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)

        # 2) Tangential streak missing hero by wide margin (d_perp > 80 px)
        tan = bg.copy()
        draw_quill_streak(tan, (140, 60), (220, 60), thickness=3)
        st = scan_quills(tan, 0.32, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)

        # 3) Burning debuff flames right on hero body
        burn = bg.copy()
        draw_blob(burn, HERO_X, HERO_Y - 8, 14, (185, 95, 20))
        st = scan_quills(burn, 0.44, st, (0.0, 0.0))
        self.assertIsNone(st.incoming)

    def test_nearest_streak_wins_over_unrelated_spark_in_either_direction(self):
        for approaching in (True, False):
            with self.subTest(approaching=approaching):
                before, after = dark_beach(), dark_beach()
                if approaching:
                    draw_quill_streak(before, (443, 164), (423, 164))
                    draw_quill_streak(before, (362, 164), (348, 164))
                else:
                    draw_quill_streak(before, (368, 164), (388, 164))
                    draw_quill_streak(before, (460, 164), (474, 164))
                draw_quill_streak(after, (415, 164), (393, 164))
                history = scan_quills(before, 0, None, (0, 0))
                for sparks in (history.sparks, history.sparks[::-1]):
                    current = scan_quills(after, 0.10, replace(history, sparks=sparks), (0, 0))
                    self.assertEqual(current.incoming is not None, approaching)

    def test_static_light_between_hero_and_new_projectile_does_not_veto_it(self):
        before = dark_beach()
        draw_blob(before, 380, 164, 5, (195, 92, 22))
        after = before.copy()
        draw_quill_streak(after, (490, 164), (438, 164))
        old = scan_quills(before, 0, None, (0, 0))
        self.assertIsNotNone(scan_quills(after, 0.1, old, (0, 0)).incoming)

    def test_trailing_quill_can_cross_the_leaders_previous_position(self):
        before, after = dark_beach(), dark_beach()
        draw_quill_streak(before, (415, 164), (393, 164))
        draw_quill_streak(before, (475, 164), (453, 164))
        draw_quill_streak(after, (435, 164), (413, 164))
        old = scan_quills(before, 0, None, (0, 0))
        for sparks in (old.sparks, old.sparks[::-1]):
            new = scan_quills(after, 0.1, replace(old, sparks=sparks), (0, 0))
            self.assertIsNotNone(new.incoming)
            self.assertAlmostEqual(new.incoming[0], 424 / 640, places=2)

    def test_static_spark_beside_the_ray_is_not_its_predecessor(self):
        for dx, dy in ((0, 0), (12, 8), (-8, -4)):
            with self.subTest(pan=(dx, dy)):
                before, after = dark_beach(), dark_beach()
                before[179 - dy : 182 - dy, 398 - dx : 402 - dx] = (195, 92, 22)
                after[179:182, 398:402] = (195, 92, 22)
                draw_quill_streak(before, (443 - dx, 164 - dy), (423 - dx, 164 - dy))
                draw_quill_streak(after, (415, 164), (393, 164))
                history = scan_quills(before, 0, None, (0, 0))
                self.assertIsNotNone(scan_quills(after, 0.1, history, (dx / 640, dy / 360)).incoming)

    def test_distant_spark_does_not_turn_a_hot_outgoing_tip_into_a_threat(self):
        before, after = dark_beach(), dark_beach()
        draw_blob(before, 500, 164, 5, (195, 92, 22))
        draw_quill_streak(after, (375, 164), (400, 164))
        history = scan_quills(before, 0, None, (0, 0))
        self.assertIsNone(scan_quills(after, 0.10, history, (0, 0)).incoming)

    def test_crossfire_uses_an_open_lane_even_with_a_blocked_first_bearing(self):
        frame = dark_beach()
        draw_quill_streak(frame, (520, 164), (480, 164))
        draw_quill_streak(frame, (324, 300), (324, 260))
        quills = scan_quills(frame, 1.0, None, (0, 0))
        self.assertGreater(quills.incoming[0], 0.7)
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (10, 1, 1, 1, 10, 1, 1, 1))
        scene = Encounter(1.0, route.walls, (), None, 1.0, 16 / 9, quills=quills)
        escape = Survival().update(1.0, 1.0, scene, route, (1, 0))
        self.assertIsNotNone(escape)
        self.assertTrue(escape.roll and escape.volley)
        self.assertLess(escape.direction[0], -0.9)
        self.assertIsNone(Survival().update(1.0, 1.0, scene, replace(route, clearance=(2,) * 8), (1, 0)))

    def test_blocked_quill_can_still_evade_a_second_windup(self):
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (10, 1, 1, 1, 10, 1, 1, 1))
        quills = Quills(1.0, (0.75, 0.46), None)
        scene = Encounter(
            1.0,
            route.walls,
            (),
            None,
            1.0,
            16 / 9,
            quills=quills,
            windup=Windup((0.50, 0.67), 0.85, 10, 2, True),
        )
        for now in (1.0, 1.17):
            with self.subTest(now=now):
                step = Survival().update(now, 1.0, scene, route, (1, 0))
                self.assertIsNotNone(step)
                self.assertTrue(step.volley and step.roll)
                self.assertGreater(step.direction[0], 0.9)
        self.assertIsNone(Survival().update(1.20, 1.0, scene, route, (1, 0)))

    def test_only_airborne_quills_interrupt_a_checkpoint_retreat(self):
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (10,) * 8)
        for airborne in (False, True):
            with self.subTest(airborne=airborne):
                guard = Survival()
                scene = Encounter(0, route.walls, (), None, 0, 16 / 9, flask=0.0, checkpoint=(0.28, 0.49))
                self.assertIsNone(guard.update(0, 0.50, scene, route, (1, 0)))
                next_scan = replace(
                    scene,
                    time=0.15,
                    windup=Windup((0.50, 0.67), 0, 10, 2, True),
                    quills=Quills(0.15, (0.75, 0.46), None) if airborne else None,
                )
                step = guard.update(0.15, 0.50, next_scan, route, (1, 0))
                self.assertTrue(step.roll)
                self.assertEqual(step.checkpoint, not airborne)
                self.assertEqual(step.volley, airborne)

    def test_short_streak_needs_recent_motion_evidence(self):
        seed = dark_beach()
        draw_blob(seed, 410, 56, 5.5, (195, 92, 22))
        frame = dark_beach()
        draw_quill_streak(frame, (402, 66), (386, 86), thickness=3)
        prev = scan_quills(seed, 0.5, None, (0, 0))
        for now in (0.4, 0.5, 0.51, 0.82):
            self.assertIsNone(scan_quills(frame, now, prev, (0, 0)).incoming)
        self.assertIsNotNone(scan_quills(frame, 0.6, prev, (0, 0)).incoming)

    def test_urgent_roll_on_live_pixel_cue_retries_and_stays_across_the_path(self):
        frame = dark_beach(8)
        draw_quill_streak(frame, (580, 166), (528, 165), thickness=3)
        rgb = np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)
        scene = observe(rgb, [], 1.0, None)
        self.assertIsNotNone(scene.quills.incoming)
        self.assertIsNone(observe(rgb, [], 1.0, None, boss_active=True).quills)
        heading = (1.0, 0.0)
        route = MapRoute(heading, None, np.zeros((1, 1)), (), None, (10,) * 8)
        guard = Survival()
        unconfirmed = TapStatus(True, None, -math.inf)
        for t in (1.0, 1.02):
            step = guard.update(t, 0.26, scene, route, heading, tap_status=unconfirmed)
            self.assertTrue(step.volley and step.roll)
            self.assertAlmostEqual(step.direction[0], 0.0)
        accepted = TapStatus(True, None, 1.02)
        for t in (1.04, 1.18, 1.36):
            current = scene if t == 1.04 else replace(scene, quills=None, time=t)
            crossed = guard.update(t, 0.26, current, route, heading, tap_status=accepted)
            self.assertTrue(crossed.volley and not crossed.roll)
            self.assertEqual(crossed.direction, step.direction)
        self.assertIsNone(guard.update(1.62, 1.0, scene, route, heading, tap_status=accepted))
        blocked = replace(route, clearance=(10, 1, 1, 1, 10, 1, 1, 1))
        self.assertIsNone(Survival().update(1.0, 1.0, scene, blocked, heading))
        self.assertIsNone(Survival().update(1.16, 1.0, scene, route, heading))


if __name__ == "__main__":
    unittest.main()
