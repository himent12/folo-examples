"""Boss-only flash detection and escape on synthetic Riverbank scenes."""

import unittest
from dataclasses import replace

import numpy as np
from live_poe2_control import TapStatus
from live_poe2_encounter import (
    Encounter,
    Target,
    arena_reposition,
    melee_command,
    observe,
)
from live_poe2_path import MapRoute
from live_poe2_survival import Survival
from test_live_poe2_riverbank import beach


def warning():
    frame = beach()
    frame[274:309, 702:734] = (202, 41, 83)
    return frame


class MillerTests(unittest.TestCase):
    def test_only_during_boss_fight_and_not_a_thin_outline(self):
        flash = warning()
        self.assertIsNone(observe(flash, [], 0, None).boss_flash)
        self.assertIsNotNone(observe(flash, [], 0, None, boss_active=True).boss_flash)
        for rgb in ((242, 89, 46), (113, 40, 62), (233, 224, 255)):
            flash[274:309, 702:734] = rgb
            flash[274:309, 732:734] = (240, 12, 68)
            flash[17:40, 400:880] = (240, 12, 68)
            self.assertIsNone(observe(flash, [], 0, None, boss_active=True).boss_flash)

    def test_deep_red_charge_beside_boss_bar_and_fire_rejection(self):
        scene = beach()
        scene[34:78, 948:981] = (195, 47, 53)
        seen = observe(scene, [], 0, None, boss_active=True)
        self.assertIsNotNone(seen.boss_flash)
        self.assertGreater(seen.boss_flash[0], 0.70)
        scene[34:78, 948:981] = (212, 64, 38)
        scene[44:61, 463:690] = (195, 47, 53)
        self.assertIsNone(observe(scene, [], 0, None, boss_active=True).boss_flash)

    def test_broken_warning_ring_ignores_crossed_hover_rim_and_white_core(self):
        # The outer rim of a hovered shoulder and a white impact can
        # coexist with the ring. Neither should trigger a roll alone.
        scene = beach()
        scene[222:225, 556:792] = (230, 14, 38)
        scene[164:230, 713:716] = (230, 14, 38)
        scene[194:199, 689:702] = (249, 199, 232)
        hidden = observe(scene, [], 0.0, None, boss_active=True)
        self.assertIsNone(hidden.boss_flash)
        y, x = np.ogrid[-32:33, -32:33]
        hoop = (abs(np.hypot(x, y) - 20) < 3.5) & (abs(x) > 3)
        scene[164:229, 664:729][hoop] = (204, 37, 34)
        pos = observe(scene, [], 0.14, hidden, boss_active=True).boss_flash
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 696 / 1280, delta=0.008)
        self.assertAlmostEqual(pos[1], 196 / 720, delta=0.012)
        self.assertIsNone(observe(scene, [], 0.14, hidden).boss_flash)

    def test_permanent_plate_does_not_turn_burning_wood_into_an_outline(self):
        frame = beach()
        frame[18:30, 520:760] = (132, 23, 22)
        frame[144:220:4, 704:744] = (115, 30, 31)
        fire = observe(frame, [], 0, None, boss_active=True)
        self.assertFalse(fire.visible)
        self.assertIsNone(fire.windup)
        frame[236:320, 557:561] = frame[236:320, 594:598] = (182, 24, 62)
        with_body = observe(frame, [], 0.13, fire, boss_active=True)
        self.assertEqual(with_body.target.source, "target outline")
        self.assertLess(with_body.target.xy[0], 0.5)

    def test_weak_distant_arena_box_can_be_inspected_but_not_chased(self):
        frame = beach()
        box = {"class_id": 1, "cx": 0.625, "cy": 0.19, "w": 0.11, "h": 0.24, "score": 0.59}
        scene = observe(frame, [box], 0, None, boss_active=True)
        self.assertEqual(scene.target.source, "FOLO proposal")
        self.assertIsNone(melee_command(scene, 0, (0.5, 0.46), None))
        for change in ({"score": 0.80}, {"cy": 0.42}, {"cx": 0.52, "cy": 0.43}):
            seen = observe(frame, [dict(box, **change)], 0, None, boss_active=True)
            self.assertIsNotNone(melee_command(seen, 0, (0.5, 0.46), None))

    def test_arena_reacquisition_leaves_corners_and_stays_in_open_space(self):
        def decide(clear):
            return arena_reposition(MapRoute((1, 0), None, np.zeros((1, 1)), (), None, clear))

        self.assertEqual(decide((9,) * 8), (0, 0))
        self.assertEqual(decide((1,) * 8), (0, 0))
        for i in range(8):
            clear = [6, 5, 14, 16, 6, 2, 2, 1]
            dx, dy = decide(clear[i:] + clear[:i])
            angle = (3 - i) * np.pi / 4
            self.assertGreater(dx * np.cos(angle) + dy * np.sin(angle), 0.99)

    def test_dodge_prompt_uses_one_roll_into_open_space(self):
        frame = beach()
        frame[430:487, 507:761] = 4
        frame[438:446, 606:664:2] = (174, 144, 51)
        frame[467:474, 538:733:2] = (170, 165, 140)
        self.assertFalse(observe(frame, [], 0, None).dodge_prompt)
        scene = observe(frame, [], 0, None, boss_active=True)
        self.assertTrue(scene.dodge_prompt)
        guard = Survival()
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (3, 2, 7, 15, 4, 1, 0, 1))
        roll = guard.update(0.05, 0.73, scene, route, (1, 0))
        self.assertTrue(roll.boss and roll.roll)
        self.assertLess(roll.direction[0], -0.6)
        self.assertGreater(roll.direction[1], 0.6)
        stuck = observe(frame, [], 2.1, None, boss_active=True)
        self.assertIsNone(guard.update(2.1, 0.73, stuck, route, (1, 0)))
        frame[467:479, 538:733] = 4
        self.assertFalse(observe(frame, [], 3.0, None, boss_active=True).dodge_prompt)

    def test_failed_tutorial_keypress_retries_until_confirmed(self):
        from live_poe2_control import ControllerConfig, DesktopController
        from live_poe2_navigation import make_nav_control
        from test_live_poe2_campaign import _FakeClock, _make_tel
        from test_live_poe2_control_and_build import DummyInputBackend

        class RejectDirectionThenSpace(DummyInputBackend):
            attempts = 0
            missed_direction = False

            def key_event(self, key, down):
                if key == "a" and down and not self.missed_direction:
                    self.missed_direction = True
                    return False
                if key == "space" and down:
                    self.attempts += 1
                    if self.attempts == 1:
                        return False
                return super().key_event(key, down)

        backend, clock, guard = RejectDirectionThenSpace(), _FakeClock(), Survival()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (3, 2, 7, 15, 4, 1, 0, 1))
        scene = replace(observe(beach(), [], clock(), None, boss_active=True), dodge_prompt=True)
        for attempt in range(3):
            now = clock.advance(0.03)
            step = guard.update(now, 0.73, scene, route, (1, 0), tap_status=controller.tap_status)
            self.assertTrue(step.boss and step.roll)
            dx, dy = step.direction
            ctrl = make_nav_control(dx=dx, dy=dy, cursor_mode="nav_unstuck", dodge=step.roll)
            controller.apply(_make_tel(control=ctrl))
            self.assertTrue(backend.missed_direction)
            self.assertEqual(backend.attempts, attempt)
        self.assertEqual(controller.tap_status.last_dodge, clock())
        now = clock.advance(1.5)
        scene = replace(scene, time=now)
        self.assertIsNone(guard.update(now, 0.73, scene, route, (1, 0), tap_status=controller.tap_status))
        self.assertEqual(backend.events.count(("key", ("space", True))), 1)

    def test_delayed_slam_retries_only_the_unacknowledged_press(self):
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        target = Target((0.585, 0.44), "FOLO", 0.92)
        scene = Encounter(0, route.walls, (), target, 0, 16 / 9, boss_active=True, miller_xy=target.xy)
        guard = Survival()

        def step(t, last=-10.0, *, blocked=False, age=0):
            now = replace(scene, time=t - age, seen=t - age, boss_flash=target.xy if not t else None)
            lanes = replace(route, clearance=(1,) * 8) if blocked else route
            return guard.update(t, 0.75, now, lanes, (1, 0), tap_status=TapStatus(True, None, last))

        self.assertIsNone(step(0))
        self.assertFalse(guard.can_wind_up(0.35))
        self.assertFalse(step(0.89).roll)
        self.assertIsNone(step(1.23, blocked=True))
        self.assertIsNone(step(1.25, age=0.18))
        self.assertTrue(step(1.27, 0.40).roll)
        self.assertTrue(step(1.32).roll)
        self.assertFalse(step(1.35, 1.33).roll)
        self.assertTrue(guard.can_wind_up(1.7))

    def test_repeat_swing_needs_continuous_real_contact(self):
        lanes = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        target = Target((0.58, 0.43), "FOLO", 0.94)
        scene = Encounter(0, lanes.walls, (), target, 0, 16 / 9, boss_active=True, miller_xy=target.xy)
        for change in ({"rigid": True}, {"miller_xy": None}, {"boss_active": False}, {"seen": -1}):
            guard = Survival()
            for i in range(18):
                t = i * 0.10
                current = replace(scene, time=t, seen=t)
                if i == 12:
                    current = replace(current, **change)
                self.assertIsNone(guard.update(t, 0.8, current, lanes, (1, 0)))
        guard = Survival()
        for i in range(17):
            scene = replace(scene, time=i * 0.1, seen=i * 0.1)
            move = guard.update(scene.time, 0.8, scene, lanes, (1, 0))
            if i < 16:
                self.assertIsNone(move)
        self.assertTrue(move.boss and move.roll)
        scene = replace(scene, time=1.7, seen=1.7)
        self.assertFalse(guard.update(1.7, 0.8, scene, lanes, (1, 0)).roll)
        self.assertIsNone(
            guard.update(
                1.71, 0.8, replace(scene, target=None), lanes, (1, 0), tap_status=TapStatus(True, None, 1.65)
            )
        )
        # A later confirmed escape has a different heading. Do not resume the old sidestep.
        scene = replace(scene, time=6.65, seen=6.65, miller_xy=None)
        self.assertIsNone(guard.update(6.65, 0.8, scene, lanes, (1, 0), tap_status=TapStatus(True, None, 6.60)))

    def test_moving_strike_respects_clearance_and_body_evidence(self):
        lanes = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        target = Target((0.58, 0.43), "FOLO", 0.94)
        scene = Encounter(0, lanes.walls, (), target, 0, 16 / 9, boss_active=True, miller_xy=target.xy)
        hero = (0.5, 0.46)
        aim, dx, dy, swing = melee_command(scene, 0, hero, lanes)
        self.assertTrue(swing and dy > 0 and dx > 0)
        self.assertAlmostEqual(aim.xy[1], target.xy[1] + 0.018)
        self.assertEqual(
            melee_command(scene, 0, hero, replace(lanes, clearance=(1,) * 8))[1:], (0.0, 0.0, True)
        )
        self.assertIsNone(melee_command(replace(scene, rigid=True), 0, hero, lanes))
        self.assertFalse(melee_command(replace(scene, miller_xy=None), 0, hero, lanes)[3])

    def test_roll_can_use_the_only_remaining_flank_when_a_lane_closes(self):
        guard = Survival()
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        scene = Encounter(
            0,
            route.walls,
            (),
            None,
            0,
            16 / 9,
            boss_active=True,
            boss_flash=(0.64, 0.405),
            miller_xy=(0.64, 0.46),
        )
        self.assertFalse(guard.update(0, 0.85, scene, route, (1, 0)).roll)
        scene = replace(scene, time=1.23, boss_flash=None)
        narrow = replace(route, clearance=(0, 0, 0, 3, 0, 0, 0, 0))
        move = guard.update(1.23, 0.85, scene, narrow, (1, 0))
        self.assertTrue(move.roll and move.direction[0] < 0 and move.direction[1] > 0)

    def test_slam_tracks_an_exit_even_while_the_monk_is_still_striking(self):
        guard = Survival()
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        scene = Encounter(
            0,
            route.walls,
            (),
            None,
            0,
            16 / 9,
            boss_active=True,
            boss_flash=(0.60, 0.405),
            miller_xy=(0.60, 0.46),
        )
        taps = TapStatus(True, None, -float("inf"))
        self.assertIsNone(guard.update(0, 0.85, scene, route, (1, 0), tap_status=taps))
        narrow = replace(route, clearance=(0, 0, 0, 3, 0, 0, 0, 0))
        scene = replace(scene, time=0.50, boss_flash=None, miller_xy=None)
        step = guard.update(0.50, 0.85, scene, narrow, (1, 0), tap_status=taps)
        self.assertIsNotNone(step)
        self.assertFalse(step.roll)
        move = guard.update(1.24, 0.85, replace(scene, time=1.24), narrow, (1, 0), tap_status=taps)
        self.assertTrue(move.roll and move.direction[0] < 0 and move.direction[1] > 0)

    def test_centered_warning_reacquires_a_bearing_without_restarting_the_timer(self):
        guard = Survival()
        lanes = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        scene = Encounter(0, lanes.walls, (), None, 0, 16 / 9, boss_active=True, boss_flash=(0.50, 0.405))
        self.assertIsNone(guard.update(0, 0.8, scene, lanes, (1, 0)))
        scene = replace(scene, time=0.25, boss_flash=(0.60, 0.405))
        self.assertFalse(guard.update(0.25, 0.8, scene, lanes, (1, 0)).roll)
        scene = replace(scene, time=1.28, boss_flash=None)
        self.assertTrue(guard.update(1.28, 0.8, scene, lanes, (1, 0)).roll)

    def test_circle_sends_the_checked_wasd_lane(self):
        from live_poe2_miller import circle
        from live_poe2_navigation import make_nav_control

        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (9, 1, 1, 1, 1, 1, 1, 1))
        dx, dy = circle((0.56, 0.351), (0.50, 0.46), 16 / 9, route)
        keys = make_nav_control(dx=dx, dy=dy, cursor_mode="melee_target")["buttons"]
        self.assertEqual([k for k, v in keys.items() if v], ["move_d"])

    def test_warnings_cross_the_attack_and_respect_walls_and_cooldown(self):
        guard = Survival()

        def act(t, clear):
            scene = observe(warning(), [], t, None, boss_active=True)
            route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, clear)
            return guard.update(t, 0.82, scene, route, (1, 0))

        narrow = (9, 2, 9, 1, 1, 1, 1, 1)
        self.assertIsNone(act(0, (1,) * 8))
        first = act(0.1, narrow)
        self.assertTrue(first.boss)
        self.assertFalse(first.roll)
        self.assertAlmostEqual(first.direction[1], 1)
        self.assertFalse(act(0.2, narrow).roll)
        self.assertIsNone(act(0.3, (1,) * 8))
        self.assertIsNone(act(1.7, narrow))
        self.assertFalse(act(2.0, narrow).roll)
        self.assertFalse(act(3.05, narrow).roll)
        self.assertTrue(act(3.23, narrow).roll)
        self.assertFalse(act(3.33, narrow).roll)
