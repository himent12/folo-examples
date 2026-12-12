"""Boss-only flash detection and escape on synthetic Riverbank scenes."""

import unittest

import numpy as np
from live_poe2_encounter import arena_reposition, melee_command, observe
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
        from dataclasses import replace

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
        self.assertTrue(act(3.05, narrow).roll)
        self.assertFalse(act(3.10, narrow).roll)
