"""Check the starter's response to burst damage and low charges on game-like pixels."""

import unittest
from dataclasses import replace

import numpy as np
from live_poe2_campaign import CampaignMacroBrain
from live_poe2_capture import parse_poe2_hud_orbs
from live_poe2_control import TapStatus
from live_poe2_encounter import Encounter, Target
from live_poe2_path import MapRoute
from live_poe2_survival import FlaskPlan, Survival, life_flask_fill, pack_roll_requested
from PIL import Image
from test_live_poe2_campaign import _FakeClock, _make_tel
from test_live_poe2_riverbank import beach


def bottles(height: int):
    frame = beach()
    frame[669:675, 168:172] = 175
    frame[685:701, 202:210] = (28, 66, 136)
    frame[706:718, 168:180] = 152
    frame[704 - height : 704, 170:175] = (193, 41, 27)
    frame[667:669, 170:175] = (36, 24, 13)
    return frame


class SurvivalTests(unittest.TestCase):
    def test_miller_healing_uses_confirmed_time_without_waiting_for_more_damage(self):
        scene = Encounter(0, np.zeros((1, 1)), (), None, 0, 16 / 9, boss_active=True, flask=0.65)
        for live in (True, False):
            plan = FlaskPlan()
            status = TapStatus(True, None, -10.0) if live else None
            self.assertFalse(plan.request(0.6, scene, 0, status))
            self.assertTrue(plan.request(0.35, scene, 0, status))
            if live:
                self.assertTrue(plan.request(0.35, scene, 0.03, status))
                status = TapStatus(True, (0.0, 0.35), -10.0)
            self.assertFalse(plan.request(0.23, scene, 1.24, status))
            self.assertFalse(plan.request(0.35, scene, 1.4, status))
            self.assertTrue(plan.request(0.23, scene, 1.4, status))
            if live:
                status = TapStatus(True, (1.4, 0.23), -10.0)
            self.assertFalse(plan.request(0.49, scene, 3.99, status))
            self.assertFalse(plan.request(0.49, replace(scene, flask=0.0), 4.1, status))
            self.assertTrue(plan.request(0.49, scene, 4.1, status))

    def test_tooltip_over_life_uses_the_paired_player_bars(self):
        for offset, pixels in ((0, 56), (-9, 31), (6, 17)):
            a = beach()
            # A checkpoint tooltip can fully cover the globe but leave the hero visible.
            a[552:718, :249] = (21, 18, 12)
            x = 612 + offset
            a[241:245, x : x + 56] = (48, 23, 18)
            a[241:245, x : x + pixels] = (30, 125, 40)
            a[246:249, x : x + 56] = (25, 69, 156)
            for width in (960, 1280, 1920):
                with self.subTest(width=width, pixels=pixels):
                    b = np.asarray(Image.fromarray(a).resize((width, width * 9 // 16)))
                    hp, _, visible, _ = parse_poe2_hud_orbs(b)
                    self.assertTrue(visible)
                    self.assertAlmostEqual(hp, pixels / 56, delta=0.035)
            # A stray green effect or an enemy red bar cannot invent extra life.
            a[246:249, x : x + 56] = (150, 24, 21)
            self.assertLess(parse_poe2_hud_orbs(a)[0], 0.03)

    def test_flask_needs_a_keyboard_hud_and_visible_glass(self):
        self.assertIsNone(life_flask_fill(beach()))
        for pixels in (0, 7, 14, 21, 28, 35, 41):
            original = Image.fromarray(bottles(pixels))
            for width in (960, 1280, 1920):
                with self.subTest(pixels=pixels, width=width):
                    image = np.asarray(original.resize((width, width * 9 // 16)))
                    self.assertAlmostEqual(life_flask_fill(image), pixels / 41, delta=0.05)

    def test_flask_distinguishes_first_use_under_vignette(self):
        for pixels in (0, 7, 35, 41):
            frame = bottles(pixels).astype(np.float32) * 0.45
            frame[:, :, 0] += 66
            self.assertAlmostEqual(life_flask_fill(frame.astype(np.uint8)), pixels / 41, delta=0.03)
        covered = bottles(41)
        covered[706:718, 168:180] = 0
        self.assertIsNone(life_flask_fill(covered))
        self.assertIsNone(life_flask_fill(covered[:, :, 0]))

    def test_burst_during_controller_cooldown_preserves_next_dose(self):
        for cooldown in (0.9, 1.2):
            with self.subTest(cooldown=cooldown):
                self._assert_burst_retry(cooldown)

    def _assert_burst_retry(self, cooldown):
        from live_poe2_control import ControllerConfig, DesktopController
        from test_live_poe2_control_and_build import DummyInputBackend

        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)
        cfg = ControllerConfig(enable_control=True, flask_cooldown_s=cooldown)
        backend = DummyInputBackend()
        controller = DesktopController(cfg, backend=backend, clock=clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)

        def use(elapsed, hp):
            clock.t = 100.0 + elapsed
            pending = brain.prepare_scan(bottles(41))
            tel, _ = brain.commit_scan_and_decide(
                pending, _make_tel(hp_pct=hp), tap_status=controller.tap_status
            )
            controller.apply(tel)
            return tel["control"]["buttons"]["life_flask"]

        self.assertTrue(use(0, 0.60))
        self.assertFalse(use(0.30, 0.44))
        self.assertFalse(use(0.60, 0.28))
        self.assertFalse(use(cooldown - 0.01, 0.28))
        self.assertTrue(use(cooldown + 0.01, 0.28))
        self.assertFalse(use(2 * cooldown + 0.05, 0.28))
        self.assertEqual(backend.events.count(("key", ("1", True))), 2)

    def test_healing_and_pause_cannot_resurrect_an_old_flask_threshold(self):
        from live_poe2_control import ControllerConfig, DesktopController
        from test_live_poe2_control_and_build import DummyInputBackend

        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)
        backend = DummyInputBackend()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)

        def tick(hp, delay=0.2, *, map_lost=False):
            stamp = clock.advance(delay)
            pending = brain.prepare_scan(bottles(41))
            if map_lost:
                pending = replace(pending, route=None)
            tel, _ = brain.commit_scan_and_decide(
                pending,
                dict(_make_tel(hp_pct=hp), captured_at=stamp),
                tap_status=controller.tap_status,
            )
            controller.apply(tel)
            if map_lost:
                self.assertEqual(tel["macro"]["state"], "MAP WAIT")
                self.assertTrue(tel["control"]["pause_inputs"])
            return tel["control"]["buttons"]["life_flask"]

        self.assertTrue(tick(0.14))
        brain.reset_runtime()  # Pause before the next tick can acknowledge this dose.
        controller.release_all()
        self.assertEqual(controller.tap_status.last_flask_at, clock())
        resumed = replace(controller.tap_status, flask_ready=True)
        arena = Encounter(
            clock() + 1, np.zeros((1, 1)), (), None, clock() + 1, 16 / 9, boss_active=True, flask=0.60
        )
        self.assertFalse(FlaskPlan().request(0.48, arena, clock() + 1, resumed))
        self.assertTrue(FlaskPlan().request(0.48, arena, clock() + 2.7, resumed))
        self.assertIsNone(controller.tap_status.last_flask)
        self.assertFalse(controller.tap_status.flask_ready)
        self.assertTrue(tick(0.50, 1.0))
        self.assertFalse(tick(0.50))  # Acknowledged by the planner.
        self.assertFalse(tick(0.50, map_lost=True))
        self.assertTrue(tick(0.55, 1.0))
        self.assertFalse(tick(0.90))
        brain.set_navigation_active(False)
        brain.set_navigation_active(True)
        self.assertFalse(tick(0.50))  # Physical cooldown remains in force.
        self.assertTrue(tick(0.50, 0.7))
        self.assertIsNotNone(controller.tap_status.last_flask)
        controller.set_armed(False)
        controller.set_armed(True)
        self.assertIsNone(controller.tap_status.last_flask)
        self.assertFalse(controller.tap_status.flask_ready)
        self.assertEqual(backend.events.count(("key", ("1", True))), 4)

    def test_failed_press_does_not_consume_dose_or_cooldown(self):
        from live_poe2_control import ControllerConfig, DesktopController
        from test_live_poe2_control_and_build import DummyInputBackend

        class RejectFirst(DummyInputBackend):
            rejected = False

            def key_event(self, key, down):
                if key == "1" and down and not self.rejected:
                    self.rejected = True
                    return False
                return super().key_event(key, down)

        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)
        backend = RejectFirst()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)

        def drink():
            stamp = clock.advance(0.03)
            tel, _ = brain.commit_scan_and_decide(
                brain.prepare_scan(bottles(41)),
                dict(_make_tel(hp_pct=0.60), captured_at=stamp),
                tap_status=controller.tap_status,
            )
            controller.apply(tel)
            return tel["control"]["buttons"]["life_flask"]

        self.assertTrue(drink())
        self.assertTrue(backend.rejected)
        self.assertTrue(controller.tap_status.flask_ready)
        self.assertIsNone(controller.tap_status.last_flask)
        self.assertTrue(drink())
        self.assertFalse(controller.tap_status.flask_ready)
        self.assertEqual(controller.tap_status.last_flask, (clock(), 0.60))
        self.assertFalse(drink())
        clock.advance(1.0)
        self.assertFalse(drink())
        self.assertEqual(backend.events.count(("key", ("1", True))), 1)

    def test_flask_not_spent_twice_and_empty_bottle_stops_new_fights(self):
        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)

        def tick(charges, hp, dt=0.13):
            clock.advance(dt)
            return brain.apply(bottles(charges), _make_tel(hp_pct=hp))

        self.assertFalse(tick(8, 0.59)["control"]["buttons"]["life_flask"])
        self.assertTrue(tick(8, 0.52)["control"]["buttons"]["life_flask"])
        self.assertFalse(tick(0, 0.52)["control"]["buttons"]["life_flask"])
        self.assertEqual(tick(0, 0.52)["macro"]["state"], "EXPLORE")
        wait = tick(0, 0.52, 1.2)
        self.assertEqual(wait["macro"]["state"], "LOW LIFE")
        self.assertTrue(wait["control"]["pause_inputs"])
        self.assertFalse(any(wait["control"]["buttons"].values()))
        self.assertEqual(tick(8, 0.94)["macro"]["state"], "EXPLORE")

    def test_escape_uses_open_space_and_never_rolls_twice_per_burst(self):
        route = MapRoute((1, 0), None, np.zeros((1, 1)), ((0, -22),), None, (6, 1, 2, 1, 1, 1, 10, 2))
        scene = Encounter(0, route.walls, (), Target((0.56, 0.46), "health bar", 0.93), 0, 1.78)
        guard = Survival()
        self.assertIsNone(guard.update(0, 0.85, scene, route, (1, 0)))
        withdrawal = guard.update(0.1, 0.34, scene, route, (1, 0))
        self.assertTrue(withdrawal.roll)
        self.assertAlmostEqual(withdrawal.direction[1], -1.0)
        self.assertFalse(guard.update(0.15, 0.33, scene, route, (1, 0)).roll)
        self.assertIsNone(guard.update(0.2, 0.8, scene, route, (1, 0)))
        self.assertIsNone(guard.update(0.31, 0.25, scene, replace(route, clearance=(1,) * 8), (1, 0)))

    def test_learned_roll_requires_a_valid_policy_tick(self):
        tel = {
            "chosen_action_id": 5,
            "recommendation_valid": True,
            "mode": "hybrid",
            "rl_mode": "Q+encounter_q3",
        }
        for mode in ("hybrid", "fast_actor", "reflex"):
            self.assertTrue(pack_roll_requested({**tel, "mode": mode}))
        for change in (
            {"mode": "mpc"},
            {"chosen_action_id": 0},
            {"recommendation_valid": False},
            {"rl_mode": "Q"},
        ):
            self.assertFalse(pack_roll_requested({**tel, **change}))

    def test_roll_vote_checks_distinct_fresh_threats_and_open_lane(self):
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        pack = tuple(Target((0.56, y), "FOLO", 0.85) for y in (0.37, 0.45, 0.53))
        scene = Encounter(0, route.walls, (), pack[0], 0, 1.78, pack=pack)
        agent = Survival()

        def step(scene=scene, now=0.0, route=route, vote=True):
            return agent.update(now, 0.85, scene, route, (1.0, 0.0), roll_vote=vote)

        self.assertIsNone(step(vote=False))
        self.assertIsNone(step(now=0.20))
        self.assertIsNone(step(replace(scene, pack=pack[:1] * 3)))
        boss = (pack[0], replace(pack[1], source="health bar"), replace(pack[2], source="target outline"))
        self.assertIsNone(step(replace(scene, boss_active=True, pack=boss)))
        self.assertIsNone(step(replace(scene, pack=pack[:2] + (replace(pack[2], source="FOLO proposal"),))))
        self.assertIsNone(step(route=replace(route, clearance=(2,) * 8)))
        self.assertIsNone(step(route=replace(route, clearance=(12,) + (2,) * 7)))
        dodge = step()
        self.assertTrue(dodge.crowd and dodge.roll)
        self.assertLess(dodge.direction[0], -0.5)
        follow = step(now=0.15, vote=False)
        self.assertTrue(follow.crowd and not follow.roll)
        self.assertEqual(follow.direction, dodge.direction)
        self.assertIsNone(step(replace(scene, time=0.48), now=0.48))
        self.assertTrue(step(replace(scene, time=1.3), now=1.3).roll)

    def test_unknown_fill_does_not_latch_a_stop(self):
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (8,) * 8)
        guard = Survival()
        for now in (0, 0.15, 1.5, 2.0, 4.1):
            scene = Encounter(now, route.walls, (), None, now, 1.78, flask=0.0 if now in (0, 2.0) else None)
            self.assertIsNone(guard.update(now, 0.5, scene, route, (1, 0)))
