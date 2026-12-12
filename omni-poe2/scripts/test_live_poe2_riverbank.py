"""Regression tests for the Riverbank starter Monk. All input goes to a recording backend."""

from __future__ import annotations

import math
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from live_poe2_campaign import CampaignMacroBrain, build_macro_from_args
from live_poe2_control import ControllerConfig, DesktopController
from live_poe2_encounter import (
    Encounter,
    Target,
    _motion,
    melee_command,
    observe,
    urgent_evasion,
)
from live_poe2_hud import PolicyAudit
from live_poe2_loop import FastControlLoop, _fresh_model
from live_poe2_navigation import RouteNavigator
from live_poe2_path import MapRoute, _path, clearance_in, open_detour, plan_route
from live_poe2_vision_ui import (
    MinimapAnalysis,
    detect_menu_or_dialog,
    scan_poe2_safety_fast,
)
from PIL import Image
from test_live_poe2_campaign import _FakeClock, _make_tel
from test_live_poe2_control_and_build import DummyInputBackend


def beach() -> np.ndarray:
    """Dark ground with a corner map that only opens to the south."""
    a = np.full((720, 1280, 3), (13, 27, 42), dtype=np.uint8)
    # Keep the mana orb present even in empty-life checkpoint fixtures.
    a[600:680, 1150:1225] = (24, 40, 172)
    a[93:98, 1184:1187] = (190, 119, 30)
    wall = (90, 91, 111)
    a[74:76, 1164:1207] = wall
    a[75:183, 1164:1166] = wall
    a[75:183, 1205:1207] = wall
    return a


def with_bar(x: int, y: int) -> np.ndarray:
    a = beach()
    a[y : y + 4, x - 24 : x + 24] = (148, 19, 35)
    return a


class PostCombatTests(unittest.TestCase):
    def test_nearly_empty_bar_keeps_body_center_below_the_full_rail(self):
        for length in (4, 8, 16):
            frame = beach()
            frame[466:468, 818:856] = (43, 22, 16)
            frame[466:468, 818 : 818 + length] = (144, 26, 24)
            target = observe(frame, [], 1, None).target
            self.assertEqual(target.source, "health bar")
            self.assertAlmostEqual(target.xy[0], 837 / 1280)
            self.assertAlmostEqual(target.xy[1], 520 / 720)
        # Amber text with a brown backing, an isolated red streak and
        # a bright torch do not qualify as a wounded target.
        frame[466:468, 818:834] = (132, 82, 78)
        self.assertIsNone(observe(frame, [], 1, None).target)
        frame[466:468, 818:834] = (144, 26, 24)
        frame[466:468, 834:856] = (12, 8, 9)
        self.assertIsNone(observe(frame, [], 1, None).target)
        frame[466:468, 834:856] = (43, 22, 16)
        frame[460:474, 818:834] = (145, 26, 24)
        self.assertIsNone(observe(frame, [], 1, None).target)

    def test_experience_gain_cancels_the_attack_and_follows_the_body(self):
        a = beach()
        a[-7:-4, 384:413] = (178, 129, 54)
        box = {"cx": 0.56, "cy": 0.46, "score": 0.92, "class_id": 1}
        old = observe(a, [box], 1.0, None)
        self.assertTrue(melee_command(old, 1.01, (0.5, 0.46), None)[3])
        a[-7:-4, 413:430] = (178, 129, 54)
        with mock.patch("live_poe2_encounter._motion", return_value=((0.0, 0.0), ((0.56, 0.46),))):
            shot = observe(a, [box], 1.1, old)
        self.assertEqual(shot.last_kill, 1.1)
        self.assertIsNone(melee_command(shot, 1.12, (0.5, 0.46), None))
        with mock.patch("live_poe2_encounter._motion", return_value=((0.07, 0.0), ())):
            moved = observe(a, [dict(box, cx=0.63)], 1.2, shot)
        self.assertIsNone(moved.target)
        self.assertAlmostEqual(moved.fallen[0], 0.63)
        # A second, live enemy's bar remains actionable over the same spot.
        a[279:283, 783:831] = (148, 19, 35)
        new = observe(a, [dict(box, cx=0.63)], 1.3, moved)
        self.assertEqual(new.target.source, "health bar")

    def test_static_proposal_and_loose_glints_do_not_provoke_an_attack(self):
        a = beach()
        a[-7:-4, 430:445] = (178, 129, 54)
        seen = observe(a, [{"cx": 0.56, "cy": 0.46, "score": 0.41, "class_id": 1}], 1, None)
        self.assertIsNone(seen.experience)
        self.assertEqual(seen.target.source, "FOLO proposal")
        self.assertIsNone(melee_command(seen, 1.1, (0.5, 0.46), None))


class PolicyAuditTests(unittest.TestCase):
    def test_invalid_outputs_break_runs_and_never_inflate_diversity(self) -> None:
        audit = PolicyAudit()
        self.assertIsNone(audit.report()["entropy_bits"])
        for action in ("Roll", "Roll", None, "Roll", "Hold", "Hold", "Hold"):
            audit.update({"chosen_action_name": action or "Other", "recommendation_valid": bool(action)})
        self.assertEqual(
            audit.report(),
            {
                "valid": 6,
                "invalid": 1,
                "actions": {"Roll": 3, "Hold": 3},
                "longest_run": 3,
                "dominant_fraction": 0.5,
                "entropy_bits": 1.0,
            },
        )


class RiverbankMapTests(unittest.TestCase):
    def test_single_file_passage_is_walkable_but_a_blind_corner_is_not(self) -> None:
        grid = np.ones((61, 61), bool)
        grid[30, 30:44] = False
        self.assertEqual(_path(grid, (), (1, 0), None)[0], (1, 0))
        grid[30, 33] = True
        self.assertEqual(_path(grid, (), (1, 0), None), (None, None))

    def test_rock_behind_pin_blocks_a_gap_in_the_upper_wall(self) -> None:
        a = beach()
        a[74:77, 1179:1192] = (13, 27, 42)
        self.assertEqual(plan_route(a, None, (0, -1), None).heading, (0, -1))
        # Connect the rock to both side walls, leaving no passage around it.
        a[48:90, 1162:1209] = (53, 54, 54)
        route = plan_route(a, None, (0, -1), None)
        self.assertEqual(route.heading, (0, 1))

    def test_rearming_prefers_the_unexplored_edge_to_a_known_corridor(self) -> None:
        a = beach()
        a[74:76, 1166:1205] = (13, 27, 42)
        a[:75, 1164:1166] = a[:75, 1205:1207] = (90, 91, 111)
        self.assertEqual(plan_route(a, None, (0, -1), None).heading, (0, -1))
        a[132:135, 1167:1204] = (27, 100, 144)
        self.assertEqual(plan_route(a, None, (0, -1), None).heading, (0, 1))
        a[54:57, 1167:1204] = (27, 100, 144)
        self.assertEqual(plan_route(a, None, (0, -1), None).heading, (0, -1))

    def test_pin_walls_and_backtracking_beat_northeast_bias(self) -> None:
        a = beach()
        m = plan_route(a, None, (0.7, -0.7), None)
        self.assertEqual(m.heading, (0, 1))
        self.assertGreater(clearance_in(m, (0, 1)), clearance_in(m, (1, -1)))
        self.assertEqual(RouteNavigator((0.7, -0.7), True).explore(MinimapAnalysis(), 0, 0, m), (0, 1))
        a[93:98, 1184:1187] = 0
        self.assertIsNone(plan_route(a, m, (0, 1), None))

    def test_no_corner_cut_or_escape_into_a_second_wall(self) -> None:
        grid = np.zeros((61, 61), bool)
        grid[29, 30] = grid[31, 30] = grid[30, 29] = grid[30, 31] = True
        self.assertEqual(_path(grid, (), (1, 1), None), (None, None))
        route = MapRoute(None, None, grid, (), None, (9, 0, 1, 0, 6, 0, 0, 0))
        self.assertEqual(open_detour(route, (1, 0), []), (-1, 0))
        self.assertIsNone(open_detour(route, (1, 0), [(-1, 0)]))

    def test_visited_frontier_is_penalized_and_translation_tracked(self) -> None:
        grid = np.zeros((61, 61), bool)
        _, goal = _path(grid, ((78, 0),), (1, 0), None)
        self.assertGreater(math.dist(goal, (26, 0)), 8)
        a = beach()
        old = plan_route(a, None, (0, 1), None)
        a[93:98, 1184:1187] = (13, 27, 42)
        a = np.roll(a, -6, axis=0)
        a[93:98, 1184:1187] = (190, 119, 30)
        new = plan_route(a, old, (0, 1), None)
        self.assertAlmostEqual(new.shift[1], 6, delta=0.6)

    def test_detour_does_not_abandon_the_original_destination(self) -> None:
        grid = np.zeros((61, 61), bool)
        heading, goal = _path(grid, (), (0, 1), (1, 0), (20, 7))
        self.assertGreater(goal[0], 10)
        self.assertNotEqual(heading, (1, 0))
        # If the forward route actually ends, still allow backing out.
        grid[:, 32] = grid[28, :] = grid[32, :] = True
        _, goal = _path(grid, (), (1, 0), None, (20, 7))
        self.assertLess(goal[0], 0)

    def test_lower_death_banner_needs_checkpoint_label_and_empty_life(self) -> None:
        frame = beach()
        for x in range(540, 740, 12):
            frame[480:497, x : x + 3] = (170, 20, 25)
        self.assertFalse(scan_poe2_safety_fast(frame)[0])
        for x in range(576, 737, 18):
            frame[529:543, x : x + 3] = (200, 178, 123)
        self.assertEqual(scan_poe2_safety_fast(frame)[:2], (True, (0.512, 0.744)))
        frame[600:690, 51:92] = (147, 5, 15)
        self.assertFalse(scan_poe2_safety_fast(frame)[0])

    def test_pause_menu_on_blue_beach(self) -> None:
        frame = beach()
        frame[140:446, 528:750] = (27, 18, 10)
        self.assertFalse(scan_poe2_safety_fast(frame)[2])
        for y in range(174, 430, 30):
            frame[y : y + 7, 532:736] = (98, 80, 34)
        self.assertTrue(scan_poe2_safety_fast(frame)[2])

    def test_dark_blue_ground_is_not_an_inventory(self) -> None:
        rng = np.random.default_rng(8)
        ground = rng.integers(4, 35, (180, 320, 1), dtype=np.uint8) + np.uint8([0, 6, 16])
        self.assertFalse(detect_menu_or_dialog(ground)[0])
        ground[:, 182:] = (26, 28, 32)
        self.assertTrue(detect_menu_or_dialog(ground)[0])


class StarterMonkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = _FakeClock()
        self.brain = CampaignMacroBrain(step_id="a1_riverbank", clock=self.clock, starter_monk=True)

    def test_launcher_build_activates_tracker_and_map_loss_releases(self) -> None:
        args = SimpleNamespace(
            campaign_step="a1_riverbank", build="ice_strike_monk", move_style="wasd", video="replay"
        )
        brain = build_macro_from_args(args, clock=self.clock)
        self.assertTrue(brain.starter_monk)
        out = brain.apply(beach(), _make_tel())
        self.assertEqual(out["macro"]["state"], "EXPLORE")
        self.assertTrue(out["control"]["buttons"]["move_s"])
        self.clock.advance(0.14)
        out = brain.apply(np.zeros_like(beach()), _make_tel())
        self.assertTrue(out["control"]["pause_inputs"])
        self.assertFalse(any(out["control"]["buttons"].values()))

    def test_proposals_need_nearby_motion_and_never_become_raw_threats(self) -> None:
        weak = {"class_id": 1, "cx": 0.56, "cy": 0.46, "score": 0.20}
        first = self.brain.prepare_scan(beach(), enemy_proposals=[weak, dict(weak, score=0.9)])
        first_out, _ = self.brain.commit_scan_and_decide(first, _make_tel())
        self.assertEqual(first_out["macro"]["state"], "EXPLORE")
        self.clock.advance(0.15)
        with mock.patch("live_poe2_encounter._motion", return_value=((0, 0), ((0.56, 0.46),))):
            second = self.brain.prepare_scan(beach(), enemy_proposals=[weak])
        out, _ = self.brain.commit_scan_and_decide(second, _make_tel())
        self.assertEqual(out["macro"]["state"], "COMBAT")
        self.assertTrue(out["control"]["buttons"]["primary_attack"])
        self.assertNotIn(weak, out["cur_boxes"])

    def test_player_motion_beside_a_faint_box_does_not_start_melee(self) -> None:
        weak = {"class_id": 1, "cx": 0.455, "cy": 0.46, "score": 0.18}
        self.brain.apply(beach(), _make_tel())
        self.clock.advance(0.15)
        with mock.patch("live_poe2_encounter._motion", return_value=((0, 0), ((0.482, 0.46),))):
            pending = self.brain.prepare_scan(beach(), enemy_proposals=[weak])
        out, _ = self.brain.commit_scan_and_decide(pending, _make_tel())
        self.assertFalse(out["control"]["buttons"]["primary_attack"])

    def test_low_life_alone_heals_once_and_does_not_claim_combat(self) -> None:
        for hp, expected in (
            (0.54, True),
            (0.54, False),
            (0.54, False),
            (0.89, False),
            (0.62, False),
            (0.62, False),
            (0.62, False),
            (0.62, True),
        ):
            out = self.brain.apply(beach(), _make_tel(hp_pct=hp))
            self.assertEqual(out["macro"]["state"], "EXPLORE")
            self.assertEqual(out["control"]["buttons"]["life_flask"], expected)
            self.assertTrue(out["control"]["buttons"]["move_s"])
            self.clock.advance(0.13)

    def test_distant_rear_box_cannot_reverse_exploration_or_hold_it_on_reacquire(self) -> None:
        route = MapRoute((1.0, 0.0), None, np.zeros((1, 1)), (), None, (9,) * 8)

        def command(x, source="FOLO", seen=1.0):
            target = Target((x, 0.46), source, 0.75)
            enc = Encounter(1.0, np.zeros((1, 1)), (), target, seen, 1.78)
            return melee_command(enc, 1.0, (0.5, 0.46), route)

        self.assertIsNone(command(0.25))
        self.assertIsNone(command(0.25, seen=0.88))
        self.assertGreater(command(0.75)[1], 0)
        self.assertLess(command(0.39)[1], 0)
        self.assertTrue(command(0.45)[3])
        for source in ("target outline", "health bar"):
            self.assertLess(command(0.25, source)[1], 0)

    def test_approach_then_attack_despite_zero_model_boxes_and_wrong_roll(self) -> None:
        tel = _make_tel(control={"buttons": {"dodge_roll": True}})
        far = self.brain.apply(with_bar(640, 436), tel)
        self.assertEqual(far["macro"]["state"], "COMBAT")
        self.assertTrue(far["control"]["buttons"]["move_s"])
        self.assertFalse(far["control"]["buttons"]["primary_attack"])
        self.clock.advance(0.14)
        near = self.brain.apply(with_bar(692, 274), tel)
        self.assertEqual(near["cur_boxes"][0]["source"], "health bar")
        self.assertAlmostEqual(near["control"]["aim_x"], 692 / 1280, delta=0.01)
        self.assertEqual(
            [k for k, pressed in near["control"]["buttons"].items() if pressed], ["primary_attack"]
        )
        self.clock.advance(0.13)
        self.assertTrue(self.brain.apply(beach(), tel)["control"]["buttons"]["primary_attack"])
        self.clock.advance(0.15)
        self.assertEqual(self.brain.apply(beach(), tel)["macro"]["state"], "EXPLORE")

    def test_top_plate_and_outline_confirm_unbarred_enemy_but_gold_does_not(self) -> None:
        a = beach()
        a[28:40, 540:739] = (125, 22, 30)
        a[281:371, 725:730] = a[281:371, 757:762] = (146, 100, 60)
        self.assertIsNone(observe(a, [], 0, None).target)
        a[281:371, 725:730] = a[281:371, 757:762] = (108, 24, 60)
        target = observe(a, [], 0, None).target
        self.assertEqual(target.source, "target outline")
        self.assertAlmostEqual(target.xy[0], 743 / 1280, delta=0.02)

    def test_wet_ground_brightening_and_dimming_do_not_validate_motion(self) -> None:
        ground = np.random.default_rng(634).integers(15, 23, (180, 320), dtype=np.int16)
        first = ground.copy()
        first[80:95, 209:216] += 64
        moved = ground.copy()
        moved[80:95, 204:211] += 64
        self.assertEqual(_motion(first, ground)[1], ())
        self.assertEqual(_motion(ground, first)[1], ())
        _, motion = _motion(moved, first)
        self.assertTrue(any(math.dist(point, (0.65, 0.48)) < 0.03 for point in motion))

    def test_an_enemy_box_on_the_glowing_monk_cannot_start_a_swing(self) -> None:
        pulse = beach()
        pulse[280:330, 621:658] = (211, 50, 108)
        false = {"cx": 0.5, "cy": 0.398, "score": 0.86, "class_id": 1}
        first = observe(pulse, [false], 0.0, None)
        self.assertIsNone(melee_command(first, 0.0, (0.50, 0.46), None))
        delayed = observe(beach(), [false], 0.14, first)
        self.assertIsNone(melee_command(delayed, 0.14, (0.50, 0.46), None))
        real = observe(with_bar(691, 272), [false], 0.20, delayed)
        self.assertEqual(real.target.source, "health bar")
        self.assertTrue(melee_command(real, 0.20, (0.50, 0.46), None)[3])
        self.assertIsNotNone(observe(beach(), [false], 0.42, real).target)

    def test_motion_and_ui_alone_never_authorize_a_swing(self) -> None:
        e = Encounter(0, np.zeros((1, 1)), (), Target((0.55, 0.48), "approaching motion", 0.56), 0, 1.78)
        self.assertIsNone(melee_command(e, 0, (0.5, 0.46), None))
        a = with_bar(640, 244)
        a[248:255, 616:664] = (24, 32, 180)
        a[90:95, 32:96] = a[650:664, 240:314] = (189, 25, 35)
        ui = [{"class_id": 1, "cx": 0.895, "cy": 0.183, "score": 0.87}]
        self.assertIsNone(observe(a, ui, 0, None).target)

    def test_real_hazard_can_preempt_melee_but_not_a_dodge_without_evidence(self) -> None:
        tel = _make_tel(risk=0.85, control={"buttons": {"dodge_roll": True}})
        self.assertFalse(urgent_evasion(tel, None))
        tel["cur_boxes"] = [{"class_id": 2, "score": 0.75, "cx": 0.51, "cy": 0.47, "w": 0.26}]
        self.assertTrue(urgent_evasion(tel, None))
        self.assertEqual(self.brain.apply(with_bar(690, 274), tel)["control"], tel["control"])

    def test_small_thunder_scorch_does_not_override_timed_boss_dodge(self) -> None:
        tel = _make_tel(risk=0.85, control={"buttons": {"dodge_roll": True}})
        b = {"class_id": 2, "score": 0.74, "cx": 0.38, "cy": 0.44, "w": 0.07, "h": 0.08}
        tel["cur_boxes"] = [b]
        boss = Encounter(0, np.zeros((1, 1)), (), None, 0, 1.78, boss_active=True, thunder_frames=2)
        self.assertFalse(urgent_evasion(tel, boss))
        self.assertTrue(urgent_evasion(tel, None))
        tel["cur_boxes"].append(dict(b, class_id=3))
        self.assertTrue(urgent_evasion(tel, boss))
        tel["cur_boxes"] = [dict(b, w=0.20)]
        self.assertTrue(urgent_evasion(tel, boss))

    def test_cached_target_expires_before_next_full_scan(self):
        self._assert_expired_target(tracked=False)

    def test_new_camera_shift_does_not_renew_target_for_escape_at_low_life(self):
        self._assert_expired_target(tracked=True)

    def _assert_expired_target(self, *, tracked):
        backend = DummyInputBackend()
        backend.cursor = (816, 381)
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=self.clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)
        box = {"class_id": 1, "cx": 0.56, "cy": 0.46, "w": 0.04, "h": 0.1, "score": 0.94}

        def decide(pending, stamp, hp=0.96):
            tel, _ = self.brain.commit_scan_and_decide(pending, dict(_make_tel(hp_pct=hp), captured_at=stamp))
            return tel

        original = self.clock() - 0.13
        first = decide(self.brain.prepare_scan(beach(), det_boxes=[box]), original)
        self.assertTrue(first["control"]["buttons"]["primary_attack"])
        controller.apply(first)
        self.assertIn("LMB", controller._held_mouse)
        fresh = self.clock.advance(0.06 if tracked else 0.03)
        pending = self.brain.prepare_scan(beach(), det_boxes=[], frame_time=fresh)
        if tracked:
            self.assertLess(pending.encounter.seen, pending.encounter.time)
            self.assertIsNotNone(pending.encounter.target)
        else:
            self.assertIsNone(pending)
        # Low but steady life must not trigger escape from the expired track.
        self.brain._survival._hp = 0.35
        out = decide(pending, fresh, hp=0.35)
        self.assertIsNone(self.brain._encounter.target)
        self.assertEqual(out["control"]["observed_at"], fresh if tracked else original)
        self.assertFalse(out["control"]["buttons"]["primary_attack"])
        self.assertFalse(out["control"]["buttons"]["dodge_roll"])
        controller.apply(out)
        self.assertNotIn("LMB", controller._held_mouse)
        self.assertEqual(backend.events.count(("mouse", ("LMB", True))), 1)
        fresh = self.clock.advance(0.12)
        seen = decide(self.brain.prepare_scan(beach(), det_boxes=[box]), fresh)
        self.assertEqual(seen["control"]["observed_at"], fresh)
        controller.apply(seen)
        self.assertIn("LMB", controller._held_mouse)

    def test_glide_reaches_target_before_mouse_down_and_releases_on_menu(self) -> None:
        backend = DummyInputBackend()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=self.clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)
        backend.cursor = (1080, 315)
        command = self.brain.apply(with_bar(578, 274), _make_tel())
        controller.apply(command)
        self.assertNotIn(("mouse", ("LMB", True)), backend.events)
        for _ in range(14):
            self.clock.advance(1 / 60)
            controller.apply(command)
        self.assertIn(("mouse", ("LMB", True)), backend.events)
        a = beach()
        a[:, 715:] = (26, 28, 32)
        controller.apply(self.brain.apply(a, _make_tel()))
        self.assertIn(("mouse", ("LMB", False)), backend.events)

    def test_lost_capture_clears_hud_and_releases_controls(self) -> None:
        published, interrupt, cleared = threading.Event(), threading.Event(), threading.Event()
        frame = Image.fromarray(beach())

        class Source:
            status_note = "live"
            count = 0

            def read_frame(self):
                self.count += 1
                if self.count == 1:
                    return frame
                if self.count == 2:
                    published.set()
                    interrupt.wait(timeout=2)
                    self.status_note = "Waiting for a fresh frame"
                else:
                    cleared.set()
                return None

            def close(self):
                pass

        class Client:
            def infer(self, frame, **kwargs):
                return _make_tel(), frame

        backend = DummyInputBackend()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend)
        controller.set_armed(True)
        loop = FastControlLoop(
            Source,
            Client(),
            controller,
            model_hz=60,
            mode="reflex",
            horizon=2,
            sample_steps=1,
            want_imagined_rgb=True,
        )
        try:
            self.assertTrue(published.wait(timeout=1))
            self.assertTrue(all(x is not None for x in loop.snapshot()[:4]))
            self.assertIn(("key", ("d", True)), backend.events)
            interrupt.set()
            self.assertTrue(cleared.wait(timeout=1))
            self.assertIn(("key", ("d", False)), backend.events)
            self.assertEqual(
                loop.snapshot(), (None, None, None, None, None, 0.0, "Waiting for a fresh frame", False)
            )
        finally:
            interrupt.set()
            loop.stop()

    def test_synchronous_inference_drops_expired_frame(self) -> None:
        self._assert_expired_before_commit(slow_scan=False)

    def test_slow_pixel_scan_does_not_consume_campaign_actions(self) -> None:
        self._assert_expired_before_commit(slow_scan=True)

    def test_scan_exception_suspends_navigation_before_next_capture(self):
        self._assert_expired_before_commit(slow_scan=False, fail_scan=True)

    def _assert_expired_before_commit(self, *, slow_scan, fail_scan=False):
        clock = _FakeClock()
        frame = Image.fromarray(beach())
        checked, finish = threading.Event(), threading.Event()

        class Source:
            status_note = "live"
            count = 0

            def read_frame(self):
                self.count += 1
                if self.count == 2:
                    checked.set()
                    finish.wait(timeout=2)
                return frame

            def close(self):
                pass

        class Client:
            def infer(self, frame, **kwargs):
                if not slow_scan and not fail_scan:
                    clock.advance(0.2)
                return _make_tel(), None

        backend = DummyInputBackend()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clock)
        controller.set_armed(True)
        brain = CampaignMacroBrain(step_id="a1_riverbank", clock=clock, enable_ocr=True)
        brain._maybe_start_async_ocr = mock.Mock()
        original = brain.prepare_scan

        def prepare(*args, **kwargs):
            if fail_scan:
                raise ValueError("invalid scan")
            result = original(*args, **kwargs)
            if slow_scan:
                clock.advance(0.2)
            return result

        brain.prepare_scan = mock.Mock(side_effect=prepare)
        brain.commit_scan_and_decide = mock.Mock(wraps=brain.commit_scan_and_decide)
        with mock.patch("live_poe2_loop.time.perf_counter", clock):
            loop = FastControlLoop(
                Source,
                Client(),
                controller,
                model_hz=0,
                mode="reflex",
                horizon=2,
                sample_steps=1,
                want_imagined_rgb=False,
                macro=brain,
            )
            try:
                self.assertTrue(checked.wait(timeout=1), loop.snapshot()[4])
                if fail_scan:
                    self.assertEqual(loop.snapshot()[4], "invalid scan")
                else:
                    self.assertIn("expired", loop.snapshot()[6])
                self.assertFalse(brain._navigation_active)
                self.assertEqual(brain.prepare_scan.call_count, int(slow_scan or fail_scan))
                brain.commit_scan_and_decide.assert_not_called()
                brain._maybe_start_async_ocr.assert_not_called()
                self.assertFalse(backend.events)
            finally:
                finish.set()
                loop.stop()

    def test_slow_inference_never_blocks_menu_release(self) -> None:
        started, finish = threading.Event(), threading.Event()
        pressed, released = threading.Event(), threading.Event()
        frame = Image.fromarray(beach())
        menu = frame.copy()
        menu.paste((26, 28, 32), (715, 0, 1280, 720))

        class Source:
            status_note = "replay"

            def read_frame(self):
                return menu if pressed.is_set() else frame

            def close(self):
                pass

        class Client:
            def infer(self, frame, **kwargs):
                started.set()
                finish.wait(timeout=2)
                return _make_tel(), None

        class Backend(DummyInputBackend):
            def key_event(self, key, down):
                if key == "s":
                    (pressed if down else released).set()
                return super().key_event(key, down)

        controller = DesktopController(ControllerConfig(enable_control=True), backend=Backend())
        controller.set_armed(True)
        loop = FastControlLoop(
            Source,
            Client(),
            controller,
            model_hz=60,
            mode="hybrid",
            horizon=2,
            sample_steps=1,
            want_imagined_rgb=False,
            macro=self.brain,
        )
        try:
            self.assertTrue(started.wait(timeout=1))
            self.assertTrue(pressed.wait(timeout=1), loop.snapshot()[4])
            self.assertTrue(released.wait(timeout=1), loop.snapshot()[4])
            self.assertEqual(loop.snapshot()[1]["macro"]["state"], "MENU")
        finally:
            finish.set()
            loop.stop()

    def test_fresh_model_uses_current_hp_and_never_replays_stale_inputs(self) -> None:
        worker = mock.Mock()
        worker.snapshot.return_value = (dict(_make_tel(), captured_at=1.0), None, None, None, 0)
        kwargs = {"hp_pct": 0.52, "mana_pct": 0.92}
        with mock.patch("live_poe2_loop.time.perf_counter", return_value=1.08):
            fresh, _ = _fresh_model(worker, Image.new("RGB", (8, 8)), kwargs, 1.07, True)
        self.assertEqual(fresh["hp_pct"], 0.52)
        self.assertAlmostEqual(fresh["model_age_ms"], 80)
        with mock.patch("live_poe2_loop.time.perf_counter", return_value=1.18):
            old, _ = _fresh_model(worker, None, kwargs, 1.17, True)
            self.assertFalse(old["recommendation_valid"])
            self.assertNotIn("control", old)
            self.assertEqual(_fresh_model(worker, None, kwargs, 1.17, False), (None, None))
