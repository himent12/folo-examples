"""Deterministic Riverbank, obstacle and cursor regressions with no real desktop input."""

from __future__ import annotations

import math
import unittest
from itertools import pairwise
from unittest import mock

import live_poe2_capture as capture
import numpy as np
from live_poe2_campaign import CampaignMacroBrain
from live_poe2_control import ControllerConfig, DesktopController
from live_poe2_loop import FastControlLoop
from live_poe2_motion import CursorGlide
from live_poe2_navigation import PreparedScan, RouteNavigator, measure_travel
from live_poe2_quest import QuestScan
from live_poe2_vision_ui import MinimapAnalysis, UiFrameScan
from PIL import Image
from test_live_poe2_campaign import _FakeClock, _make_tel
from test_live_poe2_control_and_build import DummyInputBackend


def _map(dx: float, dy: float) -> MinimapAnalysis:
    return MinimapAnalysis(visible=True, frontier_dx=dx, frontier_dy=dy, frontier_conf=1.0)


class TestRiverbank(unittest.TestCase):
    def test_zone_votes_cannot_span_a_capture_interruption(self):
        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", enable_ocr=True, clock=clock)

        def read_zone():
            scan = PreparedScan(
                brain._scan_gen, UiFrameScan(zone_ocr="Clearfell"), clock.advance(0.2), gray=np.zeros((8, 8))
            )
            return brain.commit_scan_and_decide(scan, _make_tel())[1]

        self.assertIsNone(read_zone())
        self.assertEqual(brain._ocr_cand_hits, 1)
        brain._ocr_pending = (brain._scan_gen, "Clearfell")
        brain.set_navigation_active(False)
        self.assertIsNone(brain._ocr_pending)
        brain.set_navigation_active(True)
        self.assertIsNone(read_zone())
        self.assertEqual(brain.current_step.id, "a1_riverbank")
        self.assertIsNotNone(read_zone())
        self.assertEqual(brain.current_step.id, "a1_clearfell")

    def test_capture_interrupts_zone_confirmation_while_disarmed(self):
        clock = _FakeClock()
        brain = CampaignMacroBrain(step_id="a1_riverbank", enable_ocr=True, clock=clock)
        loop = object.__new__(FastControlLoop)
        loop._macro = brain
        loop._controller = mock.Mock()
        brain.set_navigation_active(False, disarmed=True)

        def commit(quest=None, zone=None):
            brain.set_navigation_active(False, disarmed=True)
            scan = PreparedScan(
                brain._scan_gen,
                UiFrameScan(zone_ocr=zone),
                clock.advance(0.1),
                gray=np.zeros((8, 8)) if not quest or not quest.stop_cue else None,
                quest=quest,
            )
            return brain.commit_scan_and_decide(scan, _make_tel())[1]

        self.assertIsNone(commit(zone="Clearfell"))
        generation = brain._scan_gen
        loop._suspend_input()
        self.assertGreater(brain._scan_gen, generation)
        # A late worker from the old capture cannot supply the second vote.
        brain._ocr_pending = (generation, "Clearfell")
        self.assertIsNone(commit(zone="Clearfell"))
        self.assertEqual(brain.current_step.id, "a1_riverbank")
        self.assertIsNotNone(commit(zone="Clearfell"))

        loading = QuestScan(valid=True, stop_cue="loading")
        town = QuestScan(valid=True, zone="town")
        commit(loading)
        loop._suspend_input()
        commit(loading)
        self.assertFalse(brain._quest_observer._await_area)
        commit(loading)
        self.assertTrue(brain._quest_observer._await_area)
        commit(town)
        commit(town)
        loop._suspend_input()
        commit(town)
        self.assertEqual(brain._quest.stop_cue, "confirm_area")
        commit(town)
        commit(town)
        self.assertEqual(brain._quest.stop_cue, "town")
        loop._suspend_input()
        commit(QuestScan(valid=True))
        self.assertEqual(brain._quest.stop_cue, "town")

    def test_one_scan_is_one_vote_even_at_high_fps(self) -> None:
        nav = RouteNavigator((0.0, -1.0), False)
        for i in range(60):
            self.assertEqual(nav.explore(_map(0, 1), 0.0, i / 240), (0.0, -1.0))
        self.assertEqual(nav.explore(_map(0, 1), 0.25, 0.25), (0.0, 1.0))

    def test_rotating_frontier_does_not_circle_or_ignore_confirmed_forward_turns(self) -> None:
        clock = _FakeClock()
        brain = CampaignMacroBrain(clock=clock)
        for i in range(32):
            angle = i * math.pi / 4
            scan = UiFrameScan(minimap=_map(math.cos(angle), math.sin(angle)))
            out, _ = brain.commit_scan_and_decide(
                PreparedScan(0, scan, clock(), np.zeros((1, 1))), _make_tel(), obs_flow_speed=0.2
            )
            buttons = out["control"]["buttons"]
            self.assertTrue(buttons["move_w"] and buttons["move_d"])
            self.assertFalse(buttons["move_a"] or buttons["move_s"])
            clock.advance(0.25)
        for _ in range(2):
            scan = UiFrameScan(minimap=_map(1, 0))
            out, _ = brain.commit_scan_and_decide(
                PreparedScan(0, scan, clock(), np.zeros((1, 1))), _make_tel(), obs_flow_speed=0.2
            )
            clock.advance(0.25)
        self.assertFalse(out["control"]["buttons"]["move_w"])
        self.assertTrue(out["control"]["buttons"]["move_d"])

    def test_no_motion_tries_both_sides_of_one_wall_and_latches_stop(self) -> None:
        clock = _FakeClock()
        brain = CampaignMacroBrain(clock=clock)
        attempts = []
        for i in range(140):
            out = brain.decide(_make_tel(), obs_flow_speed=0.0)
            state, ctrl = out["macro"]["state"], out["control"]
            if state == "UNSTUCK":
                direction = (ctrl["move_dx"], ctrl["move_dy"])
                if not attempts or direction != attempts[-1]:
                    attempts.append(direction)
            clock.advance(0.1)
        self.assertEqual(len(attempts), 3)
        self.assertGreater(attempts[0][0], 0.95)
        self.assertLess(attempts[1][1], -0.95)
        self.assertLess(attempts[2][0], -0.7)
        self.assertEqual(state, "BLOCKED")
        self.assertTrue(ctrl["pause_inputs"])
        self.assertFalse(any(ctrl["buttons"].values()))
        self.assertIn("Space", brain.format_objective_note())
        self.assertTrue(brain.decide(_make_tel(risk=0.9))["control"]["pause_inputs"])
        brain.set_navigation_active(False)
        brain.set_navigation_active(True)
        self.assertEqual(brain.decide(_make_tel())["macro"]["state"], "BLOCKED")
        brain.reset_runtime()
        self.assertEqual(brain.decide(_make_tel())["macro"]["state"], "EXPLORE")

    def test_moving_in_a_loop_triggers_recovery_even_with_nonzero_flow(self) -> None:
        nav = RouteNavigator((1, 0), False)
        result = None
        for i in range(12):
            t = i * 0.25
            angle = math.tau * i / 12
            delta = (3.0 * math.cos(angle), 3.0 * math.sin(angle))
            result = nav.recovery(t, 0.2, PreparedScan(0, UiFrameScan(), t, shift=delta))
            if result:
                break
        self.assertIsNotNone(result)
        self.assertEqual(result.stage, 1)

    def test_pacing_and_brief_map_blinks_do_not_reset_escape(self) -> None:
        nav = RouteNavigator((1, 0), True)
        for t in (0, 0.5, 1, 1.5):
            result = nav.recovery(t, 0, PreparedScan(0, UiFrameScan(), t, shift=(0, 0)))
        self.assertEqual(result.stage, 1)
        for i in range(16):
            t = 2.5 + i * 0.2
            shift = None if i % 5 == 4 else ((4.0 if i % 5 < 2 else -4.0), 0.0)
            result = nav.recovery(t, 0.2, PreparedScan(0, UiFrameScan(), t, shift=shift))
            if result:
                break
            self.assertEqual(nav.stage, 1)
        self.assertIsNotNone(result)
        self.assertEqual(result.stage, 2)
        for i in range(9):
            t = 7 + i * 0.2
            nav.recovery(t, 0.2, PreparedScan(0, UiFrameScan(), t, shift=(3.0, 0.0)))
        self.assertEqual(nav.stage, 0)

    def test_slow_steady_camera_can_move_less_than_a_pixel_per_frame(self) -> None:
        nav = RouteNavigator((1, 0), False)
        rng = np.random.default_rng(13)
        base = rng.integers(20, 110, size=(180, 320, 3), dtype=np.uint8)
        sample = None
        for i in range(18):
            t = i * 0.25
            gray, delta = measure_travel(np.roll(base, -2 * i, axis=1), sample, t)
            sample = PreparedScan(0, UiFrameScan(), t, gray, delta)
            if i > 0:
                self.assertIsNotNone(delta)
                self.assertGreater(delta[0], 0.8)
            for j in range(15):
                self.assertIsNone(nav.recovery(t + j / 60, 0.0, sample))

    def test_inactive_time_does_not_trigger_recovery_on_arm(self) -> None:
        clock = _FakeClock()
        brain = CampaignMacroBrain(clock=clock)
        brain.set_navigation_active(False)
        for _ in range(10):
            self.assertEqual(brain.decide(_make_tel())["macro"]["state"], "EXPLORE")
            clock.advance(1)
        brain.set_navigation_active(True)
        self.assertEqual(brain.decide(_make_tel())["macro"]["state"], "EXPLORE")

    def test_large_screen_capture_keeps_window_and_full_view(self) -> None:
        with mock.patch.object(capture, "mss", None), mock.patch.object(capture, "enable_dpi_awareness"):
            src = capture.ScreenCaptureSource(window="POE", compact=True)
        img = Image.new("RGB", (3840, 2160), (12, 20, 25))
        img.paste((255, 0, 0), (3834, 2154, 3840, 2160))
        with (
            mock.patch.object(
                capture, "find_window_client_rect_with_hwnd", return_value=(42, (0, 0, 3840, 2160))
            ),
            mock.patch.object(src, "_grab", return_value=img),
        ):
            frame = src.read_frame()
            self.assertEqual(frame.size, (1280, 720))
            self.assertEqual(frame.getpixel((1279, 719)), (255, 0, 0))
            self.assertEqual(src.target_hwnd, 42)
        src.close()


class TestCursorMovement(unittest.TestCase):
    def setUp(self) -> None:
        self._new_controller()

    def _new_controller(self) -> None:
        self.clock = _FakeClock()
        self.backend = DummyInputBackend()
        self.controller = DesktopController(
            ControllerConfig(enable_control=True), backend=self.backend, clock=self.clock
        )
        self.addCleanup(self.controller.close)
        self.controller.set_armed(True)
        self.tel = CampaignMacroBrain(clock=self.clock).decide(_make_tel())

    def test_screen_only_pauses_do_not_reset_the_model_during_town_confirmation(self):
        brain = CampaignMacroBrain(
            step_id="a1_riverbank",
            enable_ocr=True,
            starter_monk=True,
            clock=self.clock,
        )
        loading = QuestScan(valid=True, stop_cue="loading")
        town = QuestScan(valid=True, zone="town")
        for i, cue in enumerate([loading, loading, town, town, town, town, town]):
            with self.subTest(tick=i):
                brain.set_navigation_active(self.controller.navigation_active)
                stamp = self.clock.advance(0.1)
                pending = PreparedScan(
                    brain._scan_gen,
                    UiFrameScan(zone_ocr="Clearfell Encampment" if cue is town else None),
                    stamp,
                    gray=np.zeros((8, 8)) if cue is town else None,
                    quest=cue,
                )
                tel = dict(
                    _make_tel(), captured_at=stamp, screen_only=i % 2 == 0, recommendation_valid=i % 2 == 1
                )
                out, _ = brain.commit_scan_and_decide(pending, tel)
                self.assertEqual(self.controller.apply(out), "MACRO PAUSED")
                self.assertTrue(self.controller.navigation_active)
                self.assertFalse(any(out["control"]["buttons"].values()))
        self.assertEqual(brain.current_step.id, "a1_town")
        self.assertEqual(brain.macro_state, "TOWN")
        self.assertFalse(self.backend.events)

    def test_wait_for_async_inference_releases_keys_without_resetting_session(self):
        self.controller.apply(_make_tel())
        self.assertTrue(self.controller.inference_active)
        for _ in range(3):
            self.assertEqual(self.controller.apply(None), "ARMED · WAIT")
            self.assertFalse(self.controller.navigation_active)
            self.assertTrue(self.controller.inference_active)
            self.assertFalse(self.controller._held_keys)
            self.assertEqual(self.controller.apply(_make_tel()), "ARMED [F8]")
            self.assertTrue(self.controller.inference_active)
        self.controller.set_armed(False)
        self.assertFalse(self.controller.inference_active)

    def test_slow_model_cannot_erase_fresh_area_pixels_or_restamp_old_boxes(self):
        loop = object.__new__(FastControlLoop)
        loop._async = object()
        loop._controller = self.controller
        loop._reset_gen = 0
        loop._reset_req = loop._stop = loop._paused = False
        loop._lock = mock.MagicMock()

        # Simulate expiry in the scan or behind each lock, without sleeping.
        def wait_at(stage):
            if delay == stage:
                self.clock.advance(0.010)

        loop._lock.__enter__.side_effect = lambda: wait_at("loop")
        decision = mock.MagicMock()
        decision.__enter__.side_effect = lambda: wait_at("campaign")
        tap = mock.PropertyMock(side_effect=lambda: wait_at("taps"))
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=self.clock)
        loop._macro = brain
        assisted = []

        def prepare(frame, det_boxes=None, **kwargs):
            assisted.append((det_boxes, kwargs.get("enemy_proposals")))
            wait_at("scan")
            return PreparedScan(
                brain._scan_gen,
                UiFrameScan(menu_open=True),
                self.clock(),
                quest=QuestScan(valid=True, stop_cue="loading"),
            )

        brain.prepare_scan = prepare
        with (
            mock.patch("live_poe2_loop.time.perf_counter", self.clock),
            mock.patch.object(brain, "decision_guard", return_value=decision),
            mock.patch.object(DesktopController, "tap_status", tap),
        ):
            for delay in ("scan", "loop", "campaign", "taps"):
                captured = self.clock.advance(0.2)
                boxes = [{"class_id": 1}]
                tel = dict(
                    _make_tel(),
                    captured_at=captured - 0.145,
                    cur_boxes=boxes,
                    enemy_proposals=boxes,
                    model_hz=19.0,
                    hp_pct=0.7,
                    mana_pct=0.8,
                )
                with loop._observation(np.zeros((8, 8)), tel, captured, True, 0) as result:
                    pixels, pending, oldest, taps = result
                    self.assertEqual(oldest, captured)
                    self.assertTrue(pixels["screen_only"])
                    self.assertFalse(pixels["cur_boxes"])
                    self.assertNotIn("enemy_proposals", pixels)
                    self.assertNotIn("control", pixels)
                    out, _ = brain.commit_scan_and_decide(pending, pixels, tap_status=taps)
                    self.assertEqual(self.controller.apply(out), "MACRO PAUSED")
            self.assertEqual(assisted, [(boxes, boxes), ([], None)] * 4)
            self.assertTrue(brain._quest_observer._await_area)
            # A fresh inference remains tied to its original frame.
            captured = self.clock.advance(0.2)
            tel["captured_at"] = captured - 0.05
            with loop._observation(np.zeros((8, 8)), tel, captured, True, 0) as result:
                fresh, _, oldest, _ = result
                self.assertEqual(oldest, captured - 0.05)
                self.assertEqual(fresh["cur_boxes"], boxes)
                self.assertEqual(fresh["captured_at"], oldest)

    def test_dodge_uses_updated_direction_after_releasing_attack(self) -> None:
        self.controller.apply(_make_tel())
        self.clock.advance(0.04)
        self.backend.events.clear()
        self.controller.apply(_make_tel(control={"buttons": {"move_a": True, "dodge_roll": True}}))
        events = self.backend.events
        roll = events.index(("key", ("space", True)))
        for prior in (("key", ("d", False)), ("key", ("a", True)), ("mouse", ("LMB", False))):
            self.assertLess(events.index(prior), roll)

    def test_click_to_move_waits_for_lmb_before_spending_a_roll(self):
        config = ControllerConfig(enable_control=True, move_style="click")
        controller = DesktopController(config, backend=self.backend, clock=self.clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)
        dodge = _make_tel(control={"buttons": {"move_a": True, "dodge_roll": True}})
        with mock.patch.object(self.backend, "mouse_button", return_value=False):
            controller.apply(dodge)
        self.assertNotIn(("key", ("space", True)), self.backend.events)
        self.clock.advance(0.04)
        controller.apply(dodge)
        events = self.backend.events
        self.assertLess(events.index(("mouse", ("LMB", True))), events.index(("key", ("space", True))))

    def test_failed_release_does_not_commit_an_uncertain_roll(self) -> None:
        self.controller.apply(_make_tel())
        self.clock.advance(0.04)
        self.backend.fail_release_once = True
        self.backend.events.clear()
        dodge = _make_tel(control={"buttons": {"move_a": True, "dodge_roll": True}})
        self.assertEqual(self.controller.apply(dodge), "RELEASE RETRY")
        self.assertNotIn(("key", ("space", True)), self.backend.events)
        self.clock.advance(0.04)
        self.controller.apply(dodge)
        self.assertIn(("key", ("space", True)), self.backend.events)

    def test_time_based_ease_accelerates_settles_and_rejects_jitter(self) -> None:
        for hz in (30, 60, 120, 240):
            glide = CursorGlide((640, 360), (0, 0, 1280, 720), 0)
            points = [(640, 360)]
            for i in range(hz + 1):
                t = i / hz
                glide.aim((940 if i % 2 == 0 else 943, 360), "travel", t)
                points.append(glide.step(t))
            steps = [b[0] - a[0] for a, b in pairwise(points)]
            self.assertGreater(max(steps), steps[0])
            self.assertLessEqual(max(steps), math.ceil(1.35 * 1280 / hz) + 1 if hz <= 120 else 8)
            self.assertGreaterEqual(min(steps), 0)
            self.assertEqual(points[-1], (940, 360))
            self.assertEqual(sum(steps[-hz // 4 :]), 0)

    def test_plate_press_finishes_even_inside_the_cursor_deadzone(self) -> None:
        for width, height in ((1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(height=height):
                self.controller.close()
                self._new_controller()
                self.backend.focused_rect = 0, 0, width, height
                cx, cy = width // 2, height // 2
                self.backend.cursor = cx, cy
                # 3.606 px exceeds the 720p interaction tolerance but fits within the 4px deadzone.
                aim = {
                    "aim_x": (cx + 3) / (width - 1),
                    "aim_y": (cy + 2) / (height - 1),
                    "cursor_mode": "nav_plate",
                }
                self.controller.apply(_make_tel(control=dict(aim, buttons={})))
                self.assertIsNotNone(self.controller._glide)
                self.clock.advance(0.02)
                self.controller.apply(_make_tel(control=dict(aim, buttons={"primary_attack": True})))
                self.assertEqual(self.backend.cursor, (cx + 3, cy + 2))
                self.assertIn(("mouse", ("LMB", True)), self.backend.events)
                self.assertIsNone(self.controller._glide)

    def test_glide_matches_hud_and_cancels_on_precision_click(self) -> None:
        self.controller.apply(self.tel)
        start = self.backend.cursor
        self.clock.advance(1 / 120)
        self.controller._step_glide()
        self.assertGreater(self.backend.cursor[0], start[0])
        self.assertLess(self.backend.cursor[0], start[0] + 20)
        view = self.controller.display_telemetry(self.tel)
        self.assertAlmostEqual(view["control"]["aim_x"], (self.backend.cursor[0] - 100) / 1279)
        self.assertNotEqual(view["control"]["aim_x"], self.tel["control"]["aim_x"])
        self.controller.apply(
            _make_tel(
                control={
                    "cursor_mode": "nav_exit",
                    "interact": True,
                    "aim_x": 0.25,
                    "aim_y": 0.75,
                    "buttons": {"primary_attack": True},
                }
            )
        )
        self.assertEqual(self.backend.cursor, (420, 589))
        self.assertIn(("mouse", ("LMB", True)), self.backend.events)
        self.backend.events.clear()
        self.clock.advance(0.01)
        self.controller._step_glide()
        self.assertEqual(self.backend.events, [])

    def test_every_intermediate_event_checks_focus_override_time_and_kill(self) -> None:
        for reason in ("focus", "kill", "override", "stale", "resize", "pause", "invalid", "disarm"):
            with self.subTest(reason=reason):
                self.controller.close()
                self._new_controller()
                self.controller.apply(self.tel)
                self.clock.advance(0.01)
                self.backend.events.clear()
                if reason == "focus":
                    self.backend.focused_rect = None
                elif reason == "kill":
                    self.backend.next_hotkeys = True, True
                elif reason == "override":
                    self.backend.cursor = (940, 360)
                elif reason == "stale":
                    self.clock.advance(0.2)
                elif reason == "resize":
                    self.backend.focused_rect = (100, 50, 1000, 600)
                elif reason == "pause":
                    self.controller.apply(_make_tel(control={"pause_inputs": True}))
                elif reason == "invalid":
                    self.controller.apply(None)
                else:
                    self.controller.set_armed(False)
                self.controller._step_glide()
                self.assertFalse(self.controller._held_keys)
                self.assertFalse(self.controller._held_mouse)
                self.assertFalse(any(kind == "move" for kind, _ in self.backend.events))
                self.assertIsNone(self.controller._glide)

    def test_watchdog_uses_capture_time_for_glides_clicks_and_stationary_holds(self) -> None:
        for mode in ("glide", "click", "direct"):
            with self.subTest(mode=mode):
                self.controller.close()
                self._new_controller()
                self.controller.cfg.move_style = "click" if mode == "click" else "wasd"
                tel = self.tel if mode == "glide" else _make_tel()
                stamp = self.clock()
                self.clock.advance(0.149)
                self.controller.apply(dict(tel, captured_at=stamp))
                self.assertTrue(self.controller._held_mouse or self.controller._held_keys)
                self.assertEqual(self.controller._glide is not None, mode == "glide")
                self.backend.events.clear()
                self.clock.advance(0.002)
                self.controller._step_glide()
                self.assertFalse(self.controller._held_mouse or self.controller._held_keys)
                self.assertIsNone(self.controller._glide)
                self.assertFalse(any(evt == "move" for evt, _ in self.backend.events))
                # Reusing that same model result may never renew its deadline.
                self.backend.events.clear()
                self.assertEqual(self.controller.apply(dict(tel, captured_at=stamp)), "ARMED · WAIT")
                self.assertFalse(self.backend.events)

    def test_expiry_during_dispatch_never_starts_a_late_click(self) -> None:
        with mock.patch.object(self.backend, "move_mouse_abs", side_effect=lambda *_: self.clock.advance(0.01)):
            self.controller.apply(dict(_make_tel(), captured_at=self.clock() - 0.145))
        self.assertFalse(self.backend.events)
        self.assertIsNone(self.controller._input_until)

    def test_failed_cursor_move_does_not_click_at_previous_location(self) -> None:
        with mock.patch.object(self.backend, "move_mouse_abs", return_value=False):
            self.assertEqual(self.controller.apply(_make_tel()), "MOUSE WAIT")
            self.assertEqual(self.backend.events, [])
