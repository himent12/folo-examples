"""Input-free interaction regressions. Hand-drawn strokes keep the fixtures asset-free."""

from __future__ import annotations

import unittest

import numpy as np
from live_poe2_campaign import CampaignMacroBrain
from live_poe2_control import ControllerConfig, DesktopController
from live_poe2_labels import PlateApproach, WorldPlate, find_plate
from live_poe2_path import MapRoute
from live_poe2_quest import QuestObserver, QuestScan, scan_quest_frame
from test_live_poe2_campaign import _FakeClock, _make_tel, _RecordingBackend
from test_live_poe2_riverbank import beach


def chest(x: int = 670, y: int = 363) -> np.ndarray:
    a = beach()
    a[600:685, 36:118] = (180, 36, 21)
    a[y - 72 : y - 19, x - 22 : x + 21] = (131, 102, 57)
    a[y - 7 : y + 8, x - 42 : x + 42] = 6
    # Two groups of neutral strokes. Only the initial capitals rise above the body.
    ink = a[y - 3 : y + 4, x - 34 : x + 34]
    for start in (0, 6, 12, 18, 24, 27, 36, 42, 48, 54, 60, 66):
        ink[:, start : start + 3] = 190
    for start in (0, 36):
        a[y - 5 : y - 3, x - 34 + start : x - 32 + start] = 184
    ink[-1, 0:6] = 192
    ink[0, -5:] = 191
    return a


class LabelTests(unittest.TestCase):
    def test_chest_requires_ink_word_gap_and_warm_plume(self):
        for x, y in ((670, 363), (752, 457), (478, 293)):
            a = chest(x, y)
            plate = scan_quest_frame(a).plate
            self.assertIsNotNone(plate)
            self.assertEqual(plate.kind, "chest")
            np.testing.assert_allclose(plate.xy, (x / 1280, y / 720), atol=0.002)
            a[y - 76 : y - 12] = 16
            self.assertIsNone(find_plate(a))
            a = chest(x, y)
            a[y - 3 : y + 4, x - 5 : x + 4] = 186
            self.assertIsNone(find_plate(a))
        self.assertIsNone(find_plate(chest(1060, 600)))
        a = chest()
        a[355:369, 622:710] = (20, 238, 215)
        self.assertIsNone(find_plate(a))

    def test_gem_requires_teal_glyphs_socket_marks_and_a_beam(self):
        frame = beach()
        frame[255:303, 474:501] = (184, 140, 76)
        frame[310:332, 429:550] = 10
        for start in range(441, 540, 6):
            frame[317:324, start : start + 3] = (20, 150, 142)
        frame[316:319, 543:546] = 202
        frame[321:324, 543:546] = 202
        plate = find_plate(frame)
        self.assertIsNotNone(plate)
        self.assertEqual(plate.kind, "skill_gem")
        hovered = frame.copy()
        hovered[311:312, 432:548] = hovered[330:331, 432:548] = (12, 134, 130)
        self.assertEqual(find_plate(hovered).kind, "skill_gem")
        hovered[250:310, 440:530] = 10
        self.assertIsNone(find_plate(hovered))
        frame[316:325, 543:546] = 10
        self.assertIsNone(find_plate(frame))

    def test_dim_pin_requires_centered_cross_and_dark_backed_label(self):
        from live_poe2_path import _crop

        a = beach()
        a[93:98, 1184:1187] = (13, 27, 42)
        a[93:98, 1185] = a[95, 1183:1188] = (67, 22, 3)
        self.assertIsNone(_crop(a))
        a[99:104, 1158:1211:4] = 167
        self.assertIsNotNone(_crop(a))
        a[93:98, 1183:1188] = (13, 27, 42)
        a[90:95, 1180] = a[91, 1180:1185] = (67, 22, 3)
        self.assertIsNone(_crop(a))

    def test_checkpoint_overlay_is_neither_a_town_nor_an_enemy(self):
        from live_poe2_encounter import observe

        a = beach()
        a[153:166, 1145:1217] = 6
        a[155:164:2, 1148:1214:4] = 196
        for x in (580, 610, 630, 677, 700):
            a[0:360, x : x + 6] = (56, 18, 39)
        self.assertIsNone(scan_quest_frame(a).entrance_dir)
        self.assertIsNone(observe(a, [], 1.0, None).target)

    def test_debounce_motion_reset_menu_and_staleness(self):
        q = QuestObserver()

        def plate(x, kind="chest"):
            return QuestScan(valid=True, plate=WorldPlate(kind, (x, 0.48)))

        self.assertIsNone(q.update(plate(0.72), timestamp_s=1.0).plate)
        self.assertIsNone(q.update(plate(0.4), timestamp_s=1.1).plate)
        self.assertEqual(q.update(plate(0.45), timestamp_s=1.2).plate.kind, "chest")
        self.assertIsNone(q.update(plate(0.45), timestamp_s=1.2).plate)
        self.assertIsNone(q.update(plate(0.45), timestamp_s=1.7).plate)
        q.update(QuestScan(True, "side_panel"))
        self.assertIsNone(q.update(plate(0.4)).plate)
        self.assertIsNone(q.update(plate(0.4, "encampment")).plate)
        self.assertEqual(q.update(plate(0.42, "encampment")).plate.kind, "encampment")
        self.assertIsNone(q.update(QuestScan(True)).plate)

    def test_new_scan_needed_for_click_and_wall_timeout_cancel(self):
        approach = PlateApproach()

        def update(x, t, ts=None, d=8):
            route = MapRoute((1.0, 0.0), None, np.zeros((3, 3)), (), None, (d,) * 8)
            p = WorldPlate("chest", (x, 0.48)) if x else None
            return approach.step(p, t, t if ts is None else ts, (0.5, 0.46), route, 16 / 9)

        self.assertIsNone(update(0.76, 0, d=1))
        self.assertGreater(update(0.76, 0.05).direction[0], 0)
        self.assertFalse(update(0.59, 0.18).click)
        self.assertFalse(update(0.59, 0.31, ts=0.18).click)
        self.assertFalse(update(0.56, 0.32).click)
        self.assertTrue(update(0.56, 0.44).click)
        self.assertFalse(update(None, 0.50).click)
        self.assertIsNone(update(0.56, 0.85, ts=0.60))
        self.assertFalse(update(0.56, 0.96).click)
        self.assertIsNone(update(0.56, 4.3))
        self.assertIsNone(update(0.56, 4.5))

    def test_macro_glides_then_releases_before_combat_or_menu(self):
        clock = _FakeClock()
        backend = _RecordingBackend()
        controller = DesktopController(ControllerConfig(enable_control=True), backend=backend, clock=clock)
        self.addCleanup(controller.close)
        controller.set_armed(True)
        brain = CampaignMacroBrain(step_id="a1_riverbank", starter_monk=True, clock=clock)
        a = chest()
        for i in range(22):
            out = brain.apply(a, _make_tel(), obs_flow_speed=0.2)
            controller.apply(out)
            if i < 6:
                self.assertFalse(out["control"]["buttons"]["primary_attack"])
            clock.advance(0.02)
        self.assertEqual(out["macro"]["state"], "INTERACT")
        self.assertEqual([z for z in backend.mouse if z[1]], [("LMB", True)])
        self.assertFalse(backend.mouse[-1][1])
        brain.set_navigation_active(False, disarmed=True)
        self.assertFalse(brain.decide(_make_tel())["control"]["buttons"]["primary_attack"])
