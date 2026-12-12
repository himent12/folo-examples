"""Screens and key sequences for empty-flask recovery and delayed boss attacks."""

import math
import unittest
from dataclasses import replace

import numpy as np
from live_poe2_checkpoint import CheckpointRetreat, checkpoint_foot
from live_poe2_encounter import Encounter
from live_poe2_miller import flank, locate_miller
from live_poe2_path import MapRoute
from live_poe2_survival import Survival


def open_map():
    return MapRoute(None, None, np.zeros((2, 2)), (), None, (9,) * 8)


class CheckpointTests(unittest.TestCase):
    def test_rune_and_text_must_agree(self):
        a = np.full((360, 640, 3), 55, dtype=np.uint8)
        a[120:151, 200:203] = (86, 171, 238)
        self.assertIsNone(checkpoint_foot(a))
        a[109:117, 181:222] = 4
        a[110:115, 185:219:2] = 220
        x, y = checkpoint_foot(a)
        self.assertAlmostEqual(x, 201 / 640, delta=0.01)
        self.assertAlmostEqual(y, 154 / 360, delta=0.01)
        a[120:151, 200:203] = 55
        self.assertIsNone(checkpoint_foot(a))

    def test_require_two_scans_obey_clearance_and_bound_retreat(self):
        route = open_map()
        edge = (0.3, 0.43)
        g = CheckpointRetreat()
        self.assertIsNone(g.update(0, 0, edge, route, None))
        self.assertIsNone(g.update(0.05, 0, edge, route, None))
        self.assertIsNone(g.update(0.12, 0.12, edge, route, (1, 0)))
        self.assertIsNone(g.update(0.24, 0.24, edge, replace(route, clearance=(1,) * 8), None))
        self.assertLess(g.update(0.36, 0.36, edge, route, None)[0], -0.9)
        for i in range(4, 30):
            g.update(i * 0.12, i * 0.12, edge, route, None)
        self.assertTrue(g.done)
        self.assertIsNone(g.direction)

    def test_flask_recovery_preempts_combat_once_without_clicking(self):
        s = Survival()
        route = open_map()

        def act(t, x, hp=0.28, fill=0.0):
            scene = Encounter(t, route.walls, (), None, t, 16 / 9, flask=fill, checkpoint=(x, 0.49))
            return s.update(t, hp, scene, route, (1, 0))

        self.assertIsNone(act(0, 0.28))
        self.assertTrue(act(0.15, 0.29).roll)
        self.assertFalse(act(0.25, 0.33).roll)
        self.assertIsNone(act(0.4, 0.48))
        self.assertIsNone(act(1.5, 0.49).direction)
        self.assertIsNone(act(1.6, 0.48, 0.70, 1.0))

    def test_rush_uses_capture_time_and_a_single_early_roll(self):
        route = open_map()
        s = Survival()
        scene = Encounter(0, route.walls, (), None, 0, 16 / 9, boss_active=True, boss_flash=(0.76, 0.10))
        self.assertFalse(s.update(0.12, 0.95, scene, route, (0, 1)).roll)
        for t in (0.27, 0.45, 0.56, 0.61, 0.81, 0.88, 1.16):
            observed = replace(scene, time=t, boss_flash=None)
            move = s.update(t, 0.95, observed, route, (0, 1))
            self.assertTrue(move.boss)
            self.assertEqual(move.roll, t == 0.81)
        self.assertIsNone(s.update(1.39, 0.95, replace(scene, time=1.39, boss_flash=None), route, (0, 1)))

    def test_no_late_roll_after_stall_or_disappearing_bar(self):
        route = open_map()
        for lost in (True, False):
            s = Survival()
            scene = Encounter(0, route.walls, (), None, 0, 16 / 9, boss_active=True, boss_flash=(0.58, 0.29))
            self.assertTrue(s.update(0, 0.80, scene, route, (1, 0)).boss)
            if lost:
                stop = replace(scene, time=0.7, boss_active=False, boss_flash=None)
                self.assertIsNone(s.update(0.7, 0.80, stop, route, (1, 0)))
            t = 1.06 if lost else 1.50
            after = s.update(t, 0.8, replace(scene, time=t, boss_flash=None), route, (1, 0))
            self.assertFalse(after and after.roll)

    def test_only_large_plausible_targets_inform_the_bearing(self):
        body = {"class_id": 1, "score": 0.55, "cx": 0.35, "cy": 0.40, "w": 0.12, "h": 0.23}
        noise = [dict(body, h=0.105, w=0.05, score=0.99), dict(body, cy=math.nan), dict(body, class_id=0), None]
        self.assertIsNone(locate_miller(noise, None))
        self.assertEqual(locate_miller([body, *noise], None), (0.35, 0.40))

    def test_keep_crossing_during_delayed_slam_without_repeating_roll(self):
        s = Survival()
        route = open_map()
        scene = Encounter(0, route.walls, (), None, 0, 16 / 9, boss_active=True, boss_flash=(0.50, 0.61))
        self.assertFalse(s.update(0, 0.80, scene, route, (1, 0)).roll)
        # The actual body is now directly east, and a straight reversal
        # to pursue would land in the oncoming fissure.
        for t in (0.7, 1.1, 1.23, 1.4, 1.64):
            seen = replace(scene, time=t, boss_flash=None, miller_xy=(0.78, 0.46))
            act = s.update(t, 0.8, seen, route, (1, 0))
            self.assertTrue(act.boss)
            self.assertEqual(act.roll, t == 1.23)
            self.assertAlmostEqual(act.direction[0], 0.0, places=5)
        self.assertIsNone(s.update(1.8, 0.80, seen, route, (1, 0)))
        self.assertIsNone(flank((0.70, 0.40), (0.61, 0.41), (0, 1), replace(route, clearance=(1,) * 8), (1, 0)))
