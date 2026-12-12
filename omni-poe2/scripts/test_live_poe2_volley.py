"""The orange tips of a charging crab must move with the world and brighten."""

import unittest
from dataclasses import replace

import numpy as np
from live_poe2_encounter import Encounter
from live_poe2_path import MapRoute
from live_poe2_survival import Survival
from live_poe2_volley import scan_windup, sidestep


def tips(n, x=200, y=185):
    frame = np.zeros((360, 640, 3), np.uint8)
    for i in range(n):
        frame[y + (i % 4) * 3, x + (i // 4) * 4] = (180, 91, 25)
    return frame


class VolleyTests(unittest.TestCase):
    def test_requires_identifiable_world_motion_and_brightening(self):
        first = scan_windup(tips(12), 0, None, (0, 0))
        self.assertFalse(first.ready(0.14))
        static = scan_windup(tips(12), 0.14, first, (0, 0))
        self.assertFalse(static.ready(0.14))
        shifted = scan_windup(tips(20, 230), 0.14, first, (0, 0))
        self.assertFalse(shifted.ready(0.14))
        shifted = scan_windup(tips(20, 230), 0.14, first, (30 / 640, 0))
        self.assertTrue(shifted.ready(0.14))
        self.assertFalse(shifted.ready(0.66))
        self.assertIsNone(scan_windup(tips(0), 0.20, shifted, (0, 0)))

    def test_exclude_ignite_dense_fire_hud_and_glints(self):
        fire = tips(0)
        fire[160:191, 190:226] = (175, 85, 11)
        for a in [fire, tips(20, 317, 164), tips(16, 120, 238), tips(7), tips(20, 500, 59)]:
            self.assertIsNone(scan_windup(a, 0, None, (0, 0)))

    def test_avoids_blocked_directions_and_holds_one_roll(self):
        first = scan_windup(tips(12), 0, None, (0, 0))
        charge = scan_windup(tips(20), 0.14, first, (0, 0))
        route = MapRoute((1, 0), None, np.zeros((1, 1)), (), None, (1, 1, 1, 9, 1, 1, 1, 1))
        self.assertIsNone(sidestep(charge.xy, (1,) * 8, (1, 0)))
        self.assertIsNone(sidestep((0.50, 0.51), route.clearance, (1, 0)))
        scene = Encounter(0.14, route.walls, (), None, 0.14, 1.78, windup=charge)
        guard = Survival()
        move = guard.update(0.15, 1, scene, route, (1, 0))
        self.assertTrue(move.roll and move.volley)
        self.assertGreater(move.direction[1], 0.7)
        self.assertFalse(guard.update(0.22, 1, scene, route, (1, 0)).roll)
        self.assertIsNone(guard.update(0.26, 1, scene, replace(route, clearance=(1,) * 8), (1, 0)))
        self.assertIsNone(guard.update(0.65, 1, scene, route, (1, 0)))
        self.assertIsNone(Survival().update(0.47, 1, scene, route, (1, 0)))
