"""Screen-only routing on narrow fog boundaries and previously surveyed paths."""

import unittest
from dataclasses import replace

import numpy as np
from live_poe2_navigation import RouteNavigator
from live_poe2_path import MapRoute, _corridor, _path, clearance_in, plan_route
from live_poe2_vision_ui import MinimapAnalysis

_WALL = (90, 91, 111)
_EDGE = (29, 104, 136)
_FLOOR = (13, 27, 42)


def _scene() -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((720, 1280, 3), _FLOOR, dtype=np.uint8)
    minimap = frame[4:187, 1094:1277]
    minimap[89:94, 90:93] = (190, 119, 30)
    return frame, minimap


class FrontierTests(unittest.TestCase):
    def test_narrow_opening_with_wall_colored_fringe(self):
        for rotation, target in enumerate(((1, 0), (0, -1), (-1, 0), (0, 1))):
            with self.subTest(target=target):
                frame, m = _scene()
                m[55:128, 55:128] = _WALL
                m[57:126, 57:126] = _FLOOR
                m[89:94, 90:93] = (190, 119, 30)
                m[86:96, 124:129] = (67, 73, 85)
                m[86:96, 125:128] = _EDGE
                m[:] = np.rot90(m, rotation).copy()
                route = plan_route(frame, None, (-target[0], -target[1]), None)
                self.assertEqual(route.heading, target)

    def test_checkpoint_behind_us_does_not_pull_route_away_from_the_opening(self):
        for rotation, target in enumerate(((1, 0), (0, -1), (-1, 0), (0, 1))):
            with self.subTest(target=target):
                frame, m = _scene()
                m[77:79, 18:170] = m[104:106, 18:170] = _WALL
                y, x = np.ogrid[:183, :183]
                radius = np.hypot(x - 68, y - 91)
                m[radius <= 4.5] = _EDGE
                m[radius <= 2.2] = (150, 210, 245)
                m[85:98, 157:160] = _EDGE
                m[91, 157] = (150, 210, 245)  # isolated glint on a real opening
                m[:] = np.rot90(m, rotation).copy()
                route = plan_route(frame, None, (-target[0], -target[1]), None)
                self.assertEqual(route.heading, target)
                self.assertGreater(np.dot(route.frontier, target), 60)

    def test_resume_matches_visible_walls_before_reusing_offscreen_goal(self):
        frame, m = _scene()
        m[12:175, 70:72] = _WALL
        m[9:160, 113:115] = _WALL
        m[19:21, 116:165] = _WALL
        before = plan_route(frame, None, (0, -1), None)
        old = replace(before, frontier=(0, 120), trail=((0, 15),), shift=(0, 5))
        resumed = plan_route(frame, None, (0, -1), None, remembered=old)
        self.assertAlmostEqual(resumed.frontier[1], 120, places=1)
        self.assertEqual(resumed.heading, (0, 1))
        self.assertIsNone(resumed.shift)
        self.assertEqual(resumed.trail, ())
        for stale in (
            replace(old, walls=np.roll(old.walls, 12, axis=1)),
            replace(old, frontier=(0, 36)),
            replace(old, frontier=(0, 210)),
        ):
            new = plan_route(frame, None, (0, -1), None, remembered=stale)
            self.assertIsNone(new.frontier)
            self.assertEqual(new.heading, before.heading)
        m[26:29, 84:99] = _EDGE
        visible = plan_route(frame, None, (0, 1), None, remembered=old)
        self.assertLess(visible.frontier[1], 0)

    def test_corner_past_the_inscribed_circle_requires_a_detour(self):
        frame, m = _scene()
        m[1:166, 66:68] = _WALL
        m[1:126, 103:105] = _WALL
        m[126:128, 103:171] = _WALL
        m[164:166, 66:171] = _WALL
        m[137:149, 168:171] = _EDGE
        route = plan_route(frame, None, (0.0, -1.0), None)
        self.assertGreater(route.heading[1], 0.5)
        self.assertGreater(route.goal[0], 24)

    def test_revealed_bottleneck_beats_a_wider_return_route(self):
        for rotation, target in enumerate(((1, 0), (0, -1), (-1, 0), (0, 1))):
            with self.subTest(target=target):
                frame, m = _scene()
                m[49:51, :132] = m[131:133, :132] = _WALL
                m[49:87, 131:133] = m[95:133, 131:133] = _WALL
                m[85:87, 131:] = m[95:97, 131:] = _WALL
                m[:] = np.rot90(m, rotation).copy()
                route = plan_route(frame, None, target, None)
                self.assertIsNone(route.frontier)
                self.assertEqual(route.heading, target)
                self.assertGreater(sum(x * y for x, y in zip(target, route.goal)), 25)
                # Once occluded by a real wall the crossing must be abandoned.
                np.rot90(m, -rotation)[49:133, 116:119] = _WALL
                closed = plan_route(frame, route, target, None)
                self.assertLess(sum(x * y for x, y in zip(target, closed.goal)), 12)

    def test_isolated_glints_leave_corridor_passable(self):
        frame, m = _scene()
        m[61:63, 31:151] = m[119:121, 31:151] = _WALL
        m[91, 100] = m[91, 109] = (55, 61, 73)
        route = plan_route(frame, None, (1, 0), None)
        self.assertGreaterEqual(clearance_in(route, (1, 0)), 18)

    def test_unreachable_edge_does_not_wrap_around_the_crop(self):
        walls = np.zeros((183, 183), dtype=bool)
        walls[:, 120] = True
        edge = np.zeros_like(walls)
        edge[88:95, 180:183] = True
        self.assertIsNone(_corridor(walls, edge, None))

    def test_narrow_bend_between_both_walls(self):
        walls = np.ones((183, 183), dtype=bool)
        walls[86:97, 45:102] = False
        walls[90:110, 96:102] = False
        walls[103:110, 98:137] = False
        edge = np.zeros_like(walls)
        edge[103:110, 132:135] = True
        direction, goal = _corridor(walls, edge, None)
        self.assertGreater(direction[0], 0.6)
        self.assertGreater(goal[0], 11)

    def test_pin_covering_wall_keeps_the_nearer_rocky_side_blocked(self):
        for rotation, target in enumerate(((1, 0), (0, -1), (-1, 0), (0, 1))):
            with self.subTest(target=target):
                frame, m = _scene()
                # The nearest, largest fog arc is across a thin ridge. The
                # player's icon and its shadow hide the middle of the wall.
                m[:, 89:91] = _WALL
                m[87:96, 89:91] = _FLOOR
                m[81:102, 81:89] = (56, 54, 57)
                m[89:94, 89:94] = (190, 119, 30)
                m[77:106, 67:69] = _EDGE
                m[87:96, 160:162] = _EDGE
                m[:] = np.rot90(m, rotation).copy()
                route = plan_route(frame, None, (-target[0], -target[1]), None)
                self.assertEqual(route.heading, target)
                self.assertGreater(sum(x * y for x, y in zip(target, route.frontier)), 60)
                # Registration uses raw observations, independent of the
                # inferred wall, so estimates cannot reinforce themselves.
                self.assertFalse(route.walls[89:94, 89:94].any())

    def test_untextured_throat_under_pin_is_not_sealed(self):
        frame, m = _scene()
        m[12:171, 89:91] = _WALL
        m[88:95, 89:91] = _FLOOR
        m[89:94, 90:93] = (190, 119, 30)
        m[86:97, 35:38] = _EDGE
        route = plan_route(frame, None, (-1, 0), None)
        self.assertEqual(route.heading, (-1, 0))

    def test_narrow_bridge_reflections_and_solid_crossbar(self):
        for rotation, target in enumerate(((0, -1), (-1, 0), (0, 1), (1, 0))):
            with self.subTest(target=target):
                frame, m = _scene()
                m[54:150, 86:97] = (38, 39, 43)
                m[54:150, 86:88] = m[54:150, 95:97] = _WALL
                m[89:94, 90:93] = (190, 119, 30)
                m[39:42, 78:105] = _EDGE
                m[73, 87:93] = m[74, 91:95] = (68, 74, 87)
                m[79:81, 89:93] = (60, 67, 81)
                m[:] = np.rot90(m, rotation).copy()
                route = plan_route(frame, None, target, None)
                self.assertEqual(route.heading, target)
                self.assertGreater(sum(a * b for a, b in zip(target, route.goal)), 14)
                # A solid wall across the deck must survive reflection removal.
                np.rot90(m, -rotation)[80:83, 86:97] = _WALL
                route = plan_route(frame, route, target, None)
                if route.heading:
                    self.assertLessEqual(sum(a * b for a, b in zip(target, route.heading)), 0)

    def test_trail_penalty_allows_leaving_a_dead_end(self):
        grid = np.ones((61, 61), dtype=bool)
        grid[27:34, 4:33] = False
        trail = tuple((-9 * k, 0) for k in range(1, 10))
        heading, _ = _path(grid, trail, (1, 0), None)
        self.assertLess(heading[0], -0.5)

    def test_prefers_unvisited_branch(self):
        grid = np.ones((61, 61), dtype=bool)
        grid[3:58, 28:33] = False
        trail = tuple((0, -9 * k) for k in range(1, 8))
        heading, _ = _path(grid, trail, (0, -1), None)
        self.assertGreater(heading[1], 0.5)

    def test_sharp_reversal_needs_three_scans_unless_blocked(self):
        east, west = (1, 0), (-1, 0)
        nav = RouteNavigator(east, True)

        def vote(t, target, backward=15):
            free = (15, 15, 15, 15, backward, 15, 15, 15)
            route = MapRoute(target, None, np.zeros((1, 1)), (), None, free)
            return nav.explore(MinimapAnalysis(), t, t, route)

        self.assertEqual(vote(0.00, east), east)
        self.assertEqual(vote(0.15, west), east)
        self.assertEqual(vote(0.30, west), east)
        self.assertEqual(vote(0.30, west), east)  # Cached scan.
        self.assertEqual(vote(0.45, west), west)
        self.assertEqual(vote(0.60, east, backward=2), east)


if __name__ == "__main__":
    unittest.main()
