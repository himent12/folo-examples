"""Retrace only when the current minimap can be registered to the saved walls."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from live_poe2_path import MapRoute, plan_route
from live_poe2_trail import Fix, MapTrail
from test_live_poe2_frontier import _WALL, _scene


def coast(seed=901):
    rng = np.random.default_rng(seed)
    # A clear horizontal lane surrounded by irregular landmarks.
    world = np.zeros((183, 550), dtype=bool)
    for x in range(0, 545, 7):
        for y in (rng.integers(12, 70), rng.integers(115, 170)):
            world[y : y + 4, x : x + 3] = True
    points = np.column_stack((np.arange(0, 361, 5), np.zeros(73)))
    walls = np.stack([world[:, x : x + 183] for x in range(0, 361, 5)])
    return points, walls


class TrailTests(unittest.TestCase):
    def test_brightness_motion_rejects_a_false_wall_jump_in_compressed_video(self):
        from unittest.mock import Mock, patch

        import build_poe2_trail as builder

        rng = np.random.default_rng(273)
        rgb = rng.integers(0, 180, size=(183, 183, 3), dtype=np.uint8)
        b = np.roll(rgb, -2, axis=1)
        _, walls = coast()
        source = Mock(fps=14)
        source.read_frame.side_effect = [rgb, b, None]
        false_step = MapRoute((1, 0), None, walls[0], (), (16, 22), (9,) * 8)
        with (
            patch.object(builder, "VideoFrameSource", return_value=source),
            patch.object(builder, "plan_route", return_value=false_step),
            patch.object(builder, "_crop", side_effect=lambda x: (x, False)),
        ):
            _, recovered = builder.sample_routes(Path("clip"), 0, None)
        np.testing.assert_allclose(recovered.shift, [2, 0], atol=0.05)

    def test_trail_sampler_requires_direct_registration_after_a_blink(self):
        from unittest.mock import Mock, patch

        import build_poe2_trail as builder

        _, walls = coast()
        a, b = [MapRoute((1, 0), None, w, (), (5, 0), (9,) * 8) for w in walls[:2]]
        for frames, ok in (([a, None, b], True), ([a, None, None, b], False), ([a, None], False)):
            source = Mock(fps=14)
            source.read_frame.side_effect = [np.zeros(3)] * len(frames) + [None]
            with patch.object(builder, "VideoFrameSource", return_value=source):
                with patch.object(builder, "plan_route", side_effect=frames) as plan:
                    samples = builder.sample_routes(Path("clip"), 0, None)
                    if ok:
                        self.assertEqual(list(samples), [a, b])
                        self.assertIs(plan.call_args.args[1], a)
                    else:
                        with self.assertRaises(ValueError):
                            list(samples)
                source.close.assert_called_once()

    def test_record_only_relative_walls_and_read_both_directions(self):
        points, walls = coast()
        routes = [MapRoute((1, 0), None, w, (), (5, 0), (9,) * 8) for w in walls]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shore.npz"
            MapTrail.record(path, routes)
            with np.load(path, allow_pickle=False) as arrays:
                self.assertEqual(set(arrays.files), {"path", "masks"})
                np.testing.assert_array_equal(arrays["path"], points)
                np.testing.assert_array_equal(arrays["masks"], walls)
            forward = MapTrail.load(path)
            backward = MapTrail.load(path, reverse=True)
            for trail, sign in ((forward, 1), (backward, -1)):
                fix = trail.locate(walls[35], None, None)
                self.assertGreater(trail.aim(fix)[0] * sign, 0)
            with self.assertRaises(FileExistsError):
                MapTrail.record(path, routes)
            with self.assertRaises(ValueError):
                MapTrail.record(Path(td) / "still.npz", routes[:1])

    def test_trail_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shore.npz"
            path.write_bytes(b"junk")
            with self.assertRaises(ValueError):
                MapTrail.load(path)
            points, walls = coast()
            for bad in (points.astype(object), np.array(1), points[:-1]):
                np.savez(path, path=bad, masks=walls)
                with self.assertRaises(ValueError):
                    MapTrail.load(path)

    def test_hud_loads_only_explicit_starter_route(self):
        import live_poe2_hud as hud

        ap = hud.build_arg_parser()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "map.npz"
            points, walls = coast()
            np.savez_compressed(path, path=points, masks=walls)
            base = ["--campaign-step", "a1_riverbank", "--build", "ice_strike_monk", "--move-style", "wasd"]
            trail = ["--follow-trail", str(path)]
            for invalid in (["--reverse-trail"], trail, base + trail + ["--record", str(path)]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    hud.validate_cli_args(ap, ap.parse_args(invalid))
            args = hud.validate_cli_args(ap, ap.parse_args(base + trail + ["--reverse-trail"]))
            args.campaign_state = Path(td) / "progress.json"
            macro = hud.build_macro_from_args(args)
            np.testing.assert_array_equal(macro._guide.points[0], points[-1])

    def test_retrace_from_observed_shifts_and_reject_a_gap(self):
        points, walls = coast()
        route = [
            MapRoute((1, 0), None, wall, (), (5, 0) if i else None, (9,) * 8) for i, wall in enumerate(walls)
        ]
        trail = MapTrail.from_routes(iter(route), reverse=True)
        self.assertTrue(np.array_equal(trail.points[0], points[-1]))
        self.assertTrue(np.array_equal(trail.points[-1], points[0]))
        self.assertLess(trail.aim(trail.locate(walls[36], None, None))[0], 0)
        with self.assertRaises(ValueError):
            MapTrail.from_routes([*route, route[0]])

    def test_forward_and_reverse_retrace_the_same_landmarks(self):
        points, walls = coast()
        frame, chart = _scene()
        chart[walls[36]] = _WALL
        for reverse in (False, True):
            heading = (-1, 0) if reverse else (1, 0)
            guide = MapTrail(points, walls, reverse=reverse)
            route = plan_route(frame, None, (-heading[0], 0), None, guide=guide)
            self.assertEqual(route.heading, heading)
            self.assertAlmostEqual(route.fix.xy[0], 180, delta=0.5)
            self.assertIsNotNone(guide.footsteps(route.fix))
            self.assertFalse(guide.arrived(route.fix))
            end = 0 if reverse else -1
            finish = guide.locate(walls[end], None, None)
            self.assertTrue(guide.arrived(finish))
            self.assertIsNone(guide.footsteps(Fix(route.fix.xy, route.fix.index, 0, 1)))

    def test_inset_recording_replays_both_ways_and_rejects_a_different_coast(self):
        from live_poe2_path import _crop

        def inset(wall):
            frame, chart = _scene()
            chart[wall] = _WALL
            frame = np.roll(frame, -32, axis=1)
            self.assertTrue(_crop(frame)[1])
            return frame

        _, walls = coast()
        route = None
        recorded = []
        for w in walls[29:44]:
            route = plan_route(inset(w), route, (1, 0), None)
            recorded.append(route)
        for sign in (1, -1):
            guide = MapTrail.from_routes(recorded, reverse=sign < 0)
            replay = plan_route(inset(walls[36]), None, (-sign, 0), None, guide=guide)
            self.assertIsNotNone(replay.fix)
            self.assertEqual(replay.heading, (sign, 0))
            unrelated = plan_route(inset(coast(388)[1][0]), None, (1, 0), None, guide=guide)
            self.assertIsNone(unrelated.fix)
            self.assertIsNone(unrelated.heading)

    def test_new_map_cannot_supply_a_heading_on_an_old_trail(self):
        points, walls = coast()
        guide = MapTrail(points, walls)
        _, unrelated = coast(902)
        self.assertIsNone(guide.locate(np.zeros_like(walls[0]), None, None))
        frame, chart = _scene()
        chart[unrelated[12]] = _WALL
        route = plan_route(frame, None, (1, 0), None, guide=guide)
        self.assertIsNone(route.fix)
        self.assertIsNone(route.heading)
        fix = guide.locate(walls[10], None, None)
        # Brief loss can use dead reckoning but cannot open a remembered path.
        for i in (1, 2):
            fix = guide.locate(unrelated[12], fix, (2, 0))
            self.assertEqual(fix.missed, i)
            self.assertIsNone(guide.footsteps(fix))
        self.assertIsNone(guide.locate(unrelated[12], fix, (2, 0)))

    def test_corrupt_motion_estimate_yields_to_visible_walls(self):
        points, walls = coast()
        guide = MapTrail(points, walls)
        fix = guide.locate(walls[28], None, None)
        for i in range(29, 34):
            fix = guide.locate(walls[i], fix, (-10, 5))
            self.assertEqual(fix.missed, 0)
            self.assertAlmostEqual(fix.xy[0], 5 * i, delta=0.5)

    def test_a_thin_ridge_does_not_collapse_a_hairpin(self):
        x = np.arange(0, 120, 6)
        points = np.vstack((np.column_stack((x, x * 0)), np.column_stack((x[::-1], x * 0 + 6))))
        walls = np.zeros((len(points), 183, 183), bool)
        walls[: len(x), 94, :] = True
        guide = MapTrail(points, walls)
        self.assertGreater(guide.distance[-1], 218)

    def test_reject_discontinuous_or_non_finite_traces(self):
        points, walls = coast()
        for x in (np.nan, np.inf, -23.0):
            points[2, 0] = x
            with self.assertRaises(ValueError):
                MapTrail(points, walls)
        with self.assertRaises(ValueError):
            MapTrail(points[:2], walls[:2, :80, :80])
