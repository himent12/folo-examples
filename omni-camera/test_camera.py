"""Fast checks for camera behavior and evaluation separation."""

import itertools
import unittest
from copy import deepcopy

import numpy as np
from detect import normalize
from director import BallTrack, Director, group, points
from render import monitor, program
from replay import evaluate, plan
from tiles import grid


def sample(x, index=0):
    boxes = [
        {"name": "player", "x1": x + dx, "x2": x + dx + 0.02, "y1": 0.45, "y2": 0.55, "score": 0.9}
        for dx in (-0.04, 0.0, 0.04)
    ]
    return {"frame_index": index, "detections": boxes, "anticipated_detections": boxes}


def sequence():
    return {
        "meta": {
            "sha256": "a" * 64,
            "width": 1920,
            "height": 1080,
            "stride": 5,
            "fps": 30,
            "frames": 60,
            "roi": [0, 0, 1, 1],
        },
        "samples": [sample(0.2 if i < 6 else 0.8, i) for i in range(12)],
    }


class CameraTests(unittest.TestCase):
    def test_roi_and_ball(self):
        boxes = normalize(
            [{"name": "sports ball", "score": 0.85, "x1": 40, "x2": 120, "y1": 12, "y2": 36}], [320, 96]
        )
        people, ball = points(boxes, (0.1, 0.2, 0.9, 0.8), 0.5)
        self.assertEqual(people, [])
        self.assertAlmostEqual(ball[0], 0.3)
        self.assertAlmostEqual(ball[1], 0.35)
        self.assertIsNone(points(boxes, (0.1, 0.2, 0.9, 0.8), 0.9)[1])

    def test_stationary_decoy_and_reacquisition(self):
        tracker = BallTrack()
        for _ in range(15):
            tracker.update([(0.82, 0.2, 0.5)])
        self.assertIsNone(tracker.update([(0.82, 0.2, 0.5)]))
        self.assertEqual(tracker.update([(0.82, 0.2, 0.5), (0.79, 0.8, 0.5)]), (0.8, 0.5))

    def test_same_player_does_not_count_twice(self):
        b = sample(0.3)["detections"]
        players, _ = points(b + b, (0, 0, 1, 1), 0.5)
        self.assertEqual(len(players), 3)

    def test_spotter_covers_edges_with_overlap(self):
        size, coords = grid(3840, 2160, (0.1, 0.3, 0.9, 0.633))
        self.assertEqual(size, 480)
        self.assertEqual(len(coords), 27)
        xs = sorted({x for x, _ in coords})
        self.assertEqual(xs[0], 0)
        self.assertEqual(xs[-1] + size, 3840)
        self.assertTrue(all(b - a <= 0.9 * size for a, b in itertools.pairwise(xs)))

    def test_ball_in_frame_is_distinct_from_localization(self):
        data = sequence()
        rows = plan(data)
        truth = {"sha256": "a" * 64, "0": [[382, 539, 4, 2, 0], [382, 539, 4, 2, 1]]}
        result = evaluate(data, rows, 0.5, truth)
        self.assertEqual(result["directed"]["ball_coverage"], 1.0)
        self.assertEqual(result["ball_localization"]["hits"], 0)
        self.assertEqual(result["ball_localization"]["labeled_samples"], 1)

    def test_delayed_acquisition_eases_in(self):
        d = Director()
        d.observe([], None, [], 1 / 6)
        d.tick(1 / 30)
        d.observe([], (0.1, 0.5), [], 1 / 6)
        left, _, right, _ = d.tick(1 / 30)
        self.assertGreater(right - left, 0.98)

    def test_reject_mismatched_annotations(self):
        data = sequence()
        del data["meta"]["sha256"]
        with self.assertRaisesRegex(ValueError, "Truth labels"):
            evaluate(data, plan(data), 0.4, {})
        data["meta"]["sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Truth labels"):
            evaluate(data, plan(data), 0.4, {"sha256": "b" * 64})

    def test_no_future_frame_leakage(self):
        data = sequence()
        changed = deepcopy(data)
        changed["samples"][6:] = [sample(0.1, i) for i in range(6, 12)]
        before = plan(data)
        self.assertEqual(before[:30], plan(changed)[:30])
        self.assertGreater(before[-1]["crop"][0], before[29]["crop"][0])

    def test_source_edges_and_speed(self):
        for aspect in (1.0, 16 / 9, 2.3):
            d = Director(aspect)
            prev = None
            for i in range(210):
                if i % 5 == 0:
                    d.observe([], (0.0, 0.0) if i < 60 else (1.0, 1.0), [], 1 / 6)
                left, t, r, b = d.tick(1 / 30)
                self.assertTrue(0 <= left < r <= 1 and 0 <= t < b <= 1)
                self.assertAlmostEqual(aspect * (r - left) / (b - t), 16 / 9)
                if prev is not None:
                    self.assertLessEqual(abs((left + r) / 2 - prev), 0.32 / 30 + 1e-6)
                prev = (left + r) / 2

    def test_edge_reversal_has_no_dead_zone(self):
        d = Director()
        for _ in range(60):
            d.observe([], (0.0, 0.5), [], 1 / 6)
            d.tick(1 / 30)
        d.observe([], (1.0, 0.5), [], 1 / 6)
        self.assertGreater(d.tick(1 / 30)[0], 0.0)

    def test_tiled_ball_has_independent_floor(self):
        data = sequence()
        data["meta"]["spotter"] = "ball"
        data["meta"]["roi"] = [0.1, 0.3, 0.9, 0.7]
        ball = {"name": "ball", "score": 0.77, "x1": 1.04, "x2": 1.06, "y1": 0.4, "y2": 0.6, "tile": True}
        noise = dict(ball, tile=False, x1=0.5, x2=0.6, score=0.99)
        data["samples"][0]["detections"].extend([ball, noise])
        p = plan(data, 0.8)[0]["ball"]
        self.assertAlmostEqual(p[0], 0.94)
        self.assertAlmostEqual(p[1], 0.5)

    def test_forecast_score_uses_next_sample(self):
        data = sequence()
        data["samples"][5] = sample(0.2, 5)
        data["samples"][5]["anticipated_detections"] = sample(0.8)["detections"]
        rows = plan(data)
        self.assertNotEqual(rows[25]["crop"], plan(data, forecast=False)[25]["crop"])
        score = evaluate(data, rows, 0.4, {"sha256": "a" * 64, "30": [[1554, 539, 2, 2, 0]]})["next_sample"]
        self.assertEqual(score["pairs"], 1)
        self.assertLess(score["predicted_mae"], score["copy_mae"])

    def test_monitor_does_not_draw_over_program(self):
        frame = np.full((180, 320, 3), 114, dtype=np.uint8)
        row = plan(sequence())[0]
        output = program(frame, row["crop"])
        screen = monitor(frame, output, row, 30)
        self.assertEqual(screen.shape, (900, 1600, 3))
        self.assertEqual(output.shape, (720, 1280, 3))
        self.assertTrue(np.all(output == 114))

    def test_dropout_and_recovery(self):
        d = Director()
        d.observe([], (0.2, 0.4), [], 1 / 6)
        original = d.goal
        d.observe([], None, [], 1 / 6)
        self.assertEqual(original, d.goal)
        self.assertEqual(d.state, "HOLD")
        for _ in range(4):
            d.observe([], None, [], 1 / 6)
        self.assertEqual(d.state, "WIDE")
        d.observe([(0.5, 0.5)] * 4, None, [], 1 / 6)
        self.assertEqual(d.state, "PLAY")

    def test_trailing_player_does_not_dominate(self):
        self.assertEqual(group([(0.3, 0.4)] * 6 + [(0.99, 0.5)])[2], 0.0)

    def test_truth_only_used_for_scoring(self):
        data = sequence()
        rows = plan(data)
        truth = {"sha256": "a" * 64, "0": [[382, 539, 4, 2, 0], [1910, 500, 8, 8, 1]]}
        result = evaluate(data, rows, 0.25, truth)
        self.assertEqual(result["directed"]["missed_ball_frames"], [0])
        self.assertEqual(result["directed"]["player_coverage"], 1.0)
        self.assertAlmostEqual(result["fixed"]["mean_width"], result["directed"]["mean_width"])
        self.assertEqual(rows, plan(data))


if __name__ == "__main__":
    unittest.main()
