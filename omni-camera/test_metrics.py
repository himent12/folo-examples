"""Coordinate conversions, one-to-one matching and missing predictions."""

import unittest

from forecast import diagnostics, extrapolate, matches
from overview import average_precision, overview


class MetricsTests(unittest.TestCase):
    def test_one_to_one_anisotropic_gate(self):
        points = [(0.5, 0.4), (0.52, 0.42)]
        self.assertEqual(list(matches(points, [(0.52, 0.48)], 2)), [1])
        self.assertFalse(matches(points, [(0.52, 0.48)], 1))

    def test_velocity_holds_unmatched_players(self):
        future = extrapolate([(0.5, 0.4)], [(0.52, 0.41), (0.1, 0.2)], 2)
        self.assertAlmostEqual(future[0][0], 0.54)
        self.assertAlmostEqual(future[0][1], 0.42)
        self.assertEqual(future[1], (0.1, 0.2))

    def test_missing_forecast_counts_toward_recall(self):
        meta = {"width": 100, "height": 50, "stride": 2, "fps": 10}
        truth = {"2": [[51, 19, 2, 2, 0]], "4": [[53, 19, 2, 2, 0]]}
        rows = [
            {"players": [(0.5, 0.4)], "forecast": []},
            {},
            {"players": [(0.52, 0.4)], "forecast": [(0.54, 0.4)]},
            {},
            {},
        ]
        result = diagnostics(rows, meta, truth)
        self.assertEqual(result["horizon_ms"], 200)
        self.assertEqual(result["paired_players"], 1)
        self.assertEqual(result["paired_frames"], 0)
        self.assertIsNone(result["methods"]["copy"]["group_mae"])
        self.assertEqual(result["methods"]["omni"]["recall"], 0.5)
        self.assertEqual(result["methods"]["omni"]["precision"], 1)
        self.assertAlmostEqual(result["methods"]["copy"]["paired_center_error"], 0.02)
        self.assertAlmostEqual(result["methods"]["velocity"]["paired_center_error"], 0.0)

    def test_labeled_empty_frame_counts_false_positives(self):
        meta = {"width": 100, "height": 50, "stride": 1, "fps": 10}
        rows = [{"players": [(0.5, 0.4)], "forecast": [(0.5, 0.4)]}] * 4
        # Frame two is explicitly empty. Frame three is unlabeled.
        report = diagnostics(rows, meta, {"1": [[49, 19, 2, 2, 0]], "2": []})
        self.assertEqual(report["frames"], 2)
        self.assertEqual(report["methods"]["omni"]["precision"], 0.5)

    def test_ap_interpolates_and_counts_misses(self):
        self.assertAlmostEqual(average_precision([(0.9, False), (0.8, True)], 2), 0.5 * 51 / 101)
        self.assertIsNone(average_precision([], 0))
        self.assertEqual(average_precision([], 10), 0)

    def test_overview_excludes_spotter_and_counts_duplicate(self):
        box = {"x1": 0.4, "y1": 0.4, "x2": 0.6, "y2": 0.6, "score": 0.9, "class": 1}
        meta = {
            "width": 200,
            "height": 100,
            "stride": 1,
            "frames": 1,
            "roi": [0.25, 0.25, 0.75, 0.75],
            "sha256": "a" * 64,
        }
        data = {"meta": meta, "samples": [{"frame_index": 0, "detections": [box, box, dict(box, tile=True)]}]}
        truth = {"sha256": "a" * 64, "0": [[90, 45, 20, 10, 1]]}
        ball = overview(data, truth)["ball"]
        self.assertEqual(ball["ap50"], 1)
        self.assertEqual(ball["center_hits"], 1)
        self.assertEqual(ball["center_false_positives"], 1)
        data["samples"][0]["frame_index"] = 1
        with self.assertRaisesRegex(ValueError, "order"):
            overview(data, truth)
        data["samples"] = []
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            overview(data, truth)
