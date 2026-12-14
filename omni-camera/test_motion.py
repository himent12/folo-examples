"""Causality and integrity tests for the optional dual spotter."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from consensus import combine
from director import BallTrack
from tiles import motion_images


def log(motion):
    box = {"name": "ball", "tile": True, "score": 0.8, "x1": 0.1, "x2": 0.2, "y1": 0.4, "y2": 0.5}
    meta = {
        "sha256": "a" * 64,
        "frames": 1,
        "width": 200,
        "height": 100,
        "fps": 30,
        "stride": 5,
        "roi": [0.1, 0.25, 0.9, 0.75],
        "motion": motion,
        "spotter": "second" if motion else "first",
    }
    return {"meta": meta, "samples": [{"frame_index": 0, "detections": [box]}]}


class MotionTests(unittest.TestCase):
    def test_only_past_pixels_drive_motion(self):
        images = [np.full((4, 4, 3), v, np.uint8) for v in (0, 100, 100, 0)]
        with patch("tiles.images", return_value=enumerate(images)):
            it = motion_images("sample.mp4", 2)
            self.assertFalse(next(it)[1].any())
            i, frame = next(it)
            self.assertEqual(i, 2)
            self.assertEqual(frame[0, 0].tolist(), [245, 100, 100])

    def test_agreement_and_reacquisition(self):
        rgb, motion = log(False), log(True)
        before = deepcopy(rgb)
        fused = combine(rgb, motion)
        self.assertEqual(rgb, before)
        self.assertAlmostEqual(fused["samples"][0]["detections"][0]["score"], 0.8)
        motion["samples"][0]["detections"] = []
        single = combine(rgb, motion)["samples"][0]["detections"][0]["score"]
        tracker = BallTrack(consensus=True)
        self.assertIsNone(tracker.update([(single, 0.5, 0.5)]))
        self.assertIsNotNone(tracker.update([(0.85, 0.5, 0.5)]))
        self.assertIsNotNone(tracker.update([(single, 0.51, 0.5)]))
        for _ in range(5):
            tracker.update([])
        self.assertIsNone(tracker.update([(single, 0.51, 0.5)]))

    def test_incompatible_passes_fail(self):
        rgb, motion = log(False), log(True)
        with self.assertRaises(ValueError):
            combine(rgb, rgb)
        for field, value in [("sha256", "b" * 64), ("stride", 2), ("roi", [0, 0, 1, 1])]:
            wrong = deepcopy(motion)
            wrong["meta"][field] = value
            with self.assertRaises(ValueError):
                combine(rgb, wrong)
        motion["samples"][0]["frame_index"] = 1
        with self.assertRaisesRegex(ValueError, "order"):
            combine(rgb, motion)
