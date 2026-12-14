"""Behavior of the BGR24 camera adapter without a device or model."""

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from live import direct, frames, write_frame


class LiveTests(unittest.TestCase):
    def test_fragmented_reads_and_writes(self):
        class Fragmented(io.BytesIO):
            def read(self, n):
                return super().read(min(2, n))

            def write(self, data):
                return super().write(data[:2])

        sink = Fragmented()
        for frame in frames(Fragmented(b"abcdef" * 2), 2, 1):
            write_frame(sink, frame)
        self.assertEqual(sink.getvalue(), b"abcdef" * 2)

    def test_short_final_frame(self):
        with self.assertRaisesRegex(ValueError, "Truncated"):
            list(frames(io.BytesIO(b"abcde"), 2, 1))

    def test_frame_cadence_color_and_output_order(self):
        events = [
            {
                "event": "frame",
                "image": [320, 96],
                "frame_index": i,
                "detections": [],
                "anticipated_detections": [],
            }
            for i in range(2)
        ]
        child = SimpleNamespace(
            stdin=io.BytesIO(), stdout=io.BytesIO("".join(json.dumps(row) + "\n" for row in events).encode())
        )
        sink = io.BytesIO()
        image = np.array([[[1, 2, 3]]], dtype=np.uint8)

        class Source(io.BytesIO):
            def read(self, n):
                # Require the previous frame to be delivered before the next read.
                assert self.tell() == sink.tell()
                return super().read(n)

        source = Source(image.tobytes() * 6)
        with patch("live.program", return_value=image):
            samples = direct(source, sink, child, 1, 1, 30, (0, 0, 1, 1))
        self.assertEqual(samples, 2)
        self.assertEqual(sink.getvalue(), image.tobytes() * 6)
        self.assertEqual(child.stdin.getvalue(), bytes([3, 2, 1]) * 320 * 96 * 2)

    def test_no_output_on_missing_detection(self):
        child = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO())
        sink = io.BytesIO()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            direct(io.BytesIO(b"abc"), sink, child, 1, 1, 30, (0, 0, 1, 1))
        self.assertFalse(sink.getvalue())
