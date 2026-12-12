"""Regression tests for the two-word area label, including false positives and click gating."""

import unittest

import numpy as np
from live_poe2_gate import _TEMPLATE
from live_poe2_labels import find_plate
from PIL import Image


def world(text: np.ndarray = _TEMPLATE, color=(222, 220, 218)) -> np.ndarray:
    """Place neutral, antialiased ink on a dark gameplay background."""
    frame = np.full((720, 1280, 3), 21, dtype=np.uint8)
    frame[280:289, 610:752] = 21 + text[..., None] * (np.array(color) - 21)
    return frame


class GatePlateTests(unittest.TestCase):
    def test_scales_and_cursor(self):
        for size in ((960, 540), (1280, 720), (1920, 1080), (2560, 1440)):
            with self.subTest(size=size):
                a = Image.fromarray(world()).resize(size, Image.Resampling.BILINEAR)
                hit = find_plate(np.asarray(a), after_boss=True)
                self.assertEqual(hit.kind, "encampment")
                np.testing.assert_allclose(hit.xy, (681 / 1280, 285 / 720), atol=0.003)
        a = world()
        a[279:288, 704:714] = (35, 220, 40)
        self.assertEqual(find_plate(a, after_boss=True).kind, "encampment")
        self.assertIsNone(find_plate(a, after_boss=False))

    def test_lookalikes_are_not_a_gate(self):
        for word in (slice(9, 56), slice(70, 141)):
            scramble = _TEMPLATE.copy()
            scramble[:, word] = scramble[:, word][:, ::-1]
            self.assertIsNone(find_plate(world(scramble), after_boss=True))
        no_caps = _TEMPLATE.copy()
        no_caps[:2] = 0
        extra_line = world()
        extra_line[290:299, 610:752] = extra_line[280:289, 610:752]
        for frame in (world(no_caps), world(color=(225, 143, 80)), extra_line, world()[:285]):
            self.assertIsNone(find_plate(frame, after_boss=True))


if __name__ == "__main__":
    unittest.main()
