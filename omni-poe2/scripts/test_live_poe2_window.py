"""Use a fake mapped frame and clock. Unit tests never access the desktop."""

import sys
import unittest
from unittest.mock import Mock, patch

import live_poe2_window as window
import numpy as np


class WindowStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stream = Mock()
        self.stream.event.side_effect = lambda f: setattr(self, f.__name__, f)
        self.factory = Mock(return_value=self.stream)
        cv = Mock()
        cv.cvtColor.side_effect = lambda a, _: a[:, :, :3][:, :, ::-1].copy()
        self.enterContext(patch.dict(sys.modules, cv2=cv, windows_capture=Mock(WindowsCapture=self.factory)))
        self.enterContext(patch.object(window, "enable_dpi_awareness"))
        self.clock = self.enterContext(patch.object(window.time, "perf_counter", return_value=10.05))
        self.locate = self.enterContext(
            patch.object(
                window,
                "find_window_client_rect_with_hwnd",
                return_value=(42, (0, 0, 8, 6)),
            )
        )
        self.src = window.WindowFrameStream("game", compact=False)
        self.addCleanup(self.src.close)
        self.stream.start_free_threaded.side_effect = self.start

    def start(self) -> Mock:
        self.emit(9.99, 2)
        self.emit(10.0, 17)
        return self.stream

    def emit(self, stamp: float, red: int) -> None:
        pixels = np.zeros((6, 8, 4), dtype=np.uint8)
        pixels[:, :, 2] = red
        self.on_frame_arrived(Mock(timespan=int(stamp * 1e7), width=8, height=6, frame_buffer=pixels), None)
        pixels.fill(0)

    def test_newest_frame_owns_pixels_and_retains_original_clock(self) -> None:
        self.assertEqual(self.src.read_frame().getpixel((1, 1)), (17, 0, 0))
        self.factory.assert_called_once_with(window_hwnd=42, cursor_capture=False)
        self.assertEqual(self.src.last_captured_at, 10)
        self.assertFalse(self.src.last_rgb.flags.writeable)
        self.assertEqual(tuple(self.src.last_rgb[1, 1]), (17, 0, 0))
        self.assertIsNone(self.src._latest)
        self.emit(9, 33)
        self.emit(11, 33)
        self.assertIsNone(self.src._latest)
        self.emit(10.04, 23)
        self.clock.return_value = 10.22
        self.assertIsNone(self.src.read_frame())
        self.assertIsNone(self.src.last_rgb)
        self.assertIsNone(self.src.target_hwnd)

    def test_never_send_coordinates_to_another_window_or_mismatched_rect(self) -> None:
        self.locate.return_value = (42, (0, 0, 7, 5))
        self.assertIsNone(self.src.read_frame())
        self.assertIsNone(self.src.target_hwnd)
        self.locate.return_value = (47, (0, 0, 8, 6))
        with self.assertRaisesRegex(RuntimeError, "window changed"):
            self.src.read_frame()
        self.src.close()
        self.src.close()
        self.stream.stop.assert_called_once()

    def test_window_close_discards_pending_frame(self) -> None:
        self.src.read_frame()
        self.emit(10.01, 5)
        self.on_closed()
        self.assertIsNone(self.src._latest)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.src.read_frame()
        self.assertIsNone(self.src.target_hwnd)
