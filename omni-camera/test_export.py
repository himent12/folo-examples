"""Regression checks for tile coordinates and muxed frame count."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from detect import extract
from director import BallTrack, points
from tiles import detect_tiles


class CaptureTests(unittest.TestCase):
    def test_bad_roi_or_dimensions_release_decoder(self):
        with patch("detect.cv2.VideoCapture") as factory:
            cap = factory.return_value
            cap.get.side_effect = [30, 640, 480] * 2
            with self.assertRaisesRegex(ValueError, "ROI"):
                extract("game", Path("."), [0.8, 0.2, 0.4, 0.9])
            cap.release.assert_called_once()
            cap.retrieve.return_value = (True, np.zeros((640, 480, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "dimensions"):
                extract("game", Path("."), [0, 0, 1, 1])
            self.assertEqual(cap.release.call_count, 2)


class TileTests(unittest.TestCase):
    def test_model_pixels_round_trip_above_roi(self):
        box = {"name": "basketball", "x1": 90, "x2": 102, "y1": 44, "y2": 52, "score": 0.93}
        record = {"event": "frame", "frame_index": 0, "detections": [box]}
        samples = [{"detections": []}]
        roi = [0.1, 0.3, 0.9, 0.7]
        meta = {"roi": roi, "width": 3840, "height": 2160}
        with patch("tiles.subprocess.Popen") as popen:
            child = popen.return_value.__enter__.return_value
            child.stdout = [json.dumps(record)]
            child.wait.return_value = 0
            detect_tiles("folo", "model", "cpu", ".", samples, meta, [(480, 456)], 480)
        _, ball = points(samples[0]["detections"], roi, 0.4, BallTrack())
        self.assertAlmostEqual(ball[0], (480 + 240) / 3840)
        self.assertAlmostEqual(ball[1], (456 + 120) / 2160)


class EncoderTests(unittest.TestCase):
    def test_microsecond_offset_uses_decimal_seconds(self):
        from render import encoder

        with patch("render.first_timestamp", return_value=0.00002), patch("render.subprocess.Popen") as proc:
            proc.return_value.__enter__.return_value.wait.return_value = 0
            with encoder("test.mp4", "64x64", 30, "original.mp4"):
                pass
            args = proc.call_args.args[0]
            self.assertEqual(args[args.index("-itsoffset") + 1], "-0.000020")

    def test_null_truth_is_not_optional(self):
        from replay import read

        with TemporaryDirectory() as temp:
            truth = Path(temp) / "truth.json"
            truth.write_text("null")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                read(truth)

    def test_short_audio_keeps_every_frame(self):
        from render import encoder

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with TemporaryDirectory() as temp:
            audio = Path(temp) / "offset.mp4"
            video = Path(temp) / "muxed.mp4"
            subprocess.run(
                [
                    ffmpeg,
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=64x64:rate=30:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=duration=0.1",
                    "-filter_complex",
                    "[0:v]setpts=PTS+0.5/TB[v];[1:a]adelay=500:all=1[a]",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                    "-fps_mode",
                    "passthrough",
                    str(audio),
                ],
                check=True,
            )
            with encoder(video, "64x64", 30, audio) as pipe:
                pipe.write(np.zeros((30, 64, 64, 3), dtype=np.uint8).tobytes())
            pcm = subprocess.check_output(
                [
                    ffmpeg,
                    "-loglevel",
                    "error",
                    "-i",
                    str(video),
                    "-ar",
                    "8000",
                    "-ac",
                    "1",
                    "-f",
                    "s16le",
                    "-",
                ]
            )
            samples = np.abs(np.frombuffer(pcm, dtype="<i2"))
            self.assertGreater(samples[:600].max(), 500)
            self.assertLess(samples[3200:4800].max(), 100)
            cap = cv2.VideoCapture(str(video))
            try:
                self.assertEqual(sum(1 for _ in iter(cap.grab, False)), 30)
            finally:
                cap.release()
