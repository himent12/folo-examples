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
from director import BallTrack, points
from tiles import detect_tiles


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
    def test_short_audio_keeps_every_frame(self):
        from render import encoder

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        with TemporaryDirectory() as temp:
            audio = Path(temp) / "short.wav"
            video = Path(temp) / "muxed.mp4"
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc", "-t", "0.1", str(audio)],
                check=True,
            )
            with encoder(video, "64x64", 30, audio) as pipe:
                pipe.write(np.zeros((30, 64, 64, 3), dtype=np.uint8).tobytes())
            cap = cv2.VideoCapture(str(video))
            try:
                self.assertEqual(sum(1 for _ in iter(cap.grab, False)), 30)
            finally:
                cap.release()
