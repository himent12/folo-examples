"""Direct a BGR24 stream with a persistent FOLO process. Output is raw 720p BGR24."""

import argparse
import json
import subprocess
import sys
from contextlib import suppress

import cv2
import numpy as np
from detect import normalize
from director import Director, points
from render import program


def frames(source, width, height):
    """Read exactly one packed frame at a time. Short final reads are errors."""
    count = width * height * 3
    while pixels := source.read(count):
        if len(pixels) != count:
            pixels = bytearray(pixels)
            while len(pixels) < count:
                more = source.read(count - len(pixels))
                if not more:
                    raise ValueError(f"Truncated input frame ({len(pixels)}/{count} bytes)")
                pixels.extend(more)
        yield np.frombuffer(pixels, np.uint8).reshape(height, width, 3)


def write_frame(sink, frame):
    """Flush all bytes even when an unbuffered pipe accepts only a partial write."""
    remaining = memoryview(frame).cast("B")
    while remaining:
        count = sink.write(remaining)
        if not count:
            raise BrokenPipeError("Video pipe closed")
        remaining = remaining[count:]
    sink.flush()


def direct(source, sink, child, width, height, fps, roi, wide=False, threshold=0.4):
    """Write every program frame before requesting the next source frame."""
    x, y, r, b = (round(v * n) for v, n in zip(roi, (width, height, width, height)))
    if not (0 <= x < r <= width and 0 <= y < b <= height):
        raise ValueError("Empty or invalid court ROI")
    actual = (x / width, y / height, r / width, b / height)
    stride = max(1, round(fps / 6))
    director = Director(width / height)
    size = (640, 192) if wide else (320, 96)
    samples = 0
    for i, image in enumerate(frames(source, width, height)):
        if i % stride == 0:
            small = cv2.resize(image[y:b, x:r], size, interpolation=cv2.INTER_AREA)
            write_frame(child.stdin, cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            line = child.stdout.readline()
            if not line:
                raise RuntimeError("FOLO closed the stream before returning a detection")
            row = json.loads(line)
            if row.get("event") != "frame" or row.get("frame_index") != samples or row["image"] != list(size):
                raise RuntimeError(f"Expected detection for sample {samples}")
            samples += 1
            players, ball = points(normalize(row["detections"], size), actual, threshold)
            future, _ = points(normalize(row["anticipated_detections"], size), actual, threshold)
            director.observe(players, ball, future, stride / fps)
        write_frame(sink, program(image, director.tick(1 / fps)))
    return samples


def run(args):
    width, height = args.size
    if not (1 <= width <= 8192 and 1 <= height <= 8192 and 1 <= args.fps <= 240):
        raise ValueError("Expected 1-8192 pixels per side and 1-240 fps")
    cmd = [
        args.folo,
        "omni",
        "detect",
        "--model",
        args.model,
        "--device",
        args.device,
        "--stdin-rgb24",
        "640x192" if args.wide else "320x96",
        "--json",
        "--conf",
        ".05",
        "--max-det",
        "30",
        "--no-reward-done",
    ]
    if args.device == "gpu":
        cmd.append("--tensor-cores")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            n = direct(
                sys.stdin.buffer,
                sys.stdout.buffer,
                child,
                width,
                height,
                args.fps,
                args.roi,
                args.wide,
                args.threshold,
            )
            child.stdin.close()
            final = json.loads(child.stdout.readline())
            if final.get("event") != "done" or final.get("frames") != n or child.wait():
                raise RuntimeError("Incomplete FOLO stream")
        except BaseException:
            with suppress(OSError):
                child.kill()
                child.stdin.close()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--folo", default="folo")
    parser.add_argument("--size", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--roi", type=float, nargs=4, default=[0.1, 0.3, 0.9, 1368 / 2160])
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--threshold", type=float, default=0.4)
    run(parser.parse_args())
