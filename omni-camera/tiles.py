"""An optional, higher-resolution FOLO-Omni ball spotter for wide shots."""

import argparse
import json
import random
import subprocess
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from detect import check_video
from director import BALL_NAMES

TILE = 480
SIZE = 192


def images(video, stride):
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {video}")
        i = 0
        while cap.grab():
            if i % stride == 0:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Failed to decode frame {i}")
                yield i, image
            i += 1
        if not i:
            raise ValueError(f"No frames decoded from {video}")
    finally:
        cap.release()


def motion_images(video, stride):
    """Highlight recent movement in blue, retaining the original red and green."""
    history = deque(maxlen=2)
    for i, frame in images(video, 1):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if i % stride == 0:
            delta = cv2.absdiff(gray, history[0] if history else gray)
            frame[:, :, 0] = cv2.addWeighted(frame[:, :, 0], 0.65, delta, 1.8, 0)
            yield i, frame
        history.append(gray)


def patch(image, x, y, size):
    return cv2.resize(image[y : y + size, x : x + size], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def prepare(motion=False):
    from teamtrack import SPLITS, STRIDE, fetch, labels

    rng = random.Random(2026)
    root = Path("motion-spots" if motion else "spots")
    frames = motion_images if motion else images
    root.mkdir()
    for split, names in SPLITS.items():
        pics, tags = root / "images" / split, root / "labels" / split
        pics.mkdir(parents=True)
        tags.mkdir(parents=True)
        for name in names:
            truth = labels(name)
            for i, image in frames(fetch(f"videos/{name}.mp4"), STRIDE):
                if i >= 900:
                    break
                x, y, w, h, _ = next(b for b in truth[i] if b[-1] == 1)
                # Pair a randomly translated ball patch with a player/background negative.
                px = min(3840 - TILE, max(0, round(x) - rng.randint(32, TILE - 80)))
                py = min(2160 - TILE, max(0, round(y) - rng.randint(32, TILE - 80)))
                nx = rng.randint(0, 3840 - TILE)
                while nx < x + w and nx + TILE > x:
                    nx = rng.randint(0, 3840 - TILE)
                ny = rng.randint(600, 950)
                label = f"0 {(x + w / 2 - px) / TILE} {(y + h / 2 - py) / TILE} {w / TILE} {h / TILE}\n"
                for k, (left, top, annotation) in enumerate([(px, py, label), (nx, ny, "")]):
                    stem = f"{name}_{i:04}_{k}"
                    if not cv2.imwrite(str(pics / (stem + ".png")), patch(image, left, top, TILE)):
                        raise OSError(pics)
                    (tags / (stem + ".txt")).write_text(annotation)
            print(name, flush=True)
    (root / "data.yaml").write_text("train: images/train\nval: images/val\nnames: [ball]\n")


def train(binary, motion=False):
    prepare(motion)
    transfer = ["--transfer-from", "spotter/weights/best.folo"] if motion else []
    subprocess.run(
        [
            binary,
            "omni",
            "train",
            "--dataset",
            "motion-spots/data.yaml" if motion else "spots/data.yaml",
            "--mode",
            "vision-only",
            "--device",
            "gpu",
            "--amp",
            "--tensor-cores",
            "--size",
            str(SIZE),
            "--batch",
            "16",
            "--epochs",
            "16" if motion else "12",
            "--lr",
            "0.00045" if motion else "0.0006",
            "--val-every",
            "2",
            "--best-metric",
            "val-map50",
            "--output",
            "motionfit" if motion else "spotter",
            *transfer,
            "--json",
        ],
        check=True,
    )


def grid(width, height, roi):
    """Cover the full width and a margin above and below the selected court."""
    from math import ceil

    size = min(width, height, max(1, round(width / 8)))
    y0 = max(0, round(roi[1] * height - 0.4 * size))
    y1 = min(height, round(roi[3] * height + 0.4 * size))
    y0 = min(y0, height - size)
    y1 = max(y1, y0 + size)

    def starts(start, end):
        span = end - start - size
        if span == 0:
            return [start]
        steps = ceil(span / (0.9 * size))
        return [start + round(span * k / steps) for k in range(steps + 1)]

    return size, [(x, y) for y in starts(y0, y1) for x in starts(0, width)]


def spot(video, log, model, binary="folo", device="gpu", motion=False):
    data = json.loads(Path(log).read_text())
    meta = data["meta"]
    if meta.get("spotter"):
        raise ValueError("Start each tile pass from the original overview log")
    check_video(video, meta)
    width, height = meta["width"], meta["height"]
    size, coords = grid(width, height, meta["roi"])
    stream = (motion_images if motion else images)(video, meta["stride"])
    samples = data["samples"]
    # Bound temporary PNG space on long recordings. Tile passes have no
    # temporal state, so breaking them at sample boundaries is lossless.
    for start in range(0, len(samples), 180):
        batch = samples[start : start + 180]
        with TemporaryDirectory() as folder:
            count = 0
            for _ in batch:
                item = next(stream, None)
                if item is None:
                    raise ValueError("Tile source shorter than overview")
                _, frame = item
                if frame.shape[:2] != (height, width):
                    raise ValueError("Tile source does not match overview dimensions")
                for x, y in coords:
                    if not cv2.imwrite(str(Path(folder) / f"{count:09}.png"), patch(frame, x, y, size)):
                        raise OSError(folder)
                    count += 1
            detect_tiles(binary, model, device, folder, batch, meta, coords, size)
    if next(stream, None) is not None:
        raise ValueError("Tile source longer than overview")
    meta["spotter"] = str(model)
    meta["motion"] = motion
    return data


def detect_tiles(binary, model, device, folder, samples, meta, coords, size):
    width, height = meta["width"], meta["height"]
    left, top, right, bottom = meta["roi"]
    count = len(coords) * len(samples)
    # Neighboring tiles are unrelated images. Never apply temporal fusion here.
    cmd = [
        binary,
        "omni",
        "detect",
        "--model",
        str(model),
        "--frames",
        folder,
        "--device",
        device,
        "--predictive-fusion",
        "off",
        "--no-anticipate",
        "--no-reward-done",
        "--conf",
        ".05",
        "--max-det",
        "2",
        "--json",
    ]
    if device == "gpu":
        cmd.append("--tensor-cores")
    seen = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=None, text=True) as child:
        for line in child.stdout:
            row = json.loads(line)
            if row.get("event") != "frame":
                continue
            if row["frame_index"] != seen:
                raise ValueError("Tile order mismatch")
            idx, loc = divmod(seen, len(coords))
            x, y = coords[loc]
            for box in row["detections"]:
                if box["name"].lower() not in BALL_NAMES:
                    continue
                for key in ("x1", "x2"):
                    box[key] = ((x + size * box[key] / SIZE) / width - left) / (right - left)
                for key in ("y1", "y2"):
                    box[key] = ((y + size * box[key] / SIZE) / height - top) / (bottom - top)
                box["tile"] = True
                samples[idx]["detections"].append(box)
            seen += 1
        if child.wait() or seen != count:
            raise RuntimeError(f"Incomplete ball pass ({seen}/{count})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folo", default="folo")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--model")
    parser.add_argument(
        "--motion", action="store_true", help="Use two-frame motion cues for training or inference"
    )
    args = parser.parse_args()
    if args.video is None:
        train(args.folo, args.motion)
    else:
        if args.model is None:
            args.model = "motionfit/weights/best.folo" if args.motion else "spotter/weights/best.folo"
        if not args.log or not args.output:
            parser.error("--video requires --log and --output")
        if args.output.resolve() in (args.video.resolve(), args.log.resolve(), Path(args.model).resolve()):
            parser.error("Choose an output path separate from the inputs")
        result = spot(args.video, args.log, args.model, args.folo, args.device, args.motion)
        args.output.write_text(json.dumps(result))
