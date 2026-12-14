"""Sample a wide, constant-frame-rate game and run the FOLO temporal CLI."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


def fingerprint(video):
    digest = hashlib.sha256()
    with Path(video).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_video(video, meta):
    if fingerprint(video) != meta["sha256"]:
        raise ValueError("Recording does not match inference log")


def extract(video, folder, roi, size=(320, 96)):
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= fps <= 240:
            raise ValueError(f"Cannot open a constant-rate video at {video}")
        stride = max(1, round(fps / 6))
        w, h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        x, y, r, b = (round(v * size) for v, size in zip(roi, (w, h, w, h)))
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError("ROI must be a nonempty rectangle within [0,1]")
        frames = 0
        while cap.grab():
            if frames % stride == 0:
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError(f"Failed to decode frame {frames}")
                if image.shape[:2] != (h, w):
                    raise ValueError(f"Unexpected dimensions at frame {frames}")
                small = cv2.resize(image[y:b, x:r], size, interpolation=cv2.INTER_AREA)
                if not cv2.imwrite(str(folder / f"{frames:09}.png"), small):
                    raise OSError(folder)
            frames += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError("No video frames")
    return {
        "sha256": fingerprint(video),
        "width": w,
        "height": h,
        "fps": fps,
        "stride": stride,
        "frames": frames,
        "roi": [x / w, y / h, r / w, b / h],
    }


def normalize(boxes, image):
    width, height = image
    for box in boxes:
        for key in ("x1", "x2"):
            box[key] /= width
        for key in ("y1", "y2"):
            box[key] /= height
    return boxes


def infer(args):
    with TemporaryDirectory() as temp:
        meta = extract(args.video, Path(temp), args.roi, (640, 192) if args.wide else (320, 96))
        cmd = [
            args.folo,
            "omni",
            "detect",
            "--model",
            args.model,
            "--device",
            args.device,
            "--frames",
            temp,
            "--conf",
            "0.05",
            "--max-det",
            str(args.max_det),
            "--no-reward-done",
            "--json",
        ]
        if args.device == "gpu":
            cmd.append("--tensor-cores")
        if args.no_fusion:
            cmd.extend(["--predictive-fusion", "off"])
        if args.no_forecast:
            cmd.append("--no-anticipate")
        records = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as child:
            for line in child.stdout:
                row = json.loads(line)
                if row.get("event") == "frame":
                    if row["frame_index"] != len(records):
                        raise ValueError("Unexpected frame order")
                    for key in ("detections", "anticipated_detections"):
                        normalize(row[key], row["image"])
                    records.append(row)
            if child.wait():
                raise RuntimeError(f"FOLO exited with {child.returncode}")
        if len(records) != len(range(0, meta["frames"], meta["stride"])):
            raise ValueError("Missing FOLO frames")
        meta.update(model=str(args.model), fusion=not args.no_fusion, forecast=not args.no_forecast)
        args.output.write_text(json.dumps({"meta": meta, "samples": records}))
        print(f"{len(records)} samples from {meta['frames']} frames saved in {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--folo", default="folo")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument(
        "--roi",
        type=float,
        nargs=4,
        default=[0.1, 0.3, 0.9, 1368 / 2160],
        help="Normalized left top right bottom of playable court",
    )
    parser.add_argument("--wide", action="store_true", help="Prepare 640x192 input for the wide checkpoint")
    parser.add_argument("--max-det", type=int, default=30)
    parser.add_argument("--no-fusion", action="store_true")
    parser.add_argument("--no-forecast", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() in (args.video.resolve(), args.model.resolve()):
        parser.error("Choose a detections output separate from the video and model")
    infer(args)
