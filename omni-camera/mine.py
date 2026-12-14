"""Mine false positives from training games only, then refine the ball model."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from detect import fingerprint
from teamtrack import SPLITS, fetch, labels
from tiles import TILE, grid, images, patch, spot


def mine(binary, model):
    stride = 20
    roi = [0.1, 0.3, 0.9, 1368 / 2160]
    size, _ = grid(3840, 2160, roi)
    assert size == TILE
    if any(Path("spots/images/train").glob("hard_*.png")):
        raise ValueError("Mining needs a fresh set of training patches")
    for name in SPLITS["train"]:
        video = fetch(f"videos/{name}.mp4")
        truth = labels(name)
        meta = {"sha256": fingerprint(video), "roi": roi, "stride": stride, "width": 3840, "height": 2160}
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "mining.json"
            log.write_text(
                json.dumps({"meta": meta, "samples": [{"detections": []} for _ in images(video, stride)]})
            )
            data = spot(video, log, model, binary)
        for frame, image in images(video, stride):
            ball = next((b for b in truth.get(frame, []) if b[-1] == 1), None)
            if ball is None:
                continue
            x, y, w, h, _ = ball
            boxes = data["samples"][frame // stride]["detections"]
            selected = set()
            for b in sorted(boxes, key=lambda item: -item["score"]):
                cx = (roi[0] + (roi[2] - roi[0]) * (b["x1"] + b["x2"]) / 2) * 3840
                cy = (roi[1] + (roi[3] - roi[1]) * (b["y1"] + b["y2"]) / 2) * 2160
                lx = min(3840 - size, max(0, round(cx - size / 2)))
                ly = min(2160 - size, max(0, round(cy - size / 2)))
                if lx < x + w and lx + size > x and ly < y + h and ly + size > y:
                    continue
                key = (lx // 96, ly // 96)
                if key in selected:
                    continue
                selected.add(key)
                stem = f"hard_{name}_{frame:04}_{len(selected)}"
                if not cv2.imwrite(f"spots/images/train/{stem}.png", patch(image, lx, ly, size)):
                    raise OSError(stem)
                Path(f"spots/labels/train/{stem}.txt").write_text("")
                if len(selected) == 3:
                    break
    subprocess.run(
        [
            binary,
            "omni",
            "train",
            "--dataset",
            "spots/data.yaml",
            "--mode",
            "vision-only",
            "--device",
            "gpu",
            "--amp",
            "--tensor-cores",
            "--size",
            "192",
            "--batch",
            "16",
            "--epochs",
            "8",
            "--lr",
            "0.00025",
            "--val-every",
            "2",
            "--best-metric",
            "val-map50",
            "--transfer-from",
            model,
            "--output",
            "refined",
            "--json",
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folo", default="folo")
    args = parser.parse_args()
    mine(args.folo, "spotter/weights/best.folo")
