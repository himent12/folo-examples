"""Prepare a small, deterministic TeamTrack player-tracking experiment."""

import json
import subprocess
from pathlib import Path

import cv2
import pyarrow.parquet as pq
from detect import fingerprint

BASE = (
    "https://huggingface.co/datasets/trackbench/teamtrack/resolve/284b3fc7318da887b4eefbeb935c23f2605c4008/"
)
SPLITS = {
    "train": ["Q2_side_" + s for s in ("0-30", "60-90", "120-150", "210-240")],
    "val": ["Q4_side_270-300"],
}
TEST = "Q4_side_510-540"
SIZE = (320, 96)
ROI = (384, 648, 3456, 1368)
STRIDE = 5


def fetch(name):
    path = Path(name).name
    if not Path(path).exists():
        subprocess.run(["curl", "-fLsS", "--retry", "3", BASE + name, "-o", path + ".tmp"], check=True)
        Path(path + ".tmp").replace(path)
    return path


def labels(name):
    table = pq.read_table(
        fetch("annotations/boxes.parquet"),
        filters=[("sequence", "=", name), ("ignore", "=", False)],
        columns=["frame", "track_id", "x", "y", "w", "h"],
    )
    frames = {}
    for r in table.to_pylist():
        # In these specific sequences the repack labels all 11 tracks as person.
        # Track 10 is the basketball. Validate the convention before using it.
        ball = r["track_id"] == 10
        if not 0 <= r["track_id"] <= 10 or ball != (r["h"] < 64):
            raise ValueError(f"Unexpected track layout in {name}")
        frames.setdefault(r["frame"], []).append((r["x"], r["y"], r["w"], r["h"], int(ball)))
    return frames


def box(x, y, w, h, cls):
    left, top, right, bottom = ROI
    x1, x2 = max(left, x), min(right, x + w)
    y1, y2 = max(top, y), min(bottom, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return {
        "class_id": cls,
        "cx": ((x1 + x2) / 2 - left) / (right - left),
        "cy": ((y1 + y2) / 2 - top) / (bottom - top),
        "w": (x2 - x1) / (right - left),
        "h": (y2 - y1) / (bottom - top),
    }


def episode(name, dest, size=SIZE):
    truth = labels(name)
    cap = cv2.VideoCapture(fetch(f"videos/{name}.mp4"))
    frames = dest / "frames"
    frames.mkdir(parents=True)
    left, top, right, bottom = ROI
    result = []
    try:
        for i in range(900):
            if not cap.grab():
                raise ValueError(f"{name} ended at {i}")
            if i % STRIDE:
                continue
            ok, image = cap.retrieve()
            if not ok or image.shape[:2] != (2160, 3840):
                raise ValueError(f"Unexpected frame at {name} {i}")
            resized = cv2.resize(image[top:bottom, left:right], size, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(frames / f"{len(result):06}.png"), resized):
                raise OSError(frames)
            result.append([b for r in truth[i] if (b := box(*r)) is not None])
    finally:
        cap.release()
    (dest / "steps.jsonl").write_text('{"action":0}\n' * (len(result) - 1))
    print(name, len(result), "frames", flush=True)
    return result


def prepare(root, size=SIZE):
    root.mkdir()
    for split, names in SPLITS.items():
        episodes = {name: episode(name, root / split / name, size) for name in names}
        (root / f"{split}_boxes.json").write_text(
            json.dumps({"classes": ["player", "ball"], "episodes": episodes})
        )
    manifest = {
        "format_version": 1,
        "storage": "frames",
        "codec": "png",
        "fps": 30000 / 1001 / STRIDE,
        "resolution": size,
        "action_space": {"kind": "discrete", "names": ["fixed"]},
        "splits": {"train": ["train"], "val": ["val"], "test": []},
    }
    (root / "world.yaml").write_text(json.dumps(manifest))


if __name__ == "__main__":
    prepare(Path("court"))
    primary = fetch(f"videos/{TEST}.mp4")
    Path("truth.json").write_text(json.dumps({"sha256": fingerprint(primary), **labels(TEST)}))
    for k, extra in enumerate(["Q4_side_480-510", "Q4_side_570-600", "Q4_side_300-330"], 2):
        video = fetch(f"videos/{extra}.mp4")
        Path(f"truth{k}.json").write_text(json.dumps({"sha256": fingerprint(video), **labels(extra)}))
